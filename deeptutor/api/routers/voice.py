"""Voice endpoints — text-to-speech and speech-to-text.

These are thin HTTP surfaces over :mod:`deeptutor.services.voice`. Config comes
from the admin-managed model catalog (``services.tts`` / ``services.stt``), so
voice is shared infrastructure like embedding/search — any authenticated user
may call it; it is not gated by per-user LLM grants.
"""

from __future__ import annotations

import asyncio
import base64
from collections.abc import AsyncGenerator
from contextlib import aclosing, suppress
import json
import logging

from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.types import Receive, Scope, Send

from deeptutor.multi_user.context import get_current_user, reset_current_user
from deeptutor.multi_user.learning_access import learning_surface_allowed
from deeptutor.services.voice import (
    TranscriptUpdate,
    VoiceProviderError,
    stream_transcription,
    synthesize_for_playback,
    synthesize_speech,
    transcribe_audio,
)
from deeptutor.services.voice.audio import _parse_pcm_content_type, _pcm16_to_wav
from deeptutor.services.voice.base import (
    DICTATION_SAMPLE_RATE,
    PLAYBACK_SAMPLE_RATE,
    VoiceProviderTimeout,
)

logger = logging.getLogger(__name__)

router = APIRouter()
# HTTP dependencies cannot guard a WebSocket, so live dictation has its own router.
ws_router = APIRouter()

# Guard against pathological uploads (the providers cap well below this anyway).
_MAX_AUDIO_BYTES = 25 * 1024 * 1024  # 25 MB, matching OpenAI's limit.

# A recording microphone never goes quiet on the wire, and after "stop" this is
# how long the recogniser may take to finish.
_LIVE_IDLE_SECONDS = 30
_LIVE_QUEUED_CHUNKS = 64


class TTSRequest(BaseModel):
    """Text-to-speech request body."""

    text: str = Field(..., min_length=1)
    voice: str | None = None
    format: str | None = None


class _PlaybackResponse(StreamingResponse):
    def __init__(self, first: bytes, chunks: AsyncGenerator[bytes, None]) -> None:
        self.chunks = chunks
        super().__init__(
            self._events(first),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    @staticmethod
    def _audio_event(chunk: bytes) -> str:
        pcm = base64.b64encode(chunk).decode("ascii")
        return json.dumps({"pcm": pcm, "sample_rate": PLAYBACK_SAMPLE_RATE}) + "\n"

    async def _events(self, first: bytes) -> AsyncGenerator[str, None]:
        yield self._audio_event(first)
        try:
            async for chunk in self.chunks:
                yield self._audio_event(chunk)
        except VoiceProviderError:
            # Headers have been sent. Signal an incomplete stream without
            # exposing provider response bodies.
            logger.warning("Streaming TTS failed")
            yield '{"error":"Speech synthesis failed."}\n'
            return
        yield '{"done":true}\n'

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Also close a primed provider stream when sending headers/audio fails.
        async with aclosing(self.chunks):
            await super().__call__(scope, receive, send)


@router.post("/tts")
async def text_to_speech(payload: TTSRequest, request: Request) -> Response:
    """Synthesize ``text`` to audio using the active TTS provider."""
    try:
        accepted = [part.strip().lower() for part in request.headers.get("accept", "").split(",")]
        if payload.format is None and "application/x-ndjson" in accepted:
            result = await synthesize_for_playback(
                payload.text, voice=payload.voice, replay_for_user=get_current_user().id
            )
            if not isinstance(result, tuple):
                first = await anext(result, None)
                if first is None:
                    raise VoiceProviderError("Speech provider returned empty audio.")
                return _PlaybackResponse(first, result)
            audio, content_type = result
        else:
            audio, content_type = await synthesize_speech(
                payload.text,
                voice=payload.voice,
                response_format=payload.format,
                replay_for_user=get_current_user().id,
            )
    except ValueError as exc:  # missing/invalid configuration
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except VoiceProviderTimeout as exc:
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=str(exc)) from exc
    except VoiceProviderError as exc:
        logger.warning("TTS provider error: %s", exc)
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    pcm_info = _parse_pcm_content_type(content_type)
    if pcm_info:
        sample_rate, channels = pcm_info
        audio = _pcm16_to_wav(audio, sample_rate=sample_rate, channels=channels)
        content_type = "audio/wav"
    return Response(
        content=audio,
        media_type=content_type,
        headers={"Cache-Control": "no-store"},
    )


@router.post("/stt")
async def speech_to_text(
    file: UploadFile = File(...),
    language: str | None = Form(default=None),
) -> dict[str, str]:
    """Transcribe an uploaded audio clip using the active STT provider."""
    audio = await file.read()
    if not audio:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty audio upload.")
    if len(audio) > _MAX_AUDIO_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Audio exceeds the 25 MB limit.",
        )
    try:
        text = await transcribe_audio(
            audio,
            filename=file.filename or "audio.webm",
            content_type=file.content_type or "application/octet-stream",
            language=language,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except VoiceProviderError as exc:
        logger.warning("STT provider error: %s", exc)
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    return {"text": text}


class _LiveRecording:
    """Microphone audio arriving over a WebSocket."""

    def __init__(self, websocket: WebSocket) -> None:
        self._websocket = websocket
        self._queue: asyncio.Queue[bytes | None] = asyncio.Queue(_LIVE_QUEUED_CHUNKS)
        self.stopped = False

    async def chunks(self) -> AsyncGenerator[bytes, None]:
        while (chunk := await self._queue.get()) is not None:
            yield chunk

    async def receive(self) -> None:
        """Queue audio until the browser disconnects; "stop" ends the audio only."""
        received = 0
        while True:
            try:
                async with asyncio.timeout(_LIVE_IDLE_SECONDS):
                    message = await self._websocket.receive()
                    if message["type"] == "websocket.disconnect":
                        return
                    if self.stopped:
                        continue
                    chunk = message.get("bytes")
                    if chunk is None:
                        if message.get("text") != "stop":
                            raise ValueError("Expected PCM audio or stop.")
                        self.stopped = True
                        await self._queue.put(None)
                        continue
                    received += len(chunk)
                    if len(chunk) % 2:
                        raise ValueError("Audio must be 16-bit PCM.")
                    if received > _MAX_AUDIO_BYTES:
                        raise ValueError("Audio exceeds the 25 MB limit.")
                    if chunk:
                        await self._queue.put(chunk)
            except TimeoutError as exc:
                raise VoiceProviderError("Live transcription timed out.") from exc


async def _publish_transcript(
    websocket: WebSocket,
    recording: _LiveRecording,
    updates: AsyncGenerator[TranscriptUpdate, None],
) -> None:
    async with aclosing(updates):
        async for update in updates:
            if not update.final:
                await websocket.send_json({"type": "partial", "text": update.text})
            elif recording.stopped:
                await websocket.send_json({"type": "final", "text": update.text})
                return
            else:
                break
    raise VoiceProviderError("The speech provider stopped before the recording ended.")


async def _dictate(websocket: WebSocket, language: str | None) -> None:
    recording = _LiveRecording(websocket)
    updates = stream_transcription(recording.chunks(), language=language)
    if updates is None:
        await websocket.send_json({"type": "unsupported"})
        return
    await websocket.send_json({"type": "ready", "sample_rate": DICTATION_SAMPLE_RATE})
    receiver = asyncio.create_task(recording.receive())
    publisher = asyncio.create_task(_publish_transcript(websocket, recording, updates))
    try:
        # Whichever ends first decides: a transcript, a failure or a closed tab.
        done, _ = await asyncio.wait({receiver, publisher}, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        receiver.cancel()
        publisher.cancel()
        await asyncio.gather(receiver, publisher, return_exceptions=True)


@ws_router.websocket("/voice/stt")
async def live_speech_to_text(websocket: WebSocket, language: str | None = None) -> None:
    """Transcribe microphone audio while it is being recorded.

    Client → server: binary frames of mono 16-bit little-endian PCM at the
    announced ``sample_rate``, then the text frame ``stop``. Disconnecting
    discards the recording.

    Server → client, one JSON object per frame:
        {"type": "unsupported"}                  # use POST /api/voice/stt instead
        {"type": "ready", "sample_rate": 16000}  # audio may be sent
        {"type": "partial", "text": "..."}       # replaces the previous partial
        {"type": "final", "text": "..."}         # once, after "stop"
        {"type": "error", "detail": "..."}
    """
    from deeptutor.api.routers.auth import ws_auth_failed, ws_require_auth

    user_token = await ws_require_auth(websocket)
    if user_token is ws_auth_failed:
        return
    try:
        # Same rule as POST /api/voice/stt: dictation belongs to the chat surface.
        if not learning_surface_allowed("chat"):
            await websocket.close(code=4003)
            return
        await websocket.accept()
        with suppress(WebSocketDisconnect, RuntimeError):
            try:
                await _dictate(websocket, language)
            except ValueError as exc:  # missing configuration or malformed audio
                await websocket.send_json({"type": "error", "detail": str(exc)})
            except VoiceProviderError as exc:
                logger.warning("Live STT failed: %s", exc)
                detail = exc.public_message or "Speech recognition failed."
                await websocket.send_json({"type": "error", "detail": detail})
            await websocket.close()
    finally:
        reset_current_user(user_token)
