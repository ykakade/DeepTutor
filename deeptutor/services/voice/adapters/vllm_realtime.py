"""Live transcription with vLLM's Realtime API.

Protocol: https://docs.vllm.ai/en/latest/serving/online_serving/speech_to_text.html
It differs from OpenAI's API of the same name: the session names only a model, a
first commit starts the transcription and a final one ends the audio.
"""

from __future__ import annotations

import asyncio
import base64
from collections.abc import AsyncGenerator, AsyncIterator
import json
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import aiohttp

from deeptutor.services.voice.base import (
    TranscriptUpdate,
    VoiceProviderError,
    VoiceProviderHTTPError,
    build_auth_headers,
    sending,
)
from deeptutor.services.voice.config import STTConfig


async def stream_vllm_transcript(
    audio: AsyncIterator[bytes], config: STTConfig
) -> AsyncGenerator[TranscriptUpdate, None]:
    # The speaker decides how long this lasts, so only connecting is timed.
    timeout = aiohttp.ClientTimeout(total=None, sock_connect=config.request_timeout)
    try:
        async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
            async with session.ws_connect(
                _realtime_url(config.base_url),
                headers={
                    **build_auth_headers(config.auth_style, config.api_key),
                    **config.extra_headers,
                },
                heartbeat=30,
            ) as websocket:
                async with sending(_send(websocket, audio, config)):
                    text = ""
                    async for event in _events(websocket):
                        kind = event.get("type")
                        if kind == "error":
                            raise VoiceProviderError(
                                f"Realtime transcription failed: {event.get('error') or 'unknown'}"
                            )
                        if kind == "transcription.delta" and event.get("delta"):
                            text += str(event["delta"])
                            yield TranscriptUpdate(text.strip())
                        elif kind == "transcription.done":
                            done = str(event.get("text") or text)
                            yield TranscriptUpdate(done.strip(), final=True)
                            return
                    raise VoiceProviderError(
                        "Realtime transcription closed the connection before finishing."
                    )
    except aiohttp.WSServerHandshakeError as exc:
        raise VoiceProviderHTTPError(
            f"Realtime transcription refused the connection (HTTP {exc.status}).",
            status_code=exc.status,
        ) from exc
    except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
        detail = str(exc) or exc.__class__.__name__
        raise VoiceProviderError(f"Realtime transcription request error: {detail}") from exc


async def _send(websocket: Any, audio: AsyncIterator[bytes], config: STTConfig) -> None:
    session = {"type": "session.update", "model": config.model}
    if config.language:
        session["language"] = config.language
    await websocket.send_json(session)
    await websocket.send_json({"type": "input_audio_buffer.commit", "final": False})
    async for chunk in audio:
        encoded = base64.b64encode(chunk).decode("ascii")
        await websocket.send_json({"type": "input_audio_buffer.append", "audio": encoded})
    await websocket.send_json({"type": "input_audio_buffer.commit", "final": True})


async def _events(websocket: Any) -> AsyncGenerator[dict[str, Any], None]:
    async for message in websocket:
        if message.type is not aiohttp.WSMsgType.TEXT:
            continue
        try:
            event = json.loads(message.data)
        except ValueError as exc:
            raise VoiceProviderError("Realtime transcription sent an unreadable event.") from exc
        if isinstance(event, dict):
            yield event


def _realtime_url(base_url: str) -> str:
    """The WebSocket address next to the configured API address."""
    parsed = urlsplit(base_url.strip())
    scheme = {"http": "ws", "ws": "ws", "https": "wss", "wss": "wss"}.get(parsed.scheme)
    if scheme is None or not parsed.hostname:
        raise VoiceProviderError("Speech recognition requires an HTTP or HTTPS provider URL.")
    path = parsed.path.rstrip("/").removesuffix("/audio/transcriptions").removesuffix("/realtime")
    return urlunsplit((scheme, parsed.netloc, f"{path}/realtime", parsed.query, ""))


__all__ = ["stream_vllm_transcript"]
