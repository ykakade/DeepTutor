"""The live dictation WebSocket: protocol, limits and access."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any, cast

from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
import pytest
from starlette.websockets import WebSocketDisconnect

from deeptutor.api.routers import auth
from deeptutor.api.routers import voice as voice_router
from deeptutor.services.voice import TranscriptUpdate, VoiceProviderError

URL = "/ws/voice/stt"
READY = {"type": "ready", "sample_rate": 16000}


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(auth, "AUTH_ENABLED", False)
    app = FastAPI()
    app.include_router(voice_router.ws_router, prefix="/ws")
    return TestClient(app)


class Recogniser:
    """Reports how much audio it has heard, one update per chunk."""

    def __init__(self) -> None:
        self.language: str | None = None
        self.closed = False

    def __call__(
        self, audio: AsyncIterator[bytes], *, language: str | None = None
    ) -> AsyncGenerator[TranscriptUpdate, None]:
        self.language = language
        return self._run(audio)

    async def _run(self, audio: AsyncIterator[bytes]) -> AsyncGenerator[TranscriptUpdate, None]:
        try:
            heard = 0
            async for chunk in audio:
                heard += len(chunk)
                yield TranscriptUpdate(f"{heard} bytes")
            yield TranscriptUpdate(f"{heard} bytes.", final=True)
        finally:
            self.closed = True


@pytest.fixture()
def recogniser(monkeypatch: pytest.MonkeyPatch) -> Recogniser:
    fake = Recogniser()
    monkeypatch.setattr(voice_router, "stream_transcription", fake)
    return fake


def test_partials_arrive_before_the_recording_stops(
    client: TestClient, recogniser: Recogniser
) -> None:
    with client.websocket_connect(f"{URL}?language=en") as websocket:
        assert websocket.receive_json() == READY
        websocket.send_bytes(b"\x00" * 4)
        assert websocket.receive_json() == {"type": "partial", "text": "4 bytes"}
        websocket.send_bytes(b"\x00" * 2)
        assert websocket.receive_json() == {"type": "partial", "text": "6 bytes"}
        websocket.send_text("stop")
        assert websocket.receive_json() == {"type": "final", "text": "6 bytes."}
        with pytest.raises(WebSocketDisconnect):
            websocket.receive_json()
    assert recogniser.language == "en"


@pytest.mark.asyncio
async def test_leaving_the_page_closes_the_provider_stream(recogniser: Recogniser) -> None:
    class Browser:
        def __init__(self) -> None:
            self.sent: list[dict[str, Any]] = []
            self.heard = asyncio.Event()
            self.frames = iter([{"type": "websocket.receive", "bytes": b"\x00\x00"}])

        async def receive(self) -> dict[str, Any]:
            if frame := next(self.frames, None):
                return frame
            await self.heard.wait()
            return {"type": "websocket.disconnect", "code": 1001}

        async def send_json(self, event: dict[str, Any]) -> None:
            self.sent.append(event)
            if event["type"] == "partial":
                self.heard.set()

    browser = Browser()
    async with asyncio.timeout(5):
        await voice_router._dictate(cast(WebSocket, browser), None)

    assert browser.sent == [READY, {"type": "partial", "text": "2 bytes"}]
    assert recogniser.closed


def test_model_without_streaming_sends_the_browser_to_the_upload(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(voice_router, "stream_transcription", lambda *_, **__: None)
    with client.websocket_connect(URL) as websocket:
        assert websocket.receive_json() == {"type": "unsupported"}


def test_missing_configuration_is_reported(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unconfigured(*_: Any, **__: Any) -> None:
        raise ValueError("No active STT model is configured.")

    monkeypatch.setattr(voice_router, "stream_transcription", unconfigured)
    with client.websocket_connect(URL) as websocket:
        assert websocket.receive_json() == {
            "type": "error",
            "detail": "No active STT model is configured.",
        }


def test_provider_details_are_not_sent_to_the_browser(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail(*_: Any, **__: Any) -> AsyncGenerator[TranscriptUpdate, None]:
        raise VoiceProviderError("upstream said: secret-token")
        yield

    monkeypatch.setattr(voice_router, "stream_transcription", fail)
    with client.websocket_connect(URL) as websocket:
        assert websocket.receive_json() == READY
        assert websocket.receive_json() == {
            "type": "error",
            "detail": "Speech recognition failed.",
        }


def test_provider_that_ends_early_does_not_pass_as_the_whole_recording(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def early(*_: Any, **__: Any) -> AsyncGenerator[TranscriptUpdate, None]:
        yield TranscriptUpdate("half a", final=True)

    monkeypatch.setattr(voice_router, "stream_transcription", early)
    with client.websocket_connect(URL) as websocket:
        assert websocket.receive_json() == READY
        assert websocket.receive_json()["type"] == "error"


@pytest.mark.parametrize(
    ("frame", "detail"),
    [
        ({"bytes": b"\x00"}, "Audio must be 16-bit PCM."),
        ({"bytes": b"\x00" * 10}, "Audio exceeds the 25 MB limit."),
        ({"text": "pause"}, "Expected PCM audio or stop."),
    ],
)
def test_malformed_and_oversized_audio_is_refused(
    client: TestClient,
    recogniser: Recogniser,
    monkeypatch: pytest.MonkeyPatch,
    frame: dict[str, Any],
    detail: str,
) -> None:
    monkeypatch.setattr(voice_router, "_MAX_AUDIO_BYTES", 8)
    with client.websocket_connect(URL) as websocket:
        assert websocket.receive_json() == READY
        websocket.send({"type": "websocket.receive", **frame})
        assert websocket.receive_json() == {"type": "error", "detail": detail}


def test_recogniser_that_never_finishes_times_out(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def stuck(*_: Any, **__: Any) -> AsyncGenerator[TranscriptUpdate, None]:
        await asyncio.Event().wait()
        yield TranscriptUpdate("")

    monkeypatch.setattr(voice_router, "stream_transcription", stuck)
    monkeypatch.setattr(voice_router, "_LIVE_IDLE_SECONDS", 0.05)
    with client.websocket_connect(URL) as websocket:
        assert websocket.receive_json() == READY
        websocket.send_text("stop")
        assert websocket.receive_json()["type"] == "error"
