"""OpenAI Realtime read-aloud, exercised over a real local WebSocket."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing, asynccontextmanager
from dataclasses import replace
import io
import json
from typing import Any
import wave

from aiohttp import web
from aiohttp.test_utils import TestServer
from fastapi import FastAPI
import httpx
import pytest
import pytest_asyncio

from deeptutor.services.config.provider_runtime import TTS_PROVIDERS, resolve_tts_runtime_config
from deeptutor.services.voice.adapters import get_tts_adapter
from deeptutor.services.voice.adapters.openai_compat import OpenAICompatTTSAdapter
from deeptutor.services.voice.adapters.openai_realtime import (
    OpenAIRealtimeTTSAdapter,
    _realtime_url,
)
from deeptutor.services.voice.base import (
    VoiceProviderError,
    VoiceProviderHTTPError,
    VoiceProviderTimeout,
    synthesize_with_timeout,
)
from deeptutor.services.voice.config import TTSConfig
from deeptutor.services.voice.options import voice_model_options, voice_options
from deeptutor.services.voice.preview import preview_failure_message, synthesize_preview

MODEL = "gpt-realtime-2.1-mini"
PCM = b"\x01\x00\x02\x00\x03\x00\x04\x00"
COMPLETED = {"type": "response.done", "response": {"status": "completed"}}


def delta(audio: bytes) -> dict[str, Any]:
    return {"type": "response.output_audio.delta", "delta": base64.b64encode(audio).decode()}


def error(**details: str) -> dict[str, Any]:
    return {"type": "error", "error": details}


class RealtimeServer:
    """Speaks the documented session order and records what the client sent."""

    def __init__(self) -> None:
        self.reply: list[Any] = [delta(PCM), COMPLETED]
        self.session_reply: dict[str, Any] = {"type": "session.updated", "session": {}}
        self.after: Callable[[], Any] | None = None
        self.sent: list[dict[str, Any]] = []
        self.requests: list[web.Request] = []
        self.closed = asyncio.Event()
        self.base_url = ""

    async def handle(self, request: web.Request) -> web.WebSocketResponse:
        self.requests.append(request)
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_json({"type": "session.created", "session": {}})
        try:
            async for message in ws:
                event = json.loads(message.data)
                self.sent.append(event)
                if event["type"] == "session.update":
                    await ws.send_json(self.session_reply)
                elif event["type"] == "response.create":
                    for item in self.reply:
                        if isinstance(item, str):
                            await ws.send_str(item)
                        else:
                            await ws.send_json(item)
                    if self.after is not None:
                        await self.after()
                        await ws.close()
        finally:
            self.closed.set()
        return ws

    def config(self, **overrides: Any) -> TTSConfig:
        values: dict[str, Any] = {
            "model": MODEL,
            "adapter": "openai_realtime",
            "base_url": self.base_url,
            "api_key": "sk-test",
            "voice": "marin",
            "response_format": "wav",
        }
        return TTSConfig(**{**values, **overrides})


@asynccontextmanager
async def running(server: RealtimeServer) -> AsyncIterator[RealtimeServer]:
    app = web.Application()
    app.router.add_get("/v1/realtime", server.handle)
    async with TestServer(app) as running_server:
        server.base_url = str(running_server.make_url("/v1"))
        yield server


@pytest_asyncio.fixture
async def server() -> AsyncIterator[RealtimeServer]:
    async with running(RealtimeServer()) as instance:
        yield instance


def catalog(model: str = MODEL, provider: str = "openai", **fields: Any) -> dict[str, Any]:
    profile = {
        "id": "p",
        "binding": provider,
        "base_url": fields.pop("base_url", ""),
        "api_key": "sk-test",
        "models": [{"id": "m", "model": model, **fields}],
    }
    return {
        "services": {
            "tts": {"active_profile_id": "p", "active_model_id": "m", "profiles": [profile]}
        }
    }


# ── configuration ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "provider,model,adapter",
    [
        ("openai", MODEL, "openai_realtime"),
        ("openai", "gpt-realtime-2.1", "openai_realtime"),
        ("openai", "gpt-realtime", "openai_realtime"),
        ("openai", "gpt-4o-mini-tts", "openai_compat"),
        ("openai", "tts-1-hd", "openai_compat"),
        ("openai", "gpt-realtime-whisper", "openai_compat"),
        ("openai", "gpt-realtime-translate", "openai_compat"),
        # Azure deployment names are free text and its endpoint differs.
        ("azure_openai", MODEL, "openai_compat"),
    ],
)
def test_the_model_selects_the_transport(provider: str, model: str, adapter: str) -> None:
    config = resolve_tts_runtime_config(catalog(model, provider))
    expected = OpenAIRealtimeTTSAdapter if adapter == "openai_realtime" else OpenAICompatTTSAdapter

    assert config.adapter == adapter
    assert isinstance(get_tts_adapter(config.adapter), expected)


def test_openai_prefill_survives_the_speech_api_shutdown() -> None:
    models = voice_options("openai", "tts")["models"]

    assert TTS_PROVIDERS["openai"].default_model == MODEL
    assert models[0]["id"] == MODEL


def test_realtime_options_match_the_session_limits() -> None:
    options = voice_model_options("openai", "tts", MODEL)

    assert options["formats"] == ["wav", "pcm"]
    assert options["instructions"] is True
    assert "marin or cedar" in options["configuration_note"]
    assert resolve_tts_runtime_config(catalog(speed="1.5")).speed == 1.5
    assert resolve_tts_runtime_config(catalog()).response_format == "wav"
    with pytest.raises(ValueError, match="between 0.25 and 1.5"):
        resolve_tts_runtime_config(catalog(speed="2"))


def test_azure_does_not_offer_realtime_models() -> None:
    ids = {model["id"] for model in voice_options("azure_openai", "tts")["models"]}
    assert not any(model.startswith("gpt-realtime") for model in ids)


@pytest.mark.parametrize(
    "base,expected",
    [
        ("https://api.openai.com/v1", "wss://api.openai.com/v1/realtime?model=m+1"),
        ("https://api.openai.com/v1/", "wss://api.openai.com/v1/realtime?model=m+1"),
        ("https://api.openai.com/v1/audio/speech", "wss://api.openai.com/v1/realtime?model=m+1"),
        ("wss://gw.example/v1/realtime", "wss://gw.example/v1/realtime?model=m+1"),
        ("http://localhost:9/v1?team=a&model=old", "ws://localhost:9/v1/realtime?team=a&model=m+1"),
    ],
)
def test_url_is_derived_from_the_configured_base(base: str, expected: str) -> None:
    assert _realtime_url(TTSConfig(model="m 1", base_url=base)) == expected


@pytest.mark.parametrize("base", ["", "api.openai.com/v1", "ftp://api.openai.com/v1"])
def test_unusable_base_url_is_rejected(base: str) -> None:
    with pytest.raises(VoiceProviderError, match="provider URL"):
        _realtime_url(TTSConfig(model=MODEL, base_url=base))


# ── session protocol ──────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_exercise_is_sent_as_a_passage_to_read(server: RealtimeServer) -> None:
    question = "What is the capital of France?"
    config = server.config(
        speed=0.9, instructions="Speak warmly.", extra_headers={"OpenAI-Project": "proj"}
    )

    audio, content_type = await OpenAIRealtimeTTSAdapter().synthesize(question, config)

    assert content_type == "audio/wav"
    with wave.open(io.BytesIO(audio), "rb") as wav:
        assert wav.getparams()[:3] == (1, 2, 24000)
        assert wav.readframes(wav.getnframes()) == PCM

    request = server.requests[0]
    assert request.query["model"] == MODEL
    assert request.headers["Authorization"] == "Bearer sk-test"
    assert request.headers["OpenAI-Project"] == "proj"

    update, item, create = server.sent
    session = update["session"]
    assert session["type"] == "realtime"
    assert session["output_modalities"] == ["audio"]
    assert session["audio"] == {
        "output": {
            "format": {"type": "audio/pcm", "rate": 24000},
            "voice": "marin",
            "speed": 0.9,
        }
    }
    assert "Never answer" in session["instructions"]
    assert session["instructions"].endswith("Speak warmly.")
    assert question not in session["instructions"]
    assert item["item"]["content"] == [
        {"type": "input_text", "text": f"<passage>\n{question}\n</passage>"}
    ]
    assert create == {"type": "response.create"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "voice,sent", [("", None), ("cedar", "cedar"), ("voice_123", {"id": "voice_123"})]
)
async def test_voice_reference(server: RealtimeServer, voice: str, sent: object) -> None:
    await OpenAIRealtimeTTSAdapter().synthesize("Hello", server.config(voice=voice))
    assert server.sent[0]["session"]["audio"]["output"].get("voice") == sent


@pytest.mark.asyncio
async def test_speech_api_voice_is_explained_before_connecting(server: RealtimeServer) -> None:
    with pytest.raises(VoiceProviderError, match="nova is not available") as caught:
        await OpenAIRealtimeTTSAdapter().synthesize("Hello", server.config(voice="nova"))

    assert "marin" in preview_failure_message(caught.value)
    assert server.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested,content_type",
    [
        ("pcm", "audio/pcm;rate=24000;channels=1"),
        ("wav", "audio/wav"),
        # Left over from a Speech API profile, or asked for by audio overviews.
        ("mp3", "audio/wav"),
    ],
)
async def test_content_type_describes_the_returned_audio(
    server: RealtimeServer, requested: str, content_type: str
) -> None:
    audio, actual = await OpenAIRealtimeTTSAdapter().synthesize(
        "Hello", server.config(response_format=requested)
    )
    assert actual == content_type
    assert audio.startswith(b"RIFF") is (content_type == "audio/wav")


@pytest.mark.asyncio
async def test_stream_realigns_samples_and_ignores_unrelated_events(
    server: RealtimeServer,
) -> None:
    server.reply = [
        {"type": "response.created", "response": {"status": "in_progress"}},
        delta(PCM[:3]),
        {"type": "response.output_audio_transcript.delta", "delta": "Hi"},
        delta(PCM[3:4]),
        delta(PCM[4:]),
        COMPLETED,
    ]
    chunks = [c async for c in OpenAIRealtimeTTSAdapter().stream_pcm("Hello", server.config())]

    assert all(len(chunk) % 2 == 0 for chunk in chunks)
    assert b"".join(chunks) == PCM
    await asyncio.wait_for(server.closed.wait(), 2)


@pytest.mark.asyncio
async def test_first_audio_arrives_before_the_reading_is_finished(server: RealtimeServer) -> None:
    release = asyncio.Event()
    server.reply = [delta(PCM)]
    server.after = release.wait
    async with aclosing(OpenAIRealtimeTTSAdapter().stream_pcm("Hello", server.config())) as chunks:
        assert await asyncio.wait_for(anext(chunks), 2) == PCM
        assert not release.is_set()
    # Stopping playback early must also end the billed session.
    release.set()
    await asyncio.wait_for(server.closed.wait(), 2)


# ── failures ──────────────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "details,status",
    [
        ({"type": "invalid_request_error", "code": "invalid_api_key"}, 401),
        ({"type": "invalid_request_error", "code": "model_not_found"}, 404),
        ({"type": "insufficient_quota", "code": "unlisted"}, 429),
        ({"type": "server_error"}, 500),
        ({"type": "invalid_request_error", "code": "invalid_value"}, 400),
    ],
)
async def test_session_errors_are_classified_without_upstream_text(
    server: RealtimeServer, details: dict[str, str], status: int
) -> None:
    server.session_reply = error(message="echo sk-test and the passage", **details)
    with pytest.raises(VoiceProviderHTTPError) as caught:
        await OpenAIRealtimeTTSAdapter().synthesize("Hello", server.config())

    assert caught.value.status_code == status
    assert "sk-test" not in str(caught.value) + caught.value.body
    # The passage is never sent to a session that refused the reading rules.
    assert [event["type"] for event in server.sent] == ["session.update"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply,match",
    [
        ([COMPLETED], "empty audio"),
        ([delta(PCM[:3]), COMPLETED], "incomplete PCM"),
        ([{"type": "response.output_audio.delta", "delta": "%%%"}], "malformed"),
        ([{"type": "response.output_audio.delta"}], "malformed"),
        (["not json"], "malformed"),
        (["[]"], "malformed"),
        (
            [
                delta(PCM),
                {
                    "type": "response.done",
                    "response": {
                        "status": "incomplete",
                        "status_details": {"reason": "max_output_tokens"},
                    },
                },
            ],
            "Try shorter text",
        ),
        (
            [
                delta(PCM),
                {
                    "type": "response.done",
                    "response": {
                        "status": "failed",
                        "status_details": {"error": {"code": "rate_limit_exceeded"}},
                    },
                },
            ],
            "rate_limit_exceeded",
        ),
        ([{"type": "response.done"}], "before reading the whole text"),
    ],
)
async def test_partial_or_malformed_speech_is_not_returned(
    server: RealtimeServer, reply: list[Any], match: str
) -> None:
    server.reply = reply
    with pytest.raises(VoiceProviderError, match=match):
        await OpenAIRealtimeTTSAdapter().synthesize("Hello", server.config())


@pytest.mark.asyncio
async def test_connection_closed_mid_speech_is_an_error(server: RealtimeServer) -> None:
    async def nothing() -> None:
        return None

    server.reply = [delta(PCM)]
    server.after = nothing
    with pytest.raises(VoiceProviderError, match="closed the connection"):
        await OpenAIRealtimeTTSAdapter().synthesize("Hello", server.config())


@pytest.mark.asyncio
async def test_refused_handshake_keeps_its_status(server: RealtimeServer) -> None:
    config = server.config(base_url=server.base_url + "/missing")
    with pytest.raises(VoiceProviderHTTPError) as caught:
        await OpenAIRealtimeTTSAdapter().synthesize("Hello", config)
    assert caught.value.status_code == 404
    assert "not found" in preview_failure_message(caught.value)


@pytest.mark.asyncio
async def test_unreachable_host_has_actionable_copy(unused_tcp_port: int) -> None:
    config = TTSConfig(model=MODEL, base_url=f"http://127.0.0.1:{unused_tcp_port}/v1")
    with pytest.raises(VoiceProviderError) as caught:
        await OpenAIRealtimeTTSAdapter().synthesize("Hello", config)
    assert "network connection" in preview_failure_message(caught.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("through_service", [True, False])
async def test_silent_session_times_out_promptly(
    server: RealtimeServer, through_service: bool
) -> None:
    server.session_reply = {"type": "ping"}
    config = replace(server.config(), request_timeout=0.2)
    adapter = OpenAIRealtimeTTSAdapter()
    call = (
        synthesize_with_timeout(adapter, "Hello", config)
        if through_service
        else adapter.synthesize("Hello", config)
    )
    with pytest.raises(VoiceProviderTimeout):
        await asyncio.wait_for(call, 3)
    await asyncio.wait_for(server.closed.wait(), 2)


# ── the two user-facing paths ─────────────────────────────────────────────


@pytest.mark.asyncio
async def test_settings_preview_uses_the_realtime_session(server: RealtimeServer) -> None:
    draft = catalog(base_url=server.base_url, voice="cedar")
    audio, content_type = await synthesize_preview(draft, "p", "m", "Solve 2 + 2.")

    assert content_type == "audio/wav" and audio.startswith(b"RIFF")
    assert "Solve 2 + 2." in server.sent[1]["item"]["content"][0]["text"]


@pytest.mark.asyncio
async def test_read_aloud_route_streams_then_replays(
    server: RealtimeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from deeptutor.api.routers import voice as voice_router
    from deeptutor.services import voice as voice_service
    from deeptutor.services.config import provider_runtime
    from deeptutor.services.voice.replay import AudioReplayCache

    monkeypatch.setattr(voice_service, "read_aloud_cache", AudioReplayCache())
    monkeypatch.setattr(provider_runtime, "resolve_tts_runtime_config", lambda **_: server.config())
    app = FastAPI()
    app.include_router(voice_router.router, prefix="/voice")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        request = {
            "json": {"text": "**Name** the capital of France."},
            "headers": {"Accept": "application/x-ndjson, audio/*"},
        }
        first = await client.post("/voice/tts", **request)
        second = await client.post("/voice/tts", **request)

    events = [json.loads(line) for line in first.text.splitlines()]
    assert base64.b64decode(events[0]["pcm"]) == PCM and events[0]["sample_rate"] == 24000
    assert events[-1] == {"done": True}
    assert second.headers["content-type"] == "audio/wav"
    assert len(server.requests) == 1
    passage = server.sent[1]["item"]["content"][0]["text"]
    assert passage == "<passage>\nName the capital of France.\n</passage>"
