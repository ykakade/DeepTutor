"""Live transcription against local servers speaking the providers' protocols."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing, asynccontextmanager
import json
from typing import Any

from aiohttp import web
import pytest

from deeptutor.services.voice.adapters import get_stt_adapter
from deeptutor.services.voice.base import TranscriptUpdate, VoiceProviderError
from deeptutor.services.voice.config import STTConfig

Handler = Callable[[web.WebSocketResponse], Awaitable[None]]


@asynccontextmanager
async def provider(path: str, handler: Handler) -> AsyncIterator[str]:
    async def connect(request: web.Request) -> web.WebSocketResponse:
        websocket = web.WebSocketResponse()
        await websocket.prepare(request)
        await handler(websocket)
        return websocket

    app = web.Application()
    app.router.add_get(path, connect)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        yield f"127.0.0.1:{runner.addresses[0][1]}"
    finally:
        await runner.cleanup()


def vllm(base_url: str, **options: Any) -> STTConfig:
    return STTConfig(
        **{
            "model": "voxtral-realtime",
            "provider_name": "vllm",
            "base_url": base_url,
            "api_key": "key",
            "request_timeout": 5,
            **options,
        }
    )


def dashscope(base_url: str, model: str = "paraformer-realtime-v2") -> STTConfig:
    return STTConfig(
        model=model,
        provider_name="dashscope",
        adapter="dashscope",
        base_url=base_url,
        api_key="key",
        request_timeout=5,
    )


async def spoken(*chunks: bytes) -> AsyncIterator[bytes]:
    for chunk in chunks:
        yield chunk


async def collect(config: STTConfig, audio: AsyncIterator[bytes]) -> list[TranscriptUpdate]:
    updates = get_stt_adapter(config.adapter).stream_transcript(audio, config)
    assert updates is not None
    async with asyncio.timeout(5), aclosing(updates):
        return [update async for update in updates]


@pytest.mark.asyncio
async def test_vllm_streams_words_and_ends_with_the_whole_text() -> None:
    received: list[dict[str, Any]] = []

    async def serve(websocket: web.WebSocketResponse) -> None:
        await websocket.send_json({"type": "session.created"})
        async for message in websocket:
            event = json.loads(message.data)
            received.append(event)
            if event["type"] == "input_audio_buffer.append":
                word = {b"\x01\x00": " Good", b"\x02\x00": " morning"}
                delta = word[base64.b64decode(event["audio"])]
                await websocket.send_json({"type": "transcription.delta", "delta": delta})
            elif event.get("final"):
                await websocket.send_json({"type": "transcription.done", "text": " Good morning."})

    async with provider("/v1/realtime", serve) as host:
        config = vllm(f"http://{host}/v1", language="en")
        updates = await collect(config, spoken(b"\x01\x00", b"\x02\x00"))

    assert updates == [
        TranscriptUpdate("Good"),
        TranscriptUpdate("Good morning"),
        TranscriptUpdate("Good morning.", final=True),
    ]
    assert received[0] == {"type": "session.update", "model": "voxtral-realtime", "language": "en"}
    assert received[1] == {"type": "input_audio_buffer.commit", "final": False}
    assert received[-1] == {"type": "input_audio_buffer.commit", "final": True}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("event", "reason"),
    [
        ({"type": "error", "error": "model not found"}, "model not found"),
        (None, "closed the connection"),
    ],
)
async def test_vllm_failure_ends_the_stream(event: dict[str, Any] | None, reason: str) -> None:
    async def serve(websocket: web.WebSocketResponse) -> None:
        if event:
            await websocket.send_json(event)

    async def microphone() -> AsyncIterator[bytes]:
        # Someone still talking must not keep a failed stream open.
        while True:
            yield b"\x00\x00"
            await asyncio.sleep(0.01)

    async with provider("/v1/realtime", serve) as host:
        with pytest.raises(VoiceProviderError, match=reason):
            await collect(vllm(f"http://{host}/v1"), microphone())


@pytest.mark.asyncio
async def test_vllm_server_without_realtime_support_is_a_provider_error() -> None:
    async with provider("/elsewhere", lambda _: asyncio.sleep(0)) as host:
        with pytest.raises(VoiceProviderError, match="HTTP 404"):
            await collect(vllm(f"http://{host}/v1"), spoken())


@pytest.mark.asyncio
async def test_dashscope_revises_a_sentence_before_the_recording_ends() -> None:
    frames: list[Any] = []

    async def serve(websocket: web.WebSocketResponse) -> None:
        start = await websocket.receive_json()
        frames.append(start)
        task_id = start["header"]["task_id"]

        async def reply(event: str, **sentence: Any) -> None:
            payload = {"output": {"sentence": sentence}} if sentence else {}
            await websocket.send_json(
                {"header": {"task_id": task_id, "event": event}, "payload": payload}
            )

        await reply("task-started")
        frames.append(await websocket.receive_bytes())
        await reply("result-generated", text="今天", sentence_end=False)
        await reply("result-generated", text="今天天气", sentence_end=False)
        frames.append(await websocket.receive_bytes())
        await reply("result-generated", text="今天天气如何？", sentence_end=True)
        frames.append((await websocket.receive_json())["header"]["action"])
        await reply("task-finished")

    heard = asyncio.Event()

    async def microphone() -> AsyncIterator[bytes]:
        yield b"\x01\x00"
        # Only an update that arrives while recording lets the speaker go on.
        await heard.wait()
        yield b"\x02\x00"

    async with provider("/api-ws/v1/inference", serve) as host:
        config = dashscope(f"ws://{host}/api-ws/v1/inference")
        updates = get_stt_adapter("dashscope").stream_transcript(microphone(), config)
        assert updates is not None
        seen = []
        async with asyncio.timeout(5), aclosing(updates):
            async for update in updates:
                seen.append(update)
                heard.set()

    assert seen == [
        TranscriptUpdate("今天"),
        TranscriptUpdate("今天天气"),
        TranscriptUpdate("今天天气如何？"),
        TranscriptUpdate("今天天气如何？", final=True),
    ]
    assert frames[0]["payload"]["parameters"] == {"format": "pcm", "sample_rate": 16000}
    assert frames[1:] == [b"\x01\x00", b"\x02\x00", "finish-task"]


@pytest.mark.parametrize(
    "config",
    [
        vllm("http://localhost/v1", model="whisper-large-v3"),
        vllm("https://api.openai.com/v1", model="gpt-realtime-whisper", provider_name="openai"),
        dashscope("https://dashscope.aliyuncs.com/api/v1", model="paraformer-realtime-8k-v2"),
        STTConfig(model="voxtral-mini-transcribe-realtime", adapter="mistral_stt"),
    ],
)
def test_other_models_only_transcribe_complete_files(config: STTConfig) -> None:
    assert get_stt_adapter(config.adapter).stream_transcript(spoken(), config) is None
