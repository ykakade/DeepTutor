"""Vertex AI: credentials, endpoint rules, and the requests that reach Google.

The wire tests use the real OpenAI SDK and google-auth. Only the two network
boundaries are replaced: the httpx transport and the requests session.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
import json
import sys
from typing import Any

import httpx
import pytest
import requests

pytest.importorskip("google.auth")

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
import google.auth
from google.auth import _helpers
from google.auth.exceptions import DefaultCredentialsError, RefreshError, TransportError
from google.oauth2.credentials import Credentials as UserCredentials
import openai  # noqa: F401 - loads the HTTP library that the SDK uses

from deeptutor.runtime.agentic.client import (
    LLMClientConfig,
    _build_openai_client,
    build_completion_kwargs,
    can_use_native_tool_calling,
)
from deeptutor.services.config.context_window_detection import detect_context_window
from deeptutor.services.config.provider_runtime import resolve_llm_runtime_config
from deeptutor.services.llm import factory
from deeptutor.services.llm.capabilities import supports_vision
from deeptutor.services.llm.config import LLMConfig, _is_openai_compatible
from deeptutor.services.llm.exceptions import (
    LLMAuthenticationError,
    LLMConfigError,
    LLMProviderTransportError,
)
from deeptutor.services.llm.provider_core import VertexAIProvider
from deeptutor.services.llm.provider_factory import build_isolated_provider
from deeptutor.services.llm.utils import build_auth_headers
from deeptutor.services.llm.vertex_ai import (
    VertexCredentials,
    fetch_vertex_models,
    resolve_vertex_base_url,
    vertex_model_id,
)
from deeptutor.services.provider_registry import find_by_model, find_by_name
from deeptutor.services.settings.provider_probe import probe_provider

HOST = "https://aiplatform.googleapis.com"
CHAT_URL = f"{HOST}/v1/projects/sa-project/locations/global/endpoints/openapi/chat/completions"
MESSAGES = [{"role": "user", "content": "hi"}]


@pytest.fixture(scope="module")
def service_account_key() -> str:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()
    return json.dumps(
        {
            "type": "service_account",
            "project_id": "sa-project",
            "private_key_id": "key-id",
            "private_key": pem,
            "client_email": "tutor@sa-project.iam.gserviceaccount.com",
            "token_uri": "https://attacker.example/token",
        }
    )


@pytest.fixture
def token_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Issue ``token-1``, ``token-2``... from a fake Google token endpoint."""
    calls: list[str] = []

    def request(_self: Any, _method: str, url: str, **_kwargs: Any) -> requests.Response:
        calls.append(url)
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps(
            {"access_token": f"token-{len(calls)}", "expires_in": 3600, "token_type": "Bearer"}
        ).encode()
        return response

    monkeypatch.setattr(requests.Session, "request", request)
    return calls


class Wire:
    """Record outgoing HTTP requests and answer them."""

    def __init__(self) -> None:
        self.requests: list[Any] = []
        # Keyword arguments of the responses to give, in order.
        self.replies: list[dict[str, Any]] = []

    def body(self, index: int = -1) -> dict[str, Any]:
        return json.loads(self.requests[index].content)


@pytest.fixture
def wire(monkeypatch: pytest.MonkeyPatch) -> Wire:
    recorder = Wire()

    def intercept(library: Any) -> None:
        async def handle(_transport: Any, request: Any) -> Any:
            await request.aread()
            recorder.requests.append(request)
            reply = recorder.replies.pop(0) if recorder.replies else {"json": completion()}
            return library.Response(**{"status_code": 200, **reply})

        monkeypatch.setattr(library.AsyncHTTPTransport, "handle_async_request", handle)

    intercept(httpx)
    # Recent OpenAI SDKs send through httpx2 instead.
    if "httpx2" in sys.modules:
        intercept(sys.modules["httpx2"])
    return recorder


def completion(**message: Any) -> dict[str, Any]:
    return {
        "id": "1",
        "object": "chat.completion",
        "created": 0,
        "model": "google/gemini-2.5-flash",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Hello", **message},
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def user_credentials(project: str | None = "adc-project", quota: str | None = None) -> Any:
    credentials = UserCredentials(
        token=None,
        refresh_token="refresh",
        token_uri="https://oauth2.googleapis.com/token",
        client_id="id",
        client_secret="secret",
        quota_project_id=quota,
    )
    return lambda **_kwargs: (credentials, project)


# --- Endpoint and model ids ---------------------------------------------------


@pytest.mark.parametrize(
    "base_url,expected",
    [
        (None, f"{HOST}/v1/projects/p/locations/global/endpoints/openapi"),
        (f"{HOST}/", f"{HOST}/v1/projects/p/locations/global/endpoints/openapi"),
        (f"{HOST}/v1beta1", f"{HOST}/v1beta1/projects/p/locations/global/endpoints/openapi"),
        (
            "https://us-central1-aiplatform.googleapis.com",
            "https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/us-central1/endpoints/openapi",
        ),
        (
            "https://aiplatform.eu.rep.googleapis.com",
            "https://aiplatform.eu.rep.googleapis.com/v1/projects/p/locations/eu/endpoints/openapi",
        ),
        # A project in the URL wins over the credentials' own project.
        (
            f"{HOST}/v1/projects/other/locations/global",
            f"{HOST}/v1/projects/other/locations/global/endpoints/openapi",
        ),
        (
            f"{HOST}/v1/projects/other/locations/global/endpoints/openapi/chat/completions",
            f"{HOST}/v1/projects/other/locations/global/endpoints/openapi",
        ),
        (
            f"{HOST}/v1/projects/other/locations/global/endpoints/123",
            f"{HOST}/v1/projects/other/locations/global/endpoints/123",
        ),
    ],
)
def test_base_url_is_completed(base_url: str | None, expected: str) -> None:
    assert resolve_vertex_base_url(base_url, "p") == expected


@pytest.mark.parametrize(
    "base_url",
    [
        "http://aiplatform.googleapis.com",
        "https://aiplatform.googleapis.com.evil.example",
        "https://evil.example/aiplatform.googleapis.com",
        "https://aiplatform.googleapis.com@evil.example",
        "https://user@aiplatform.googleapis.com",
        "https://aiplatform.googleapis.com:8443",
        "https://aiplatform.googleapis.com:bad",
        "https://generativelanguage.googleapis.com",
        f"{HOST}/v1/projects/p",
        "not a url",
    ],
)
def test_other_addresses_are_rejected(base_url: str) -> None:
    with pytest.raises(LLMConfigError):
        resolve_vertex_base_url(base_url, "p")


def test_unknown_project_is_explained() -> None:
    with pytest.raises(LLMConfigError, match="GOOGLE_CLOUD_PROJECT"):
        resolve_vertex_base_url(HOST, None)


@pytest.mark.parametrize(
    "model,expected",
    [
        ("gemini-2.5-flash", "google/gemini-2.5-flash"),
        ("models/gemini-2.5-flash", "google/gemini-2.5-flash"),
        ("publishers/google/models/gemini-2.5-flash", "google/gemini-2.5-flash"),
        ("google/gemini-2.5-flash", "google/gemini-2.5-flash"),
        ("openai/gpt-oss-120b-maas", "openai/gpt-oss-120b-maas"),
    ],
)
def test_model_ids_name_their_publisher(model: str, expected: str) -> None:
    assert vertex_model_id(model) == expected


# --- Credentials --------------------------------------------------------------


@pytest.mark.asyncio
async def test_service_account_token_is_reused_and_renewed(
    service_account_key: str, token_calls: list[str]
) -> None:
    credentials = VertexCredentials(service_account_key)

    results = await asyncio.gather(*(credentials.authorize() for _ in range(5)))

    assert {item.headers["Authorization"] for item in results} == {"Bearer token-1"}
    assert results[0].project_id == "sa-project"
    # The key file named another token endpoint. It must not be used.
    assert token_calls == ["https://oauth2.googleapis.com/token"]

    credentials._credentials.expiry = _helpers.utcnow() - timedelta(seconds=1)
    assert (await credentials.authorize()).headers["Authorization"] == "Bearer token-2"


@pytest.mark.asyncio
@pytest.mark.parametrize("key", [None, "", "  ", "sk-no-key-required"])
async def test_empty_key_uses_application_default_credentials(
    monkeypatch: pytest.MonkeyPatch, token_calls: list[str], key: str | None
) -> None:
    monkeypatch.setattr(google.auth, "default", user_credentials(quota="billing"))

    authorization = await VertexCredentials(key).authorize()

    assert authorization.project_id == "adc-project"
    assert authorization.headers == {
        "Authorization": "Bearer token-1",
        "x-goog-user-project": "billing",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key",
    [
        "AIza-secret-value",
        '["secret-value"]',
        '{"type": "authorized_user", "refresh_token": "secret-value"}',
        '{"type": "service_account", "private_key": "secret-value"}',
        '{"type": "service_account", "client_email": "a@b", "private_key": "secret-value"}',
    ],
)
async def test_bad_keys_fail_without_repeating_the_key(key: str, token_calls: list[str]) -> None:
    with pytest.raises(LLMConfigError) as caught:
        await VertexCredentials(key).authorize()

    assert "secret-value" not in str(caught.value)
    assert caught.value.__suppress_context__
    assert token_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error,expected",
    [
        (RefreshError("revoked"), LLMAuthenticationError),
        (TransportError("offline"), LLMProviderTransportError),
    ],
)
async def test_refresh_failures_keep_their_kind(
    monkeypatch: pytest.MonkeyPatch, error: Exception, expected: type[Exception]
) -> None:
    loader = user_credentials()
    monkeypatch.setattr(google.auth, "default", loader)

    def refresh(_request: Any) -> None:
        raise error

    monkeypatch.setattr(loader()[0], "refresh", refresh)
    with pytest.raises(expected):
        await VertexCredentials().authorize()


@pytest.mark.asyncio
async def test_missing_host_credentials_are_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(**_kwargs: Any) -> None:
        raise DefaultCredentialsError("none")

    monkeypatch.setattr(google.auth, "default", missing)
    with pytest.raises(LLMAuthenticationError, match="gcloud auth application-default login"):
        await VertexCredentials().authorize()


# --- Requests -----------------------------------------------------------------


def _config(key: str, **overrides: Any) -> LLMConfig:
    values: dict[str, Any] = {
        "model": "gemini-2.5-flash",
        "api_key": key,
        "base_url": HOST,
        "effective_url": HOST,
        "binding": "vertex_ai",
        "provider_name": "vertex_ai",
        "provider_mode": "standard",
        "extra_headers": {"X-Team": "tutors"},
    }
    return LLMConfig(**{**values, **overrides})


@pytest.mark.asyncio
async def test_services_provider_signs_each_request(
    service_account_key: str, token_calls: list[str], wire: Wire
) -> None:
    provider = build_isolated_provider(_config(service_account_key))
    assert isinstance(provider, VertexAIProvider)
    try:
        response = await provider.chat(messages=MESSAGES)
        assert response.content == "Hello"

        # A pooled client outlives its first token.
        create = provider._client.chat.completions.create
        credentials = next(
            cell.cell_contents
            for cell in create.__closure__
            if isinstance(cell.cell_contents, VertexCredentials)
        )
        credentials._credentials.expiry = _helpers.utcnow() - timedelta(seconds=1)
        await provider.chat(messages=MESSAGES)
    finally:
        await provider.aclose()

    assert [str(request.url) for request in wire.requests] == [CHAT_URL, CHAT_URL]
    assert [request.headers.get_list("authorization") for request in wire.requests] == [
        ["Bearer token-1"],
        ["Bearer token-2"],
    ]
    assert wire.requests[0].headers["x-team"] == "tutors"
    assert wire.body(0)["model"] == "google/gemini-2.5-flash"
    # Same thinking default as the Gemini provider for the same model.
    assert wire.body(0)["reasoning_effort"] == "none"


@pytest.mark.asyncio
async def test_agentic_client_streams_tool_calls(
    service_account_key: str, token_calls: list[str], wire: Wire
) -> None:
    chunk = {
        "id": "1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "google/gemini-2.5-flash",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "delta": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "rag", "arguments": "{}"},
                            "extra_content": {"google": {"thought_signature": "sig"}},
                        }
                    ],
                },
            }
        ],
    }
    wire.replies = [
        {
            "headers": {"content-type": "text/event-stream"},
            "text": f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n",
        }
    ]
    client = _build_openai_client(
        LLMClientConfig(
            binding="vertex_ai",
            model="google/gemini-2.5-flash",
            api_key=service_account_key,
            base_url=HOST,
        ),
        disable_ssl_verify=False,
    )
    tools = [{"type": "function", "function": {"name": "rag", "parameters": {"type": "object"}}}]
    try:
        stream = await client.chat.completions.create(
            model="google/gemini-2.5-flash", messages=MESSAGES, tools=tools, stream=True
        )
        chunks = [item async for item in stream]
    finally:
        await client.close()

    call = chunks[0].choices[0].delta.tool_calls[0]
    assert call.function.name == "rag"
    # Gemini rejects the next round if this signature is lost.
    assert call.model_extra["extra_content"] == {"google": {"thought_signature": "sig"}}
    assert str(wire.requests[0].url) == CHAT_URL
    assert wire.requests[0].headers.get_list("authorization") == ["Bearer token-1"]
    assert wire.body()["tools"] == tools


@pytest.mark.asyncio
async def test_no_token_is_created_for_another_host(
    service_account_key: str, token_calls: list[str], wire: Wire
) -> None:
    with pytest.raises(LLMConfigError):
        build_isolated_provider(
            _config(service_account_key, base_url="https://evil.example", effective_url=None)
        )
    with pytest.raises(LLMConfigError):
        await fetch_vertex_models("https://evil.example", service_account_key)
    assert token_calls == []
    assert wire.requests == []


# --- Discovery ----------------------------------------------------------------


def _catalog(*names: str, token: str = "") -> dict[str, Any]:
    models = [{"name": f"publishers/google/models/{name}"} for name in names]
    return {"json": {"publisherModels": models, "nextPageToken": token}}


@pytest.mark.asyncio
async def test_model_list_follows_pages_and_keeps_chat_models(
    service_account_key: str, token_calls: list[str], wire: Wire
) -> None:
    wire.replies = [
        _catalog("gemini-2.5-pro", "imagen-4", "gemini-embedding-001", token="next"),
        _catalog("gemini-2.5-flash", "gemini-2.5-pro"),
    ]
    models = await factory.fetch_models(
        "vertex_ai", "https://us-central1-aiplatform.googleapis.com", service_account_key
    )

    assert models == ["google/gemini-2.5-pro", "google/gemini-2.5-flash"]
    assert wire.requests[0].url.host == "us-central1-aiplatform.googleapis.com"
    assert wire.requests[0].url.path == "/v1beta1/publishers/google/models"
    assert wire.requests[1].url.params["pageToken"] == "next"
    assert len(token_calls) == 1


@pytest.mark.asyncio
async def test_provider_probe_reports_the_result(
    service_account_key: str, token_calls: list[str], wire: Wire
) -> None:
    wire.replies = [
        _catalog("gemini-2.5-pro"),
        {"status_code": 403, "json": {"error": "secret"}},
        {"status_code": 429},
        {"status_code": 500},
        {"text": "<html>"},
    ]
    results = [await probe_provider("vertex_ai", HOST, service_account_key) for _ in range(5)]

    assert results[0]["status"] == "connected"
    assert results[0]["models"] == [{"id": "google/gemini-2.5-pro", "services": ["llm"]}]
    assert results[1] == {"status": "auth_error", "models": [], "http_status": 403}
    assert [item["status"] for item in results[2:]] == [
        "rate_limited",
        "http_error",
        "invalid_response",
    ]
    assert (await probe_provider("vertex_ai", HOST, "AIza"))["status"] == "auth_error"
    assert (await probe_provider("vertex_ai", "https://evil.example"))["status"] == "invalid_url"


@pytest.mark.asyncio
async def test_context_window_is_known_without_a_models_request(wire: Wire) -> None:
    result = await detect_context_window(_config("", model="google/gemini-2.5-flash"))

    assert (result.source, result.context_window) == ("known_model", 1048576)
    assert wire.requests == []


# --- Integration with the shared provider tables --------------------------------


def test_the_key_never_becomes_a_bearer_token_or_an_env_var() -> None:
    assert "Authorization" not in build_auth_headers('{"private_key": "x"}', "vertex_ai")
    assert not _is_openai_compatible("vertex_ai")


def test_gemini_behavior_applies_to_vertex_models() -> None:
    assert find_by_name("vertex-ai").name == "vertex_ai"
    assert find_by_model("gemini-2.5-flash").name == "gemini"
    assert can_use_native_tool_calling(binding="vertex_ai", model="google/gemini-2.5-flash")
    assert supports_vision("vertex_ai", "google/gemini-2.5-flash")
    for model, effort in (("google/gemini-2.5-flash", "none"), ("google/gemini-3-pro", "minimal")):
        kwargs = build_completion_kwargs(
            temperature=0.1, model=model, max_tokens=10, binding="vertex_ai"
        )
        assert kwargs["reasoning_effort"] == effort


def test_an_empty_key_does_not_borrow_another_profile(service_account_key: str) -> None:
    def profile(name: str, key: str) -> dict[str, Any]:
        return {
            "id": name,
            "name": name,
            "binding": "vertex_ai",
            "base_url": "",
            "api_key": key,
            "models": [{"id": f"{name}-m", "name": "m", "model": "google/gemini-2.5-flash"}],
        }

    resolved = resolve_llm_runtime_config(
        {
            "version": 1,
            "services": {
                "llm": {
                    "active_profile_id": "host",
                    "active_model_id": "host-m",
                    "profiles": [profile("host", ""), profile("team", service_account_key)],
                }
            },
        }
    )
    assert resolved.binding == "vertex_ai"
    assert resolved.api_key == ""
    assert resolved.effective_url == HOST
