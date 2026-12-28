"""Google Vertex AI authentication, endpoint resolution and model discovery.

Vertex AI serves Gemini through an OpenAI-compatible Chat Completions endpoint,
so the request and response handling is the ordinary OpenAI-compatible one. Two
things differ, and both live here:

* It takes a short-lived OAuth access token, not an API key. The token comes
  from the service-account JSON saved as the profile's API key or, when that
  field is empty, from Application Default Credentials on the server.
* Its address contains the Google Cloud project and location.

See https://docs.cloud.google.com/vertex-ai/generative-ai/docs/migrate/openai/overview
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import re
from typing import Any
from urllib.parse import urlsplit

import httpx

from deeptutor.services.llm.exceptions import (
    LLMAuthenticationError,
    LLMConfigError,
    LLMProviderTransportError,
)
from deeptutor.services.llm.openai_http_client import disable_ssl_verify_enabled

VERTEX_AI_PROVIDER = "vertex_ai"
VERTEX_AI_DEFAULT_BASE_URL = "https://aiplatform.googleapis.com"

_SCOPES = ("https://www.googleapis.com/auth/cloud-platform",)
_TOKEN_URI = "https://oauth2.googleapis.com/token"  # nosec B105 - public endpoint
# Values other layers substitute for an empty key before calling a provider.
_PLACEHOLDER_KEYS = frozenset({"no-key", "sk-no-key-required"})
# "aiplatform", "us-central1-aiplatform" and "aiplatform.us.rep".
_HOST_RE = re.compile(
    r"(?:(?P<region>[a-z0-9-]+)-)?aiplatform(?:\.(?P<multi_region>[a-z0-9-]+)\.rep)?"
    r"\.googleapis\.com"
)
_RESOURCE_PATH_RE = re.compile(
    r"/(?P<version>v1|v1beta1)/projects/[^/]+/locations/[^/]+(?P<endpoint>/endpoints/[^/]+)?"
)
_MODEL_LIST_PAGE_SIZE = 100
_MODEL_LIST_MAX_PAGES = 30


@dataclass(frozen=True)
class VertexAuthorization:
    """Headers for one request, and the project the credentials belong to."""

    headers: dict[str, str]
    project_id: str | None


class VertexCredentials:
    """Load Google credentials once and refresh their token when it expires."""

    def __init__(self, api_key: str | None = None) -> None:
        key = (api_key or "").strip()
        self._service_account_json = "" if key in _PLACEHOLDER_KEYS else key
        self._credentials: Any = None
        self._project_id: str | None = None
        self._lock = asyncio.Lock()

    async def authorize(self) -> VertexAuthorization:
        """Return request headers with a token that is valid now."""
        async with self._lock:
            if self._credentials is None or not self._credentials.valid:
                # google-auth is synchronous: it reads files, may query the
                # metadata server, and calls the token endpoint.
                await asyncio.to_thread(self._load_and_refresh)
            headers = {"Authorization": f"Bearer {self._credentials.token}"}
            quota_project = getattr(self._credentials, "quota_project_id", None)
            if quota_project:
                headers["x-goog-user-project"] = quota_project
            return VertexAuthorization(headers=headers, project_id=self._project_id)

    def _load_and_refresh(self) -> None:
        try:
            from google.auth.exceptions import GoogleAuthError, TransportError
            from google.auth.transport.requests import Request
            import requests
        except ImportError as exc:
            raise LLMConfigError(
                "Vertex AI needs the google-auth package. "
                "Install it with: pip install 'deeptutor[providers]'",
                provider=VERTEX_AI_PROVIDER,
            ) from exc

        if self._credentials is None:
            self._credentials, self._project_id = (
                self._load_service_account()
                if self._service_account_json
                else self._load_application_default()
            )
        with requests.Session() as session:
            session.verify = not disable_ssl_verify_enabled()
            try:
                self._credentials.refresh(Request(session=session))
            except TransportError as exc:
                raise LLMProviderTransportError(
                    "Could not reach Google to get a Vertex AI access token."
                ) from exc
            except GoogleAuthError as exc:
                raise LLMAuthenticationError(
                    "Google did not issue a Vertex AI access token. Check that the "
                    "credentials are still active, or sign in again with: "
                    "gcloud auth application-default login",
                    provider=VERTEX_AI_PROVIDER,
                ) from exc

    def _load_service_account(self) -> tuple[Any, str | None]:
        from google.oauth2 import service_account

        # ``from None`` below: these exceptions can carry the submitted key.
        try:
            info = json.loads(self._service_account_json)
        except ValueError:
            info = None
        if not isinstance(info, dict) or info.get("type") != "service_account":
            raise LLMConfigError(
                "Vertex AI does not accept an API key here. Paste the full JSON of a Google "
                "service account key, or leave the field empty to use Application Default "
                "Credentials.",
                provider=VERTEX_AI_PROVIDER,
            ) from None
        try:
            # Pin the token endpoint, so the key file cannot redirect the
            # signed assertion to another host.
            credentials = service_account.Credentials.from_service_account_info(
                {**info, "token_uri": _TOKEN_URI}, scopes=_SCOPES
            )
        except (ValueError, KeyError, TypeError):
            raise LLMConfigError(
                "The Google service account key is incomplete or damaged. "
                "Create a new JSON key and paste the whole file.",
                provider=VERTEX_AI_PROVIDER,
            ) from None
        return credentials, info.get("project_id") or None

    @staticmethod
    def _load_application_default() -> tuple[Any, str | None]:
        import google.auth
        from google.auth.exceptions import GoogleAuthError

        try:
            return google.auth.default(scopes=_SCOPES)
        except GoogleAuthError as exc:
            raise LLMAuthenticationError(
                "No Google credentials were found on the server. Run "
                "'gcloud auth application-default login', set GOOGLE_APPLICATION_CREDENTIALS, "
                "or paste a service account key in the profile.",
                provider=VERTEX_AI_PROVIDER,
            ) from exc


def _parse_host(base_url: str | None) -> tuple[str, str, str]:
    """Return ``(host, location, path)``, accepting only Vertex AI hosts.

    The access token can reach the whole Google Cloud project, and may come
    from the server's own identity, so it must never go to another host.
    """
    value = (base_url or "").strip() or VERTEX_AI_DEFAULT_BASE_URL
    try:
        parsed = urlsplit(value)
        host = (parsed.hostname or "").lower()
        allowed = parsed.scheme == "https" and parsed.port in {None, 443} and not parsed.username
    except ValueError:
        host, allowed = "", False
    match = _HOST_RE.fullmatch(host)
    if not allowed or match is None:
        raise LLMConfigError(
            "The Vertex AI Base URL must be an https address on a Vertex AI host, such as "
            "https://aiplatform.googleapis.com or https://us-central1-aiplatform.googleapis.com.",
            provider=VERTEX_AI_PROVIDER,
        )
    location = match["region"] or match["multi_region"] or "global"
    return host, location, parsed.path.rstrip("/").removesuffix("/chat/completions")


def resolve_vertex_base_url(base_url: str | None, project_id: str | None = None) -> str:
    """Return the OpenAI-compatible base URL for a profile.

    A bare host is completed with the credentials' own project and the location
    the host names. A URL that already names a project keeps it, which is how a
    profile selects another project, location, or self-deployed endpoint.
    """
    host, location, path = _parse_host(base_url)
    match = _RESOURCE_PATH_RE.fullmatch(path)
    if match is not None:
        return f"https://{host}{path}{'' if match['endpoint'] else '/endpoints/openapi'}"
    if path not in {"", "/v1", "/v1beta1"}:
        raise LLMConfigError(
            "The Vertex AI Base URL path is not valid. Use only the host, or "
            "https://HOST/v1/projects/PROJECT/locations/LOCATION/endpoints/openapi.",
            provider=VERTEX_AI_PROVIDER,
        )
    if not project_id:
        raise LLMConfigError(
            "The Google Cloud project is unknown. Set GOOGLE_CLOUD_PROJECT on the server, or add "
            "/v1/projects/PROJECT/locations/LOCATION to the Vertex AI Base URL.",
            provider=VERTEX_AI_PROVIDER,
        )
    return (
        f"https://{host}{path or '/v1'}/projects/{project_id}"
        f"/locations/{location}/endpoints/openapi"
    )


def vertex_model_id(model: str) -> str:
    """Add the publisher that the endpoint requires to a bare Gemini id."""
    name = model.strip().removeprefix("publishers/").replace("/models/", "/", 1)
    name = name.removeprefix("models/")
    return f"google/{name}" if name.lower().startswith("gemini") else name


def authorize_vertex_client(client: Any, *, api_key: str | None, base_url: str | None) -> Any:
    """Make an ``AsyncOpenAI`` client authenticate each request with Google.

    The token goes in per-request headers, so a pooled client stays usable
    after a token expires. The endpoint is resolved on the first request
    because the project can come from the credentials, whose loading blocks.
    """
    _parse_host(base_url)  # Report a wrong address before reading credentials.
    credentials = VertexCredentials(api_key)
    create = client.chat.completions.create

    async def create_chat_completion(**kwargs: Any) -> Any:
        authorization = await credentials.authorize()
        client.base_url = resolve_vertex_base_url(base_url, authorization.project_id)
        request = dict(kwargs)
        request["model"] = vertex_model_id(str(request.get("model") or ""))
        request["extra_headers"] = {
            **(request.get("extra_headers") or {}),
            **authorization.headers,
        }
        return await create(**request)

    client.chat.completions.create = create_chat_completion
    return client


async def fetch_vertex_models(base_url: str | None, api_key: str | None = None) -> list[str]:
    """List the Google models that the credentials can see.

    The OpenAI-compatible endpoint has no ``/models`` route. This uses Vertex
    AI's own publisher catalog and returns ids in the form the endpoint takes.
    """
    host, _location, _path = _parse_host(base_url)
    authorization = await VertexCredentials(api_key).authorize()
    names: dict[str, None] = {}
    params: dict[str, str | int] = {"pageSize": _MODEL_LIST_PAGE_SIZE}
    async with httpx.AsyncClient(
        timeout=20,
        verify=not disable_ssl_verify_enabled(),  # nosec B501 - explicit operator setting
    ) as client:
        for _ in range(_MODEL_LIST_MAX_PAGES):
            response = await client.get(
                f"https://{host}/v1beta1/publishers/google/models",
                params=params,
                headers=authorization.headers,
            )
            response.raise_for_status()
            payload = response.json()
            for item in payload.get("publisherModels") or []:
                model = str(item.get("name") or "").rsplit("/", 1)[-1]
                # The catalog also has image, video and embedding models,
                # which the chat endpoint does not serve.
                if model.startswith("gemini-") and "embedding" not in model:
                    names[f"google/{model}"] = None
            token = payload.get("nextPageToken")
            if not token:
                break
            params["pageToken"] = token
    return list(names)


__all__ = [
    "VERTEX_AI_DEFAULT_BASE_URL",
    "VERTEX_AI_PROVIDER",
    "VertexAuthorization",
    "VertexCredentials",
    "authorize_vertex_client",
    "fetch_vertex_models",
    "resolve_vertex_base_url",
    "vertex_model_id",
]
