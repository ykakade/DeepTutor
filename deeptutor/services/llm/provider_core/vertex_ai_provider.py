"""Vertex AI provider: OpenAI-compatible requests with Google authentication."""

from __future__ import annotations

from deeptutor.services.llm.provider_core.openai_compat_provider import OpenAICompatProvider
from deeptutor.services.llm.vertex_ai import VERTEX_AI_PROVIDER, authorize_vertex_client
from deeptutor.services.provider_registry import find_by_name


class VertexAIProvider(OpenAICompatProvider):
    """Send Chat Completions requests to a Google Cloud project."""

    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        default_model: str = "google/gemini-2.5-flash",
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(
            # The profile's key is a service-account document, never a bearer
            # token. Passing it on would build a KeyPool that sends it as one.
            api_key=None,
            api_base=api_base,
            default_model=default_model,
            extra_headers=extra_headers,
            spec=find_by_name(VERTEX_AI_PROVIDER),
            provider_name=VERTEX_AI_PROVIDER,
            wire_api="chat_completions",
            configure_env=False,
        )
        authorize_vertex_client(self._client, api_key=api_key, base_url=api_base)


__all__ = ["VertexAIProvider"]
