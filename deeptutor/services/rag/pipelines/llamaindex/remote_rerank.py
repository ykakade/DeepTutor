"""Hosted reranking providers for the LlamaIndex pipeline.

These run only when an operator selects a remote ``reranker_provider``, because
the query and the candidate passages leave the deployment. Failures carry a
fixed reason, never provider output, so callers can log them safely.
"""

from __future__ import annotations

import json
import math
from time import monotonic
from typing import Any

import httpx

from deeptutor.services.llm.openai_http_client import disable_ssl_verify_enabled

# Providers sharing the ``{"results": [{"index", "relevance_score"}]}`` contract.
_ENDPOINTS = {"jina": "https://api.jina.ai/v1/rerank"}
# 100 index/score pairs need a few KiB; anything near this is not a ranking.
_MAX_RESPONSE_BYTES = 1024 * 1024


class RemoteRerankError(Exception):
    """A remote rerank failed. The message is always safe to log."""


def rerank_remote(
    provider: str,
    query: str,
    passages: list[str],
    *,
    model_name: str,
    api_key: str,
    top_n: int,
    timeout_seconds: float,
) -> list[tuple[int, float]]:
    """Return ``(passage index, relevance score)`` pairs, best first.

    Raises :class:`RemoteRerankError` for every failure, including a response
    that does not rank exactly the requested number of passages.
    """
    endpoint = _ENDPOINTS.get(provider)
    if endpoint is None:
        raise RemoteRerankError("unknown provider")
    if not api_key:
        raise RemoteRerankError("no API key is configured")

    expected = min(top_n, len(passages))
    payload = {
        "model": model_name,
        "query": query,
        "documents": passages,
        "top_n": expected,
        "return_documents": False,
    }
    try:
        body = _post(endpoint, payload, api_key=api_key, timeout_seconds=timeout_seconds)
    except RemoteRerankError:
        raise
    except httpx.TimeoutException:
        raise RemoteRerankError("request timed out") from None
    except Exception as exc:
        # Exception text can quote the request, including the credential.
        raise RemoteRerankError(f"request failed ({type(exc).__name__})") from None
    return _parse_ranking(body, passage_count=len(passages), expected=expected)


def _post(url: str, payload: dict[str, Any], *, api_key: str, timeout_seconds: float) -> bytes:
    # httpx timeouts apply to each read, so a slowly dripping body also needs
    # an overall deadline.
    deadline = monotonic() + timeout_seconds
    body = bytearray()
    with (
        httpx.Client(timeout=timeout_seconds, verify=not disable_ssl_verify_enabled()) as client,
        client.stream(
            "POST", url, json=payload, headers={"Authorization": f"Bearer {api_key}"}
        ) as response,
    ):
        if response.status_code != 200:
            raise RemoteRerankError(f"HTTP {response.status_code}")
        for chunk in response.iter_bytes():
            body.extend(chunk)
            if len(body) > _MAX_RESPONSE_BYTES:
                raise RemoteRerankError("response is too large")
            if monotonic() > deadline:
                raise RemoteRerankError("request timed out")
    return bytes(body)


def _parse_ranking(body: bytes, *, passage_count: int, expected: int) -> list[tuple[int, float]]:
    """Validate a ranking before its indices are mapped back to passages."""
    malformed = RemoteRerankError("malformed response")
    try:
        data = json.loads(body)
    except (ValueError, RecursionError):
        raise malformed from None
    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, list) or len(results) != expected:
        raise malformed

    scores: dict[int, float] = {}
    for item in results:
        if not isinstance(item, dict):
            raise malformed
        index, raw_score = item.get("index"), item.get("relevance_score")
        # ``bool`` is an ``int`` subclass, so compare the exact type.
        if type(index) is not int or not 0 <= index < passage_count or index in scores:
            raise malformed
        if type(raw_score) not in (int, float):
            raise malformed
        try:
            score = float(raw_score)
        except OverflowError:
            raise malformed from None
        if not math.isfinite(score):
            raise malformed
        scores[index] = score
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


__all__ = ["RemoteRerankError", "rerank_remote"]
