"""Hosted reranking for LlamaIndex retrieval, against a real local HTTP server."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
from threading import Thread
import time

from llama_index.core.schema import NodeWithScore, TextNode
import pytest

from deeptutor.services.rag.pipelines.llamaindex import remote_rerank, retrievers
from deeptutor.services.rag.pipelines.llamaindex import rerank as rerank_module
from deeptutor.services.rag.pipelines.llamaindex.config import RetrievalConfig

API_KEY = "test-rerank-credential"
QUERY = "private question"
PASSAGES = ["passage zero", "passage one", "passage two"]
SERVER_PATH = "/srv/deeptutor/raw/private-notes.md"


class _Provider:
    """A rerank endpoint whose reply each test chooses."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.authorization: list[str | None] = []
        self.reply: Callable[[BaseHTTPRequestHandler], None] = self.json_reply({"results": []})

    @staticmethod
    def raw_reply(
        body: bytes, status: int = 200, headers: dict[str, str] | None = None
    ) -> Callable[[BaseHTTPRequestHandler], None]:
        def reply(handler: BaseHTTPRequestHandler) -> None:
            handler.send_response(status)
            for name, value in (headers or {}).items():
                handler.send_header(name, value)
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.wfile.write(body)

        return reply

    @classmethod
    def json_reply(cls, payload: object, status: int = 200):
        return cls.raw_reply(json.dumps(payload).encode(), status)


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Provider]:
    state = _Provider()

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            state.authorization.append(self.headers.get("Authorization"))
            state.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            # A client that gives up early closes its end of the socket.
            with suppress(OSError):
                state.reply(self)

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.daemon_threads = True
    Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(
        remote_rerank._ENDPOINTS, "jina", f"http://127.0.0.1:{server.server_port}/v1/rerank"
    )
    yield state
    server.shutdown()
    server.server_close()


def _nodes() -> list[NodeWithScore]:
    return [
        NodeWithScore(
            node=TextNode(id_=str(index), text=text, metadata={"file_path": SERVER_PATH}),
            score=0.5,
        )
        for index, text in enumerate(PASSAGES)
    ]


def _rerank(**overrides: object) -> list[NodeWithScore]:
    options: dict = {
        "top_k": 2,
        "provider": "jina",
        "model_name": "jina-reranker-v3.5",
        "api_key": API_KEY,
        "timeout_seconds": 5.0,
        **overrides,
    }
    return rerank_module.rerank_nodes_remotely(QUERY, _nodes(), **options)


def _ids(nodes: list[NodeWithScore]) -> list[str]:
    return [node.node_id for node in nodes]


def test_remote_ranking_maps_back_to_the_original_nodes(provider: _Provider) -> None:
    # Results arrive unsorted; order and scores must come from relevance_score.
    provider.reply = provider.json_reply(
        {
            "results": [
                {"index": 0, "relevance_score": -0.2},
                {"index": 2, "relevance_score": 0.9},
            ]
        }
    )

    ranked = _rerank()

    assert _ids(ranked) == ["2", "0"]
    assert [node.score for node in ranked] == [0.9, 0.0]
    assert ranked[0].node.metadata == {"file_path": SERVER_PATH}
    assert provider.authorization == [f"Bearer {API_KEY}"]
    # The exact body also proves that node metadata stays on the server.
    assert provider.requests == [
        {
            "model": "jina-reranker-v3.5",
            "query": QUERY,
            "documents": PASSAGES,
            "top_n": 2,
            "return_documents": False,
        }
    ]


def test_top_n_never_exceeds_the_candidate_count(provider: _Provider) -> None:
    provider.reply = provider.json_reply(
        {"results": [{"index": i, "relevance_score": i / 10} for i in range(3)]}
    )

    assert _ids(_rerank(top_k=10)) == ["2", "1", "0"]
    assert provider.requests[0]["top_n"] == 3


def _results(*items: object) -> bytes:
    return json.dumps({"results": list(items)}).encode()


_VALID = {"index": 0, "relevance_score": 0.5}


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(b"<html>", id="not-json"),
        pytest.param(b"[]", id="not-an-object"),
        pytest.param(b"{}", id="no-results"),
        pytest.param(_results(_VALID), id="too-few"),
        pytest.param(_results(_VALID, "x"), id="item-not-an-object"),
        pytest.param(_results(_VALID, _VALID), id="duplicate-index"),
        pytest.param(_results(_VALID, {"index": 3, "relevance_score": 1}), id="index-too-high"),
        pytest.param(_results(_VALID, {"index": -1, "relevance_score": 1}), id="negative-index"),
        pytest.param(_results(_VALID, {"index": True, "relevance_score": 1}), id="boolean-index"),
        pytest.param(_results(_VALID, {"index": 1}), id="missing-score"),
        pytest.param(_results(_VALID, {"index": 1, "relevance_score": "1"}), id="string-score"),
        pytest.param(
            _results(_VALID, {"index": 1, "relevance_score": float("nan")}), id="nan-score"
        ),
        pytest.param(
            _results(_VALID, {"index": 1, "relevance_score": 10**400}), id="overflowing-score"
        ),
    ],
)
def test_malformed_ranking_keeps_the_original_order(
    provider: _Provider, caplog: pytest.LogCaptureFixture, body: bytes
) -> None:
    provider.reply = provider.raw_reply(body)

    assert _ids(_rerank()) == ["0", "1"]
    assert "malformed response" in caplog.text


@pytest.mark.parametrize("status", [302, 401, 429, 500])
def test_http_failure_keeps_the_original_order_without_leaking(
    provider: _Provider, caplog: pytest.LogCaptureFixture, status: int
) -> None:
    # Providers may echo the request back in an error body.
    echoed = f"{API_KEY} {QUERY} {PASSAGES[0]}".encode()
    provider.reply = provider.raw_reply(echoed, status, {"Location": "/elsewhere"})

    with caplog.at_level(logging.DEBUG):
        assert _ids(_rerank()) == ["0", "1"]

    assert f"HTTP {status}" in caplog.text
    # One request: redirects and retries would send the passages again.
    assert len(provider.requests) == 1
    for secret in (API_KEY, QUERY, PASSAGES[0]):
        assert secret not in caplog.text


def _stall(handler: BaseHTTPRequestHandler) -> None:
    time.sleep(1)


def _drip(handler: BaseHTTPRequestHandler) -> None:
    # Every read succeeds quickly, so only an overall deadline stops this.
    handler.send_response(200)
    handler.end_headers()
    for _ in range(60):
        handler.wfile.write(b" ")
        handler.wfile.flush()
        time.sleep(0.05)


@pytest.mark.parametrize("reply", [_stall, _drip])
def test_slow_provider_times_out(
    provider: _Provider,
    caplog: pytest.LogCaptureFixture,
    reply: Callable[[BaseHTTPRequestHandler], None],
) -> None:
    provider.reply = reply

    started = time.monotonic()
    assert _ids(_rerank(timeout_seconds=0.2)) == ["0", "1"]

    assert time.monotonic() - started < 2
    assert "request timed out" in caplog.text


def test_oversized_response_is_rejected(
    provider: _Provider, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(remote_rerank, "_MAX_RESPONSE_BYTES", 16)
    provider.reply = provider.raw_reply(b" " * 17)

    assert _ids(_rerank()) == ["0", "1"]
    assert "response is too large" in caplog.text


def test_unusable_credential_is_not_logged(
    provider: _Provider, caplog: pytest.LogCaptureFixture
) -> None:
    # httpx cannot encode this header, and its error quotes the value.
    assert _ids(_rerank(api_key=f"{API_KEY}\u2013")) == ["0", "1"]

    assert "request failed" in caplog.text
    assert API_KEY not in caplog.text
    assert provider.requests == []


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [({"api_key": ""}, "no API key"), ({"provider": "other"}, "unknown provider")],
)
def test_incomplete_configuration_sends_nothing(
    provider: _Provider, caplog: pytest.LogCaptureFixture, overrides: dict, reason: str
) -> None:
    assert _ids(_rerank(**overrides)) == ["0", "1"]
    assert reason in caplog.text
    assert provider.requests == []


@pytest.mark.parametrize(
    ("config", "expected_ids", "request_count"),
    [
        # A stored credential alone must never send passages out.
        (RetrievalConfig(reranker_api_key=API_KEY), ["0"], 0),
        (RetrievalConfig(reranker_provider="jina", reranker_api_key=API_KEY), ["0"], 0),
        (
            RetrievalConfig(
                reranker_provider="jina",
                reranker_model="jina-reranker-v3.5",
                reranker_api_key=API_KEY,
                rerank_top_k=3,
            ),
            ["2"],
            1,
        ),
    ],
    ids=["key-only", "no-model", "enabled"],
)
def test_retrieval_contacts_the_provider_only_when_opted_in(
    provider: _Provider,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config: RetrievalConfig,
    expected_ids: list[str],
    request_count: int,
) -> None:
    class _Retriever:
        def __init__(self, top_k: int) -> None:
            self.top_k = top_k

        def retrieve(self, _query: str) -> list[NodeWithScore]:
            return _nodes()[: self.top_k]

    monkeypatch.setattr(
        retrievers, "build_retriever", lambda *_args, top_k, config: _Retriever(top_k)
    )
    monkeypatch.setattr(retrievers, "retrieval_config_from_settings", lambda: config)
    provider.reply = provider.json_reply({"results": [{"index": 2, "relevance_score": 0.9}]})

    assert _ids(retrievers.retrieve_nodes(object(), tmp_path, QUERY, top_k=1)) == expected_ids
    assert len(provider.requests) == request_count


def test_config_repr_hides_the_credential() -> None:
    assert API_KEY not in repr(RetrievalConfig(reranker_api_key=API_KEY))
