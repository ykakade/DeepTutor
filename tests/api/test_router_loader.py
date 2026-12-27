"""Deferred schemas preserve routing, dependency admission and OpenAPI."""

import json
import shutil
import subprocess
import sys
from types import ModuleType

from fastapi import APIRouter, Depends, FastAPI, HTTPException, WebSocket
from fastapi.testclient import TestClient
import pytest

from deeptutor.api import router_index
from deeptutor.api import router_loader as module

FIXTURE_SOURCES = {"fixture.py": {"sha256": "fixture"}}


@pytest.fixture
def fixture_router(monkeypatch, tmp_path):
    fixture = ModuleType("_deferred_router_fixture")
    router = APIRouter()

    @router.get("/items/{item_id}", name="fixture_item")
    async def item(item_id: int, q: str = ""):
        return {"id": item_id, "q": q}

    @router.websocket("/socket")
    async def socket(ws: WebSocket):
        await ws.accept()
        await ws.send_json({"ok": True})
        await ws.close()

    fixture.router = router
    monkeypatch.setitem(sys.modules, fixture.__name__, fixture)
    reference = fixture.__name__ + ":router"
    patterns = [
        {"kind": "http", "path": "/items/{item_id}", "name": "fixture_item", "methods": ["GET"]},
        {"kind": "websocket", "path": "/socket", "name": "socket", "methods": []},
    ]
    path = tmp_path / "index.json"
    path.write_text(json.dumps({"sources": FIXTURE_SOURCES, "routers": {reference: patterns}}))
    monkeypatch.setattr(module, "INDEX_PATH", path)
    monkeypatch.setattr(module, "source_fingerprints", lambda: FIXTURE_SOURCES)
    return reference, path


def test_lazy_routes_keep_validation_methods_redirects_url_generation_and_websockets(
    fixture_router,
):
    ref, _ = fixture_router
    app = FastAPI()
    loader = module.RouterLoader(app, lazy=True)
    loader.include(ref, prefix="/api", tags=["fixture"])
    deferred = app.routes[-1]
    assert deferred.loaded is None
    assert str(app.url_path_for("fixture_item", item_id=7)) == "/api/items/7"
    with TestClient(app) as client:
        assert client.get("/missing").status_code == 404
        assert deferred.loaded is None
        assert client.post("/api/items/7").status_code == 405
        assert client.head("/api/items/7").status_code == 405
        loaded = deferred.loaded
        assert client.get("/api/items/7?q=value").json() == {"id": 7, "q": "value"}
        assert client.get("/api/items/bad").status_code == 422
        assert client.get("/api/items/7/", follow_redirects=False).status_code == 307
        with client.websocket_connect("/api/socket") as ws:
            assert ws.receive_json() == {"ok": True}
        assert deferred.loaded is loaded


def test_lazy_route_authentication_is_original_dependency(fixture_router):
    ref, _ = fixture_router
    app = FastAPI()

    async def deny():
        raise HTTPException(403, "fixture denied")

    loader = module.RouterLoader(app, lazy=True)
    loader.include(ref, prefix="/api", dependencies=[Depends(deny)])
    with TestClient(app) as client:
        assert client.get("/api/items/7").status_code == 403
    app.dependency_overrides[deny] = lambda: None
    with TestClient(app) as client:
        assert client.get("/api/items/7").status_code == 200


@pytest.mark.parametrize(
    "stale",
    [
        {"fingerprint": "pre-migration index"},
        {"sources": {}},
        {"sources": {"fixture.py": {"sha256": "changed"}}},
        {"sources": {**FIXTURE_SOURCES, "deleted.py": {"sha256": "deleted"}}},
        {"sources": {"renamed.py": FIXTURE_SOURCES["fixture.py"]}},
    ],
    ids=["old-format", "added", "changed", "deleted", "renamed"],
)
def test_lazy_and_eager_openapi_identical_and_stale_index_loads_eagerly(fixture_router, stale):
    ref, path = fixture_router
    lazy, eager = FastAPI(), FastAPI()
    module.RouterLoader(lazy, lazy=True).include(ref, prefix="/api", tags=["fixture"])
    module.RouterLoader(eager).include(ref, prefix="/api", tags=["fixture"])
    assert lazy.openapi() == eager.openapi()
    assert not any(isinstance(r, module.DeferredRouter) for r in lazy.routes)
    # Keep the routes intact, so only the source comparison can reject the index.
    path.write_text(json.dumps({**stale, "routers": json.loads(path.read_text())["routers"]}))
    fallback = FastAPI()
    module.RouterLoader(fallback, lazy=True).include(ref, prefix="/api", tags=["fixture"])
    assert not any(isinstance(r, module.DeferredRouter) for r in fallback.routes)
    assert fallback.openapi() == eager.openapi()


def test_repository_index_matches_router_sources():
    index = json.loads(module.INDEX_PATH.read_text())
    assert index["sources"] == module.source_fingerprints(), "Run scripts/build_router_index.py"
    from deeptutor.api.main import _router_loader

    for reference, router in _router_loader.records.items():
        if reference not in index["routers"]:
            continue
        expected = [
            (r.path, r.name, sorted(getattr(r, "methods", None) or [])) for r in router.routes
        ]
        actual = [(r["path"], r["name"], r["methods"]) for r in index["routers"][reference]]
        assert expected == actual, reference


def test_router_index_is_read_as_utf8_regardless_of_locale(tmp_path, monkeypatch):
    from pathlib import Path

    real = Path.read_text

    def read_text(self, encoding=None, errors=None, *args, **kwargs):
        return real(self, encoding=encoding or "cp1252", errors=errors, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    index_path = tmp_path / "router_index.json"
    index_path.write_text(
        json.dumps(
            {
                "sources": FIXTURE_SOURCES,
                "routers": {
                    "fixture:router": [
                        {
                            "kind": "http",
                            "path": "/x",
                            "name": "\u00c1LGEBRA",
                            "methods": ["GET"],
                        }
                    ]
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(module, "INDEX_PATH", index_path)
    monkeypatch.setattr(module, "source_fingerprints", lambda: FIXTURE_SOURCES)

    loader = module.RouterLoader(FastAPI(), lazy=True)
    assert "fixture:router" in loader.index
    assert loader.index["fixture:router"][0]["name"] == "\u00c1LGEBRA"


@pytest.fixture
def router_sources(monkeypatch, tmp_path):
    routers = tmp_path / "routers"
    (routers / "nested").mkdir(parents=True)
    (routers / "b.py").write_bytes(b"b")
    (routers / "nested" / "a.py").write_bytes(b"nested")
    (routers / "nested.py").write_bytes(b"module")
    (routers / "notes.txt").write_bytes(b"not a router source")
    monkeypatch.setattr(router_index, "ROUTERS_PATH", routers)
    monkeypatch.setattr(router_index, "INDEX_PATH", tmp_path / "router_index.json")
    router_index.INDEX_PATH.write_text(
        json.dumps({"sources": router_index.source_fingerprints(), "routers": {}})
    )
    return routers


def test_source_fingerprints_are_sorted_posix_paths_with_independent_digests(router_sources):
    before = router_index.source_fingerprints()
    assert list(before) == ["b.py", "nested.py", "nested/a.py"]

    (router_sources / "b.py").write_bytes(b"changed")
    after = router_index.source_fingerprints()
    assert [path for path in before if before[path] != after[path]] == ["b.py"]


def test_router_index_check_accepts_current_sources(router_sources, capsys):
    router_index.main()
    assert "matches the router sources" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("change", "reported"),
    [
        (lambda root: (root / "b.py").write_bytes(b"changed"), "b.py"),
        (lambda root: (root / "added.py").write_bytes(b""), "added.py"),
        (lambda root: (root / "b.py").unlink(), "b.py"),
        (lambda root: (root / "b.py").rename(root / "c.py"), "b.py, c.py"),
    ],
    ids=["changed", "added", "deleted", "renamed"],
)
def test_router_index_check_names_stale_sources(router_sources, change, reported):
    change(router_sources)
    with pytest.raises(SystemExit, match=rf"out of date for: {reported}\. Run python"):
        router_index.main()


@pytest.mark.parametrize("content", ['{"fingerprint": "old"}', '{"sources": "old"}', "<<<<<<<"])
def test_router_index_check_rejects_unreadable_fingerprints(router_sources, content):
    router_index.INDEX_PATH.write_text(content)
    with pytest.raises(SystemExit, match="Cannot read the router index fingerprints"):
        router_index.main()


@pytest.mark.skipif(shutil.which("git") is None, reason="requires git")
def test_updates_to_neighbouring_sources_merge_without_conflict(tmp_path):
    base = module.INDEX_PATH.read_text(encoding="utf-8")
    index = json.loads(base)
    first, second = list(index["sources"])[:2]

    def edit(name, source, digest):
        path = tmp_path / name
        recorded = index["sources"][source]["sha256"]
        # Edit the committed text so this covers the layout Git really merges.
        path.write_text(
            base.replace(
                f'"{source}": {{\n      "sha256": "{recorded}"',
                f'"{source}": {{\n      "sha256": "{digest}"',
            ),
            encoding="utf-8",
        )
        return path

    ours = edit("ours", first, "ours")
    theirs = edit("theirs", second, "theirs")
    ancestor = tmp_path / "base"
    ancestor.write_text(base, encoding="utf-8")

    merged = subprocess.run(
        ["git", "merge-file", "-p", str(ours), str(ancestor), str(theirs)],
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    assert merged.returncode == 0, merged.stderr
    index["sources"][first]["sha256"] = "ours"
    index["sources"][second]["sha256"] = "theirs"
    assert json.loads(merged.stdout) == index
