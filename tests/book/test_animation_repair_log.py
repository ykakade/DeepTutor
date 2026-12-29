"""A failed animation keeps its rejected scenes, away from the page itself."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from deeptutor.agents.math_animator.models import GeneratedCode, RenderResult
from deeptutor.agents.math_animator.pipeline import MathAnimatorPipeline
from deeptutor.agents.math_animator.renderer import ManimRenderError
from deeptutor.book.blocks.animation import AnimationGenerator
from deeptutor.book.blocks.base import BlockContext
from deeptutor.book.models import Block, BlockStatus, BlockType, Book, Chapter, Page
from deeptutor.book.repair_log import (
    RepairLog,
    SceneVersion,
    redact,
    render_repair_log,
)
from deeptutor.book.storage import BookStorage
from deeptutor.services.path_service import PathService

KEY = "fixture-key-0123456789"


@pytest.fixture
def storage(tmp_path):
    store = BookStorage(path_service=PathService(workspace_root=tmp_path))
    store.save_book(Book(id="bk", title="Demo"))
    return store


@pytest.fixture
def animate(monkeypatch, storage):
    """Run the real generator and retry loop with a scripted renderer and repairer."""

    block = Block(id="blk", type=BlockType.ANIMATION)
    page = Page(id="pg", book_id="bk", blocks=[block])

    async def run(*, render, repair, code="scene 0"):
        pipeline = MathAnimatorPipeline.__new__(MathAnimatorPipeline)
        pipeline.manim_runtime = object()
        pipeline.workspace_output_dir = pipeline.workspace_root = None
        pipeline.workspace_id = ""
        pipeline.enable_visual_review = False
        pipeline.run_analysis = AsyncMock(return_value=SimpleNamespace(learning_goal=""))
        pipeline.run_design = AsyncMock()
        pipeline.run_summary = AsyncMock(
            return_value=SimpleNamespace(summary_text="", key_points=[])
        )
        if isinstance(code, Exception):
            pipeline.run_code_generation = AsyncMock(side_effect=code)
        else:
            pipeline.run_code_generation = AsyncMock(return_value=GeneratedCode(code=code))

        async def repair_and_report(**kwargs):
            repaired = await repair(**kwargs)
            await kwargs["on_progress"](None)
            return repaired

        pipeline.repair_agent = SimpleNamespace(repair=repair_and_report)
        prefix = "deeptutor.agents.math_animator."
        monkeypatch.setattr("deeptutor.modules.catalog.require_module", lambda *_: None)
        monkeypatch.setattr("deeptutor.book.blocks.animation.require_manim_runtime", object)
        monkeypatch.setattr(
            "deeptutor.services.llm.config.get_llm_config",
            lambda: SimpleNamespace(api_key=[KEY], base_url=None, api_version=None),
        )
        monkeypatch.setattr(prefix + "pipeline.MathAnimatorPipeline", lambda **_: pipeline)
        monkeypatch.setattr(
            prefix + "pipeline.ManimRenderService", lambda *_, **__: SimpleNamespace(render=render)
        )
        monkeypatch.setattr(
            prefix + "pipeline.get_math_animator_params", lambda: {"repair_timeout": 0.05}
        )
        monkeypatch.setattr(prefix + "layout_probe.geometry_review", AsyncMock(return_value=None))
        ctx = BlockContext(
            book_id="bk",
            chapter=Chapter(title="Demo"),
            page=page,
            block=block,
            stream=AsyncMock(),
            storage=storage,
        )
        await AnimationGenerator().generate(ctx)
        storage.save_page(page)
        return block, ctx

    return run


async def _always_fails(*, code, **_):
    raise ManimRenderError(
        f"private traceback for {code} with {KEY}", summary="Manim exited with code 1."
    )


async def _next_scene(**kwargs):
    return GeneratedCode(code=f"scene {kwargs['attempt']}")


async def _never_returns(**_):
    await asyncio.Event().wait()


@pytest.mark.asyncio
async def test_exhausted_repairs_keep_every_version_out_of_the_page(animate, storage):
    block, ctx = await animate(render=_always_fails, repair=_next_scene)

    log = storage.load_repair_log("bk", "pg", "blk")
    # The last version is the one that ended the run; a retry-only hook would miss it.
    assert [(v.attempt, v.code) for v in log.versions] == [(n, f"scene {n}") for n in range(5)]
    assert log.versions[0].error == "private traceback for scene 0 with ***"
    assert KEY not in log.model_dump_json()

    assert block.status == BlockStatus.ERROR
    assert block.metadata["failure"]["diagnostics"] == {"repair_log": True}
    events = str(ctx.stream.book_event.await_args_list)
    assert "scene 0" not in events and "private" not in events


@pytest.mark.asyncio
async def test_repair_deadline_keeps_the_error_that_started_the_repair(animate, storage):
    block, _ = await animate(render=_always_fails, repair=_never_returns)

    log = storage.load_repair_log("bk", "pg", "blk")
    assert [v.code for v in log.versions] == ["scene 0"]
    assert "timed out" in log.failure
    assert log.details["timeout_seconds"] == 0.05
    diagnostics = block.metadata["failure"]["diagnostics"]
    assert diagnostics["cause"] == "local_deadline"
    assert diagnostics["repair_log"] is True
    assert "private" not in storage.load_page("bk", "pg").model_dump_json()


@pytest.mark.asyncio
async def test_log_describes_only_the_latest_failure_and_goes_after_success(animate, storage):
    await animate(render=_always_fails, repair=_never_returns)
    await animate(render=_always_fails, repair=_never_returns, code="second run")
    assert [v.code for v in storage.load_repair_log("bk", "pg", "blk").versions] == ["second run"]

    # No scene was tried, so the previous scenes do not explain this failure.
    block, _ = await animate(render=_always_fails, repair=_next_scene, code=RuntimeError("down"))
    assert storage.load_repair_log("bk", "pg", "blk") is None
    assert "diagnostics" not in block.metadata["failure"]

    await animate(render=_always_fails, repair=_never_returns)

    async def renders(*, output_mode, quality, **_):
        return RenderResult(output_mode=output_mode, artifacts=[], quality=quality)

    block, _ = await animate(render=renders, repair=_next_scene)
    assert block.status == BlockStatus.READY
    assert storage.load_repair_log("bk", "pg", "blk") is None


@pytest.mark.asyncio
async def test_a_log_that_cannot_be_saved_does_not_hide_the_failure(animate, storage, monkeypatch):
    def full_disk(_log):
        raise OSError("No space left on device")

    monkeypatch.setattr(storage, "save_repair_log", full_disk)
    block, _ = await animate(render=_always_fails, repair=_never_returns)
    diagnostics = block.metadata["failure"]["diagnostics"]
    assert diagnostics["cause"] == "local_deadline"
    assert "repair_log" not in diagnostics


def _failed_page(storage, *block_ids):
    blocks = [Block(id=i, type=BlockType.ANIMATION, status=BlockStatus.ERROR) for i in block_ids]
    page = Page(id="pg", book_id="bk", blocks=blocks)
    storage.save_page(page)
    for block_id in block_ids:
        storage.save_repair_log(RepairLog(book_id="bk", page_id="pg", block_id=block_id))
    return page


def test_logs_go_with_their_block_and_page(storage):
    page = _failed_page(storage, "deleted", "retyped", "kept")
    page.blocks[1].type = BlockType.TEXT
    del page.blocks[0]
    storage.save_page(page)
    found = {i: storage.load_repair_log("bk", "pg", i) for i in ("deleted", "retyped", "kept")}
    assert [i for i, log in found.items() if log] == ["kept"]

    storage.delete_page("bk", "pg")
    assert storage.load_repair_log("bk", "pg", "kept") is None


@pytest.mark.parametrize("block_id", ["../../manifest", "a/b", ""])
def test_block_ids_cannot_leave_the_log_directory(storage, block_id):
    assert storage.load_repair_log("bk", "pg", block_id) is None
    with pytest.raises(ValueError):
        storage.delete_repair_log("bk", "pg", block_id)


def test_redaction_masks_credentials_and_the_home_directory(monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: Path("/home/ann"))
    text = "/home/ann/scene.py /home/anna/x sk-abcdef123 Bearer abcdef123 my-key"
    assert redact(text, secrets=["my-key", ""]) == ("~/scene.py /home/anna/x sk-*** Bearer *** ***")
    # In a container the home directory can be the root, which is in every path.
    monkeypatch.setattr(Path, "home", lambda: Path("/"))
    assert redact("/app/scene.py") == "/app/scene.py"


def test_download_survives_fences_in_the_scene():
    log = RepairLog(
        book_id="bk",
        page_id="pg",
        block_id="blk",
        failure="timed out",
        details={"model": "org/model"},
        versions=[
            SceneVersion(code='x = """\n```\n"""', error="first"),
            SceneVersion(attempt=1, code="pass", error="second"),
        ],
    )
    text = render_repair_log(log)
    assert '````python\nx = """\n```\n"""\n````' in text
    assert "- Model: org/model" in text
    assert text.index("## Generated scene") < text.index("## Repair 1")
