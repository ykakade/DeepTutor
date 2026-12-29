"""Qoder CLI (``qodercli``) subagent backend (#2735).

The event shapes follow ``@qoder-ai/qoder-agent-sdk`` 1.0.63 and the flags were
checked against ``@qoder-ai/qodercli`` 1.2.7. The process tests run a real child
that plays the CLI, so argument passing and stderr handling are covered too.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import sys
from typing import Any

import pytest

from deeptutor.services.subagent import get_backend, list_backend_kinds
from deeptutor.services.subagent import models as models_mod
from deeptutor.services.subagent.config import BackendConfig, settings_from_dict
from deeptutor.services.subagent.qoder import SIGN_IN_DETAIL, QoderBackend

NOT_SIGNED_IN = "\x1b[31mNot logged in · Please run /login\x1b[0m"
MODEL_LIST = "MODEL\nAuto (auto)\nQwen Max (Preview) (qwen-max-preview)\nultimate\n"


@pytest.fixture(autouse=True)
def _no_cached_models(monkeypatch):
    monkeypatch.setattr(models_mod, "_qoder_models_cache", None)


async def _consult(monkeypatch, *events: dict[str, Any], exit_code: str = "0", stderr: str = ""):
    async def _fake(cmd, cwd=None, **kwargs):  # noqa: ARG001
        for event in events:
            yield "stdout", json.dumps(event)
        if stderr:
            yield "stderr", stderr
        yield "exit", exit_code

    monkeypatch.setattr("deeptutor.services.subagent.qoder.stream_process_lines", _fake)
    seen: list[Any] = []

    async def on_event(event):
        seen.append(event)

    result = await QoderBackend().consult("q", on_event=on_event)
    return result, seen


def _assistant(block: dict[str, Any], **extra: Any) -> dict[str, Any]:
    """One finished block per event, without its index — how Qoder sends them."""
    message = {"id": "m1", "role": "assistant", "content": [block]}
    return {"type": "assistant", "message": message, "session_id": "s1", **extra}


def _delta(index: int, kind: str, text: str, **extra: Any) -> dict[str, Any]:
    delta = {"type": f"{kind}_delta", kind: text}
    event = {"type": "content_block_delta", "index": index, "delta": delta}
    return {"type": "stream_event", "event": event, "session_id": "s1", **extra}


def _message_start(message_id: str = "m1", **extra: Any) -> dict[str, Any]:
    event = {"type": "message_start", "message": {"id": message_id}}
    return {"type": "stream_event", "event": event, "session_id": "s1", **extra}


def _success(text: str) -> dict[str, Any]:
    return {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": text,
        "session_id": "s1",
    }


# ---- command line ------------------------------------------------------------


def test_command_uses_qoder_flags() -> None:
    cmd = QoderBackend()._build_command(
        "what changed?",
        session_id="s1",
        config=BackendConfig(
            model="ultimate",
            effort="high",
            system_prompt="be brief",
            extra_args=["--tools", "Read"],
        ),
        images=["/tmp/a.png", "/tmp/b.png"],
    )

    assert cmd[:4] == ["qodercli", "-p", "--output-format", "stream-json"]
    assert cmd[cmd.index("--resume") + 1] == "s1"
    assert cmd[cmd.index("--permission-mode") + 1] == "bypassPermissions"
    assert cmd[cmd.index("--model") + 1] == "ultimate"
    assert cmd[cmd.index("--reasoning-effort") + 1] == "high"
    assert cmd[cmd.index("--append-system-prompt") + 1] == "be brief"
    assert [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--attachment"] == [
        "/tmp/a.png",
        "/tmp/b.png",
    ]
    # The positional prompt comes last, after `--`, so `--tools` cannot take it.
    assert cmd[-4:] == ["--tools", "Read", "--", "what changed?"]
    # Claude Code flags that qodercli rejects.
    assert "--verbose" not in cmd
    assert "--effort" not in cmd


def test_unset_options_keep_the_cli_defaults() -> None:
    cmd = QoderBackend()._build_command("hi", session_id=None, config=BackendConfig())

    for flag in ("--model", "--reasoning-effort", "--append-system-prompt", "--resume"):
        assert flag not in cmd


def test_question_that_looks_like_an_option_stays_a_prompt() -> None:
    """qodercli 1.2.7 answers "unknown option" to `-- "--version please"`."""
    cmd = QoderBackend()._build_command("--version please", session_id=None, config=BackendConfig())

    assert cmd[-1] == "\n--version please"


# ---- event stream ------------------------------------------------------------


@pytest.mark.asyncio
async def test_streamed_answer_after_reasoning_finishes_its_own_row(monkeypatch) -> None:
    result, seen = await _consult(
        monkeypatch,
        {"type": "system", "subtype": "init", "model": "auto", "session_id": "s1"},
        _message_start(),
        _delta(0, "thinking", "let me see"),
        _delta(1, "text", "It is "),
        _delta(1, "text", "42."),
        _assistant({"type": "thinking", "thinking": "let me see"}),
        _assistant({"type": "text", "text": "It is 42."}),
        # The complete message repeats blocks that were already delivered.
        _assistant({"type": "text", "text": "It is 42."}),
        _success("It is 42."),
    )

    assert result.success is True
    assert result.final_text == "It is 42."
    assert result.session_id == "s1"
    assert [(e.kind, e.text, e.meta) for e in seen] == [
        ("log", "Session started · auto", {}),
        ("reasoning", "let me see", {"merge_id": "rsn:m1:0"}),
        ("text", "It is", {"merge_id": "txt:m1:1"}),
        ("text", "It is 42.", {"merge_id": "txt:m1:1"}),
        ("reasoning", "let me see", {"merge_id": "rsn:m1:0"}),
        ("text", "It is 42.", {"merge_id": "txt:m1:1"}),
    ]


@pytest.mark.asyncio
async def test_unstreamed_blocks_do_not_overwrite_each_other(monkeypatch) -> None:
    _, seen = await _consult(
        monkeypatch,
        _assistant({"type": "text", "text": "First."}),
        _assistant({"type": "text", "text": "Second."}),
        _success("Second."),
    )

    assert [(e.text, e.meta) for e in seen] == [("First.", {}), ("Second.", {})]


@pytest.mark.asyncio
async def test_tool_call_is_shown_once_with_its_result(monkeypatch) -> None:
    call = {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}}
    done = {"type": "tool_result", "tool_use_id": "t1", "content": "a.py"}
    _, seen = await _consult(
        monkeypatch,
        _assistant(call),
        _assistant(call),
        {"type": "user", "message": {"role": "user", "content": [done]}, "session_id": "s1"},
        _success("done"),
    )

    assert [(e.kind, e.text) for e in seen] == [
        ("tool", "Bash(ls)"),
        ("tool_result", "a.py"),
        ("text", "done"),
    ]


@pytest.mark.asyncio
async def test_nested_agent_does_not_take_over_the_session_or_the_stream(monkeypatch) -> None:
    child = {"parent_tool_use_id": "t1", "session_id": "child"}
    done = {"type": "tool_result", "tool_use_id": "t2", "content": "ok"}
    result, seen = await _consult(
        monkeypatch,
        _message_start(),
        _delta(0, "text", "Checking."),
        {**_message_start("m9"), **child},
        {**_delta(0, "text", "child text"), **child},
        {"type": "user", "message": {"role": "user", "content": [done]}, **child},
        _assistant({"type": "text", "text": "Checking."}),
    )

    assert result.session_id == "s1"
    assert [(e.kind, e.text) for e in seen] == [
        ("text", "Checking."),
        ("tool_result", "ok"),
        ("text", "Checking."),
    ]
    assert seen[0].meta == seen[-1].meta == {"merge_id": "txt:m1:0"}


@pytest.mark.asyncio
async def test_waits_are_explained_and_host_events_stay_hidden(monkeypatch) -> None:
    _, seen = await _consult(
        monkeypatch,
        {"type": "system", "subtype": "model_queue_status", "status": "queued", "queue_count": 3},
        {"type": "system", "subtype": "model_queue_status", "status": "ready"},
        {
            "type": "system",
            "subtype": "api_retry",
            "attempt": 1,
            "max_retries": 5,
            "error": "rate_limit",
        },
        {"type": "command_lifecycle", "command_uuid": "c", "state": "started"},
        {"type": "system", "subtype": "hook_started"},
    )

    assert [(e.kind, e.text) for e in seen] == [
        ("log", "Waiting for model capacity · 3 in queue"),
        ("log", "Model capacity is available again"),
        ("log", "Retrying the model request (1/5): rate_limit"),
    ]


# ---- failures ----------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("event", "error"),
    [
        ({"subtype": "error_during_execution", "errors": ["Quota used up"]}, "Quota used up"),
        ({"subtype": "error_max_turns", "errors": []}, "qodercli reported error_max_turns"),
        # The result text is the failure here, not an answer.
        ({"subtype": "success", "is_error": True, "result": "Model retired"}, "Model retired"),
        ({"subtype": "success", "is_error": True, "result": "Not logged in"}, SIGN_IN_DETAIL),
    ],
)
async def test_failed_result_is_an_error_and_not_an_answer(monkeypatch, event, error) -> None:
    result, seen = await _consult(
        monkeypatch,
        _assistant({"type": "text", "text": "API error"}, isApiErrorMessage=True),
        {"type": "result", "session_id": "s1", **event},
        exit_code="1",
    )

    assert (result.success, result.error, result.final_text) == (False, error, "")
    assert [(e.kind, e.text) for e in seen] == [("error", error)]


@pytest.mark.asyncio
async def test_exit_without_a_result_reports_the_last_stderr_line(monkeypatch) -> None:
    result, _ = await _consult(monkeypatch, exit_code="1", stderr="\x1b[31mBad config\x1b[0m")
    assert (result.success, result.error) == (False, "Bad config")

    result, _ = await _consult(monkeypatch, exit_code="3")
    assert result.error == "qodercli exited with code 3"


# ---- a real child process ----------------------------------------------------


@pytest.fixture
def fake_cli(tmp_path: Path, monkeypatch):
    """Put a ``qodercli`` on PATH that records its arguments and plays a script."""
    if os.name == "nt":
        pytest.skip("uses a POSIX executable script")

    def install(stdout: str = "", stderr: str = "", code: int = 0) -> Path:
        calls = tmp_path / "calls.jsonl"
        script = tmp_path / "qodercli"
        script.write_text(
            f"#!{sys.executable}\n"
            "import json, sys\n"
            "if '--version' in sys.argv:\n"
            "    print('1.2.7'); sys.exit(0)\n"
            f"open({str(calls)!r}, 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
            f"sys.stdout.buffer.write({stdout.encode()!r})\n"
            f"sys.stderr.buffer.write({stderr.encode()!r})\n"
            f"sys.exit({code})\n",
            encoding="utf-8",
        )
        script.chmod(script.stat().st_mode | stat.S_IXUSR)
        monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
        return calls

    return install


@pytest.mark.asyncio
async def test_signed_out_cli_explains_how_to_sign_in(fake_cli) -> None:
    fake_cli(stderr=NOT_SIGNED_IN + "\n", code=1)
    seen: list[Any] = []

    async def on_event(event):
        seen.append(event)

    result = await get_backend("qoder").consult("hi", on_event=on_event)

    assert (result.success, result.error, result.final_text) == (False, SIGN_IN_DETAIL, "")
    assert "qodercli login" in result.error
    assert [e.kind for e in seen] == ["log", "error"]
    assert "\x1b" not in seen[0].text


@pytest.mark.asyncio
async def test_consult_reads_a_real_process(fake_cli) -> None:
    calls = fake_cli(stdout=json.dumps(_success("four")) + "\n")

    async def on_event(event):  # noqa: ARG001
        return None

    result = await get_backend("qoder").consult("2+2?", on_event=on_event)

    assert (result.success, result.final_text, result.session_id) == (True, "four", "s1")
    assert json.loads(calls.read_text())[-2:] == ["--", "2+2?"]


# ---- registration, models and readiness --------------------------------------


@pytest.mark.asyncio
async def test_qoder_is_registered_and_detected(fake_cli) -> None:
    fake_cli()

    assert "qoder" in list_backend_kinds()
    detected = await get_backend("qoder").detect()
    assert (detected.available, detected.version, detected.detail) == (True, "1.2.7", "")


@pytest.mark.asyncio
async def test_missing_cli_points_to_the_install_page(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))

    detected = await get_backend("qoder").detect()
    options = await models_mod.sync_backend_options("qoder")

    assert detected.available is options.available is False
    assert "docs.qoder.com/cli/installation" in detected.detail
    assert options.detail == detected.detail


def test_settings_round_trip() -> None:
    raw = {"backends": {"qoder": {"model": "ultimate", "permission_mode": "acceptEdits"}}}
    config = settings_from_dict(settings_from_dict(raw).to_dict()).backend("qoder")

    assert (config.model, config.permission_mode) == ("ultimate", "acceptEdits")


def test_model_list_keeps_only_usable_keys() -> None:
    models = models_mod._parse_qoder_models(
        "A new version is available\n"
        + MODEL_LIST
        + "My Long Model (custom-provider/a-very-long-model-nam…)\n"
    )

    assert [(m.slug, m.display_name) for m in models] == [
        ("auto", "Auto"),
        ("qwen-max-preview", "Qwen Max (Preview)"),
        ("ultimate", "ultimate"),
    ]
    assert models_mod._parse_qoder_models("Something else\n") == []


@pytest.mark.asyncio
async def test_models_are_cached_until_the_user_syncs(fake_cli) -> None:
    calls = fake_cli(stdout=MODEL_LIST)

    first = await models_mod._qoder_options()
    again = await models_mod._qoder_options()
    assert [m.slug for m in again.models] == ["auto", "qwen-max-preview", "ultimate"]
    assert (first.catalog_source, first.detail) == ("cli", "")
    assert again.synced_at == first.synced_at
    assert len(calls.read_text().splitlines()) == 1

    await models_mod.sync_backend_options("qoder")
    assert [json.loads(line) for line in calls.read_text().splitlines()] == [["--list-models"]] * 2


@pytest.mark.asyncio
async def test_signed_out_cli_is_installed_but_says_what_is_missing(fake_cli) -> None:
    fake_cli(stderr="Not logged in. Run `qodercli login` to authenticate.\n", code=1)

    options = await models_mod.sync_backend_options("qoder")

    assert (options.available, options.models) == (True, [])
    assert (options.catalog_source, options.detail) == ("none", SIGN_IN_DETAIL)


@pytest.mark.asyncio
async def test_account_models_are_not_listed_for_other_users(fake_cli) -> None:
    calls = fake_cli(stdout=MODEL_LIST)

    options = await models_mod.list_backend_options(include_account_catalogs=False)

    qoder = next(option for option in options if option.kind == "qoder")
    assert (qoder.available, qoder.models, qoder.detail) == (True, [], "")
    assert not calls.exists()
