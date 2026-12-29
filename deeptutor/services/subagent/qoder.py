"""Qoder CLI backend — drive the local ``qodercli`` in headless print mode.

Uses ``qodercli -p --output-format stream-json``. The event vocabulary follows
Claude Code's (``system`` / ``assistant`` / ``user`` / ``stream_event`` /
``result``), so tool rows and token deltas reuse that decoder. These differences
are why Qoder is a backend of its own:

* **Command line.** The prompt is a positional argument, ``--verbose`` is an
  unknown option, reasoning depth is ``--reasoning-effort`` and images have a
  real ``--attachment`` flag.
* **One block per event.** Qoder sends each finished content block as its own
  ``assistant`` event, without the block's index. A block is matched back to its
  streamed row by content; otherwise an answer that follows reasoning would show
  up twice.
* **Failures.** A ``result`` can carry ``is_error`` with ``subtype: success``,
  and a signed-out CLI writes only to stderr. Neither is an answer.

The npm package also installs a ``qoder`` command, but that one is a dispatcher
that can open the Qoder IDE. ``qodercli`` is always the CLI.

Auth and config are inherited from the user's ``~/.qoder`` sign-in or from the
``QODER_*`` environment variables — no token is ever handled here.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from deeptutor.services.subagent.base import OnEvent
from deeptutor.services.subagent.claude_code import (
    ClaudeCodeBackend,
    _content_blocks,
    _merge,
    _message_id,
    _parse_json,
    _render_tool_use,
)
from deeptutor.services.subagent.config import BackendConfig
from deeptutor.services.subagent.process import (
    not_found_detail,
    probe_version,
    stream_process_lines,
)
from deeptutor.services.subagent.types import (
    EVENT_ERROR,
    EVENT_LOG,
    EVENT_REASONING,
    EVENT_TEXT,
    EVENT_TOOL,
    ConsultResult,
    DetectResult,
    SubagentEvent,
)

logger = logging.getLogger(__name__)

NOT_FOUND_DETAIL = (
    "Qoder CLI (qodercli) not found on PATH. Install it from "
    "https://docs.qoder.com/cli/installation."
)
SIGN_IN_DETAIL = (
    "Qoder CLI is not signed in. Run `qodercli login` on the machine that runs "
    "DeepTutor, or set QODER_PERSONAL_ACCESS_TOKEN for the DeepTutor server."
)

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def clean_cli_text(line: str) -> str:
    """Drop the colour codes Qoder writes even when stderr is not a terminal."""
    return _ANSI_ESCAPE_RE.sub("", line).strip()


def describe_failure(text: str) -> str:
    """Replace the CLI's "run /login" advice, which only works inside its TUI."""
    return SIGN_IN_DETAIL if "not logged in" in text.lower() else text


class QoderBackend(ClaudeCodeBackend):
    kind = "qoder"
    display_name = "Qoder CLI"
    cli_command = "qodercli"

    async def detect(self) -> DetectResult:
        ok, text = await probe_version([self.cli_command, "--version"])
        return DetectResult(
            kind=self.kind,
            display_name=self.display_name,
            available=ok,
            version=text if ok else "",
            detail="" if ok else not_found_detail(text, NOT_FOUND_DETAIL),
        )

    def _build_command(
        self,
        question: str,
        *,
        session_id: str | None,
        config: BackendConfig,
        images: list[str] | None = None,
    ) -> list[str]:
        cmd = [
            self.cli_command,
            "-p",
            "--output-format",
            "stream-json",
            "--include-partial-messages",
        ]
        if session_id:
            cmd += ["--resume", session_id]
        if config.permission_mode:
            cmd += ["--permission-mode", config.permission_mode]
        if config.model:
            cmd += ["--model", config.model]
        if config.effort:
            cmd += ["--reasoning-effort", config.effort]
        if config.system_prompt.strip():
            cmd += ["--append-system-prompt", config.system_prompt]
        for image in images or []:
            cmd += ["--attachment", image]
        cmd += list(config.extra_args)
        # ``--`` ends any list-valued option in extra_args, but the CLI still
        # rejects a prompt that itself starts with ``--`` ("unknown option"). A
        # leading newline keeps such a question a prompt.
        cmd += ["--", f"\n{question}" if question.startswith("-") else question]
        return cmd

    async def consult(
        self,
        question: str,
        *,
        on_event: OnEvent,
        cwd: str | None = None,
        session_id: str | None = None,
        config: BackendConfig | None = None,
        images: list[str] | None = None,
        partner_id: str | None = None,  # noqa: ARG002 — partner-only; ignored here
    ) -> ConsultResult:
        config = config or BackendConfig()
        cmd = self._build_command(question, session_id=session_id, config=config, images=images)
        result = ConsultResult(session_id=session_id)
        assistant_text: list[str] = []
        # ``msg_id`` / ``blocks`` are filled by the shared delta decoder;
        # ``finished`` holds the blocks and tool calls already reported.
        stream: dict[str, Any] = {"msg_id": "", "blocks": {}, "finished": set()}
        last_stderr = ""

        async def emit(
            kind: str, text: str, raw: dict[str, Any], meta: dict[str, Any] | None = None
        ) -> None:
            result.event_count += 1
            await on_event(SubagentEvent(kind=kind, text=text, raw=raw, meta=meta or {}))

        try:
            async for channel, line in stream_process_lines(cmd, cwd=cwd):
                if channel == "exit":
                    if line != "0" and result.success and not result.final_text:
                        result.success = False
                        result.error = (
                            describe_failure(last_stderr) or f"qodercli exited with code {line}"
                        )
                        await emit(EVENT_ERROR, result.error, {"returncode": line})
                    continue
                event = _parse_json(line) if channel == "stdout" else None
                if event is not None:
                    await self._handle_event(event, result, assistant_text, stream, emit)
                    continue
                text = clean_cli_text(line)
                if text:
                    if channel == "stderr":
                        last_stderr = text
                    await emit(EVENT_LOG, text, {"stream": channel})
        except Exception as exc:  # pragma: no cover - defensive: surface, don't crash the turn
            logger.warning("qoder consult failed: %s", exc, exc_info=True)
            result.success = False
            result.error = str(exc)
            await emit(EVENT_ERROR, str(exc), {})

        if not result.final_text and assistant_text:
            result.final_text = "\n".join(assistant_text).strip()
        return result

    async def _handle_event(
        self,
        event: dict[str, Any],
        result: ConsultResult,
        assistant_text: list[str],
        stream: dict[str, Any],
        emit: Any,
    ) -> None:
        etype = str(event.get("type") or "")
        nested = bool(event.get("parent_tool_use_id"))
        if nested:
            # A nested agent reports its own session. Keeping that id would make
            # the next consult resume the helper instead of this conversation.
            event = {key: value for key, value in event.items() if key != "session_id"}
        elif event.get("session_id"):
            result.session_id = str(event["session_id"])

        if etype == "assistant":
            # Replayed history after a compaction is not new output, and a failed
            # API call is reported by the ``result`` event that follows it.
            if not event.get("isVisibleInTranscriptOnly") and not event.get("isApiErrorMessage"):
                await self._handle_assistant(event, assistant_text, stream, emit)
            return

        if etype == "stream_event" and nested:
            # Its deltas would reset the main message's blocks.
            return

        if etype == "system" and event.get("subtype") in ("model_queue_status", "api_retry"):
            # Both can hold a run for minutes; say why instead of going quiet.
            await emit(EVENT_LOG, _render_wait(event), event)
            return

        if etype == "result" and (
            event.get("is_error") or str(event.get("subtype") or "success") != "success"
        ):
            result.success = False
            result.error = describe_failure(_result_error(event))
            await emit(EVENT_ERROR, result.error, event)
            return

        if etype in ("system", "user", "stream_event", "result"):
            await super()._handle_event(event, result, assistant_text, stream, emit)
        # Everything else is host bookkeeping (command lifecycle, tool progress,
        # prompt suggestions) that the CLI does not show as output either.

    async def _handle_assistant(
        self,
        event: dict[str, Any],
        assistant_text: list[str],
        stream: dict[str, Any],
        emit: Any,
    ) -> None:
        msg_id = _message_id(event) or stream["msg_id"]
        finished: set[tuple[str, str]] = stream["finished"]
        for block in _content_blocks(event):
            btype = str(block.get("type") or "")
            if btype == "tool_use":
                call = ("tool", str(block.get("id") or ""))
                if not call[1] or call not in finished:
                    finished.add(call)
                    await emit(EVENT_TOOL, _render_tool_use(block), block)
                continue
            if btype not in ("text", "thinking"):
                continue
            text = str(block.get(btype) or "").strip()
            if not text:
                continue
            index = _streamed_index(stream, msg_id, text)
            key = (msg_id, f"{btype}:{text if index is None else index}")
            if key in finished:
                continue
            finished.add(key)
            # A block that was never streamed has no row to finish, so it gets
            # no merge id and stands on its own.
            if btype == "text":
                assistant_text.append(text)
                meta = None if index is None else _merge("txt", msg_id, index)
                await emit(EVENT_TEXT, text, block, meta)
            else:
                meta = None if index is None else _merge("rsn", msg_id, index)
                await emit(EVENT_REASONING, text, block, meta)


def _streamed_index(stream: dict[str, Any], msg_id: str, text: str) -> Any:
    """The index under which ``text`` was streamed in this message, if it was."""
    if msg_id != stream["msg_id"]:
        return None
    for index, streamed in stream["blocks"].items():
        if streamed.strip() == text:
            return index
    return None


def _render_wait(event: dict[str, Any]) -> str:
    if event.get("subtype") == "api_retry":
        attempt, limit = event.get("attempt"), event.get("max_retries")
        return f"Retrying the model request ({attempt}/{limit}): {event.get('error') or 'unknown'}"
    if event.get("status") == "ready":
        return "Model capacity is available again"
    ahead = event.get("queue_count")
    return "Waiting for model capacity" + (f" · {ahead} in queue" if ahead else "")


def _result_error(event: dict[str, Any]) -> str:
    errors = event.get("errors")
    parts = [str(e).strip() for e in errors] if isinstance(errors, list) else []
    text = "\n".join(part for part in parts if part)
    return (
        text
        or str(event.get("error_message") or "").strip()
        or str(event.get("result") or "").strip()
        or f"qodercli reported {event.get('subtype') or 'an error'}"
    )


__all__ = ["QoderBackend"]
