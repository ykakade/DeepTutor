"""The scene code and errors behind a failed animation block.

A block's own metadata travels with its page: to readers of a shared book, over
the event stream and into copied diagnostics. Generated code and raw renderer
output therefore stay out of it and live in a separate file that only an editor
of the book can download. ``BookStorage`` owns where that file is and when it
goes away; this module owns what is in it.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
import re
import time
from typing import Any

from pydantic import BaseModel, Field

from deeptutor.services.fetch.base import redact_fetch_error

MAX_CODE_CHARS = 200_000
MAX_ERROR_CHARS = 20_000


class SceneVersion(BaseModel):
    """One version of the scene that did not pass, and why."""

    # 0 is the generated scene, n is the result of repair attempt n.
    attempt: int = 0
    code: str = ""
    error: str = ""
    rejected_at: float = 0.0


class RepairLog(BaseModel):
    book_id: str
    page_id: str
    block_id: str
    failed_at: float = 0.0
    # What ended the run. It can differ from the last version's error, for
    # example when the repair request itself timed out.
    failure: str = ""
    details: dict[str, Any] = Field(default_factory=dict)
    versions: list[SceneVersion] = Field(default_factory=list)


def _path_spellings(path: Path) -> set[str]:
    text = str(path)
    return {text, path.as_posix(), text.replace("\\", "\\\\")}


def redact(text: str, *, secrets: Iterable[str] = ()) -> str:
    """Mask credentials and the home directory, which usually names the user."""
    for secret in secrets:
        if secret:
            text = text.replace(secret, "***")
    home = Path.home()
    if home != Path(home.anchor):
        for spelling in _path_spellings(home):
            # Do not turn /home/ann into ~ inside /home/anna.
            text = re.sub(re.escape(spelling) + r"(?![\w.-])", "~", text)
    return redact_fetch_error(text, limit=len(text))


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    # Tracebacks end with the actual cause and code starts with the scene, so
    # keep both ends.
    half = limit // 2
    return f"{text[:half]}\n[… {len(text) - 2 * half} characters left out …]\n{text[-half:]}"


class RepairLogRecorder:
    """Collect rejected scene versions while an animation is being rendered."""

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        self.secrets = tuple(secrets)
        self.versions: list[SceneVersion] = []

    def rejected(self, attempt: int, code: str, error: str) -> None:
        self.versions.append(
            SceneVersion(
                attempt=attempt,
                code=_clip(redact(code, secrets=self.secrets), MAX_CODE_CHARS),
                error=_clip(redact(error, secrets=self.secrets), MAX_ERROR_CHARS),
                rejected_at=time.time(),
            )
        )

    def build(
        self, *, book_id: str, page_id: str, block_id: str, failure: str, details: dict[str, Any]
    ) -> RepairLog:
        return RepairLog(
            book_id=book_id,
            page_id=page_id,
            block_id=block_id,
            failed_at=time.time(),
            failure=_clip(redact(failure, secrets=self.secrets), MAX_ERROR_CHARS),
            details=details,
            versions=self.versions,
        )


def _fenced(text: str, language: str = "") -> str:
    # The content may itself contain fences, so use a longer one.
    longest = max((len(run) for run in re.findall(r"`{3,}", text)), default=2)
    fence = "`" * (longest + 1)
    return f"{fence}{language}\n{text.rstrip()}\n{fence}"


def _timestamp(seconds: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(seconds))


def repair_log_filename(log: RepairLog) -> str:
    return f"animation-repair-{log.block_id}.md"


def render_repair_log(log: RepairLog) -> str:
    """One Markdown file that reads in order and can be attached to a bug report."""
    parts = [
        "# Animation repair log",
        "This file contains generated code and renderer output, which can quote the "
        "book's content. Check it before you share it.",
        f"- Book: `{log.book_id}`\n- Page: `{log.page_id}`\n- Block: `{log.block_id}`\n"
        f"- Failed at: {_timestamp(log.failed_at)}",
    ]
    labels = (
        ("model", "Model"),
        ("attempt", "Repair attempt"),
        ("request", "Model request"),
        ("timeout_seconds", "Time limit (s)"),
        ("reasoning_chars", "Reasoning characters"),
        ("output_chars", "Output characters"),
        ("finish_reason", "Finish reason"),
    )
    rows = [f"- {label}: {log.details[key]}" for key, label in labels if key in log.details]
    if rows:
        parts += ["## Last repair request", "\n".join(rows)]
    parts += ["## Final error", _fenced(log.failure)]
    for version in log.versions:
        title = f"Repair {version.attempt}" if version.attempt else "Generated scene"
        parts += [
            f"## {title}",
            f"Rejected at {_timestamp(version.rejected_at)}",
            _fenced(version.error),
            _fenced(version.code, "python"),
        ]
    return "\n\n".join(parts) + "\n"


__all__ = [
    "RepairLog",
    "RepairLogRecorder",
    "SceneVersion",
    "redact",
    "render_repair_log",
    "repair_log_filename",
]
