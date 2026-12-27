"""Check the generated router index without loading the API."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

INDEX_PATH = Path(__file__).with_name("router_index.json")
ROUTERS_PATH = Path(__file__).with_name("routers")


def source_fingerprints() -> dict[str, dict[str, str]]:
    """Map each router source, by relative POSIX path, to its content digest.

    Each digest sits in its own object so that, in the indented index, unchanged
    lines separate neighbouring entries and Git can merge independent updates.
    """
    paths = {path.relative_to(ROUTERS_PATH).as_posix(): path for path in ROUTERS_PATH.rglob("*.py")}
    return {
        name: {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for name, path in sorted(paths.items())
    }


def main() -> None:
    try:
        recorded = json.loads(INDEX_PATH.read_text(encoding="utf-8"))["sources"]
        if not isinstance(recorded, dict):
            raise TypeError("sources must be an object")
    except (KeyError, OSError, TypeError, ValueError) as exc:
        raise SystemExit(
            f"Cannot read the router index fingerprints: {exc}. "
            "Run python scripts/build_router_index.py."
        ) from exc

    current = source_fingerprints()
    stale = sorted(
        name for name in recorded.keys() | current.keys() if recorded.get(name) != current.get(name)
    )
    if stale:
        raise SystemExit(
            f"The router index is out of date for: {', '.join(stale)}. "
            "Run python scripts/build_router_index.py."
        )

    print("The router index matches the router sources.")


if __name__ == "__main__":
    main()
