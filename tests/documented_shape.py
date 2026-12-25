"""The trace and the `--json` shape as `docs/ARCHITECTURE.md` shows them.

Not a test module. The unit tests compare it with a run built by hand, and the
integration tests with real ones.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ARCHITECTURE = Path(__file__).resolve().parents[1] / "docs" / "ARCHITECTURE.md"


def documented_example() -> dict[str, Any]:
    """The JSON example under "The `--json` shape"."""
    example: dict[str, Any] = _example_under("#### The `--json` shape")
    return example


def documented_tool_calls() -> list[dict[str, Any]]:
    """The two calls under "One tool call": one that ran, and one that was refused."""
    calls: list[dict[str, Any]] = _example_under("##### One tool call")
    return calls


def documented_relaxation() -> dict[str, Any]:
    """The one under "One relaxation"."""
    (step,) = _example_under("##### One relaxation")
    return dict(step)


def documented_trace() -> str:
    """The first plain block under "What `scout ask` prints"."""
    text = ARCHITECTURE.read_text(encoding="utf-8")
    section = text[text.index("### What `scout ask` prints") :]
    block = re.search(r"\n```\n(.*?)\n```", section, re.DOTALL)
    assert block, "docs/ARCHITECTURE.md shows no trace"
    return block.group(1)


def _example_under(heading: str) -> Any:
    text = ARCHITECTURE.read_text(encoding="utf-8")
    block = re.search(r"```json\n(.*?)\n```", text[text.index(heading) :], re.DOTALL)
    assert block, f"docs/ARCHITECTURE.md has no JSON example under {heading!r}"
    return json.loads(block.group(1))


def key_differences(documented: Any, emitted: Any, path: str = "$") -> list[str]:
    """Every place the two documents disagree on keys, at any depth.

    Values are not compared -- the example is illustrative -- but wherever
    both sides have an object, they must have the same keys in the same order,
    and wherever both have a non-empty list, its first elements must agree.
    """
    if isinstance(documented, dict) and isinstance(emitted, dict):
        if list(documented) != list(emitted):
            return [f"{path}: documented {list(documented)}, emitted {list(emitted)}"]
        return [
            difference
            for key in documented
            for difference in key_differences(documented[key], emitted[key], f"{path}.{key}")
        ]
    if isinstance(documented, list) and isinstance(emitted, list) and documented and emitted:
        return key_differences(documented[0], emitted[0], f"{path}[0]")
    return []
