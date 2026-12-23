"""Print the test files one CI job runs, so the Python suite runs in parallel.

``python scripts/ci_test_files.py <part>`` prints that part's files. The slow
files are named below; ``rest`` is every other test file, so a new one always
runs without being listed here.
"""

from __future__ import annotations

import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parents[1] / "tests"

# The slowest files, so that no part takes much longer than the rest.
SLOW_PARTS: dict[str, tuple[str, ...]] = {
    "protocol": ("test_protocol_ground_up.py",),
    "publishing": ("test_publishing.py",),
    "frontier": ("test_public_frontier_benchmark.py", "test_protocol_overlap.py"),
    "hybrid": ("test_public_frontier_hybrid_score.py",),
}
PARTS = (*SLOW_PARTS, "rest")

# These exercise the experimental external agent harness (autoagent/). They
# spawn slow subprocesses and need a sidecar runtime that a stock runner lacks,
# so they run locally only.
LOCAL_ONLY = (
    "test_public_frontier_harbor_task.py",
    "test_public_frontier_autoagent_harness.py",
    "test_public_frontier_autoagent_bootstrap.py",
)


def files_for(part: str) -> list[str]:
    """The test files of ``part``, as sorted paths under ``tests``."""
    if part in SLOW_PARTS:
        return sorted(SLOW_PARTS[part])
    if part != "rest":
        raise ValueError(f"part must be one of {PARTS}, got {part!r}")
    named = {name for names in SLOW_PARTS.values() for name in names}
    every = {path.relative_to(TESTS).as_posix() for path in TESTS.rglob("test_*.py")}
    return sorted(every - named - set(LOCAL_ONLY))


if __name__ == "__main__":
    print(" ".join(f"tests/{name}" for name in files_for(sys.argv[1])))
