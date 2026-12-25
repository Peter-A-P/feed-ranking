"""Peak memory, apart from anything heavy: the engine benchmark imports it inside timed runs."""

from __future__ import annotations

from pathlib import Path


def peak_mb() -> float:
    """The process's peak resident memory; Linux only, as every benchmark is."""
    for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
        if line.startswith("VmHWM"):
            return int(line.split()[1]) / 1024
    raise RuntimeError("no VmHWM in /proc/self/status")
