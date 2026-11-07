"""The idle guard for the rented CPU machine: powers it off when it has been idle for thirty
minutes or has run past its lifetime. Runs on the machine itself, as a systemd service, so a
dropped laptop connection cannot leave it billing (the lesson 16 and 17 paid for).

Idle means whole-machine CPU busy at or under a threshold on every sample across the window.
Busy is read from /proc/stat between two samples. Powering off is `shutdown -h now`; the
instance is launched with its shutdown behaviour set, so the machine stops billing for compute.
"""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class IdlePolicy:
    idle_minutes: float = 30.0
    busy_idle_pct: float = 10.0
    max_hours: float = 12.0


def read_cpu_times(stat: Path = Path("/proc/stat")) -> tuple[int, int]:
    """(idle, total) jiffies from the aggregate cpu line; idle includes iowait."""
    fields = stat.read_text().splitlines()[0].split()
    if fields[0] != "cpu":
        raise RuntimeError(f"unexpected first line in {stat}: {fields[0]}")
    values = [int(v) for v in fields[1:]]
    idle = values[3] + (values[4] if len(values) > 4 else 0)
    return idle, sum(values[:8])


def busy_pct(before: tuple[int, int], after: tuple[int, int]) -> float:
    d_idle = after[0] - before[0]
    d_total = after[1] - before[1]
    if d_total <= 0:
        return 0.0
    return 100.0 * (1.0 - d_idle / d_total)


@dataclass
class IdleTracker:
    policy: IdlePolicy
    started_at: float
    idle_since: float | None = None

    def observe(self, at: float, busy: float) -> str | None:
        """The reason to power off now, or None."""
        p = self.policy
        if at - self.started_at >= p.max_hours * 3600:
            return f"up {(at - self.started_at) / 3600:.1f} h, past {p.max_hours} h"
        if busy <= p.busy_idle_pct:
            if self.idle_since is None:
                self.idle_since = at
            if at - self.idle_since >= p.idle_minutes * 60:
                return f"idle {(at - self.idle_since) / 60:.0f} min at {busy:.1f}% CPU"
        else:
            self.idle_since = None
        return None


def power_off() -> None:
    subprocess.run(["sudo", "/usr/sbin/shutdown", "-h", "now"], check=False)


def guard(
    policy: IdlePolicy,
    poll_s: float = 60.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    sample: Callable[[], tuple[int, int]] = read_cpu_times,
    act: Callable[[], None] = power_off,
    log: Callable[[str], None] = print,
    max_polls: int | None = None,
) -> str | None:
    tracker = IdleTracker(policy, started_at=clock())
    before = sample()
    polls = 0
    while max_polls is None or polls < max_polls:
        polls += 1
        sleep(poll_s)
        after = sample()
        reason = tracker.observe(clock(), busy_pct(before, after))
        before = after
        if reason is not None:
            log(f"powering off: {reason}")
            act()
            return reason
    return None
