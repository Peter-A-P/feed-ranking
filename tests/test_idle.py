"""The idle guard on the rented CPU machine: thirty idle minutes, a busy sample resets the
window, the lifetime cap bites even when busy, and /proc/stat is read correctly."""

from __future__ import annotations

from pathlib import Path

import pytest

from lede.ops.idle import (
    IdlePolicy,
    IdleTracker,
    busy_pct,
    guard,
    half_a_core_pct,
    read_cpu_times,
)

P = IdlePolicy(idle_minutes=30, busy_idle_pct=10, max_hours=12)


def test_idle_for_the_whole_window_powers_off_and_not_before() -> None:
    t = IdleTracker(P, started_at=0)
    assert t.observe(0, 2.0) is None
    assert t.observe(29 * 60, 2.0) is None
    assert t.observe(30 * 60, 2.0) is not None


def test_a_busy_sample_resets_the_window() -> None:
    t = IdleTracker(P, started_at=0)
    t.observe(0, 2.0)
    t.observe(20 * 60, 95.0)
    assert t.observe(45 * 60, 2.0) is None
    assert t.observe(75 * 60, 2.0) is not None


def test_the_lifetime_cap_powers_off_a_busy_machine() -> None:
    reason = IdleTracker(P, started_at=0).observe(12 * 3600, 99.0)
    assert reason is not None and "past 12" in reason


def test_proc_stat_is_read_as_idle_plus_iowait_over_the_first_eight_fields(
    tmp_path: Path,
) -> None:
    stat = tmp_path / "stat"
    stat.write_text("cpu  100 0 50 800 50 0 0 0 0 0\ncpu0 1 2 3 4\n")
    assert read_cpu_times(stat) == (850, 1000)
    assert busy_pct((850, 1000), (1700, 2000)) == pytest.approx(15.0)


def test_the_guard_acts_once_and_stops() -> None:
    now = [0.0]
    jiffies = [(0, 0)]
    acted: list[bool] = []

    def sleep(s: float) -> None:
        now[0] += s
        i, t = jiffies[-1]
        jiffies.append((i + 99, t + 100))  # 1% busy

    reason = guard(
        P,
        poll_s=60,
        clock=lambda: now[0],
        sleep=sleep,
        sample=lambda: jiffies[-1],
        act=lambda: acted.append(True),
        log=lambda _: None,
        max_polls=100,
    )
    assert reason is not None and acted == [True]
    assert now[0] == 31 * 60  # first idle sample at minute 1, thirty minutes later


def test_one_busy_core_on_sixteen_is_not_idle_by_default() -> None:
    """One core flat out on a 16-vCPU machine is 6.25% busy; the default threshold must sit
    below that, or a single-threaded step would be powered off half an hour in."""
    threshold = half_a_core_pct(16)
    assert threshold == pytest.approx(3.125)
    t = IdleTracker(IdlePolicy(busy_idle_pct=threshold), started_at=0)
    t.observe(0, 100 / 16)
    assert t.observe(60 * 60, 100 / 16) is None
