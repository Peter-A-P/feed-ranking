"""The data directory is never under OneDrive."""

from __future__ import annotations

from pathlib import Path

import pytest

from lede.paths import DataDirRefused, check_data_dir, data_dir


def test_a_onedrive_path_is_refused(tmp_path: Path) -> None:
    with pytest.raises(DataDirRefused):
        check_data_dir(tmp_path / "OneDrive" / "Desktop" / "data")


def test_a_path_under_the_onedrive_root_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "Sync"
    monkeypatch.setenv("OneDrive", str(root))
    with pytest.raises(DataDirRefused):
        check_data_dir(root / "data")


def test_lede_data_wins_when_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("LEDE_DATA", str(tmp_path / "d"))
    assert data_dir() == (tmp_path / "d").resolve()
