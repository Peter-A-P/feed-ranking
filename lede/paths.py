"""Where data lives. Never inside the repository and never under OneDrive.

The repository sits under OneDrive on the build laptop, and OneDrive syncing gigabytes of MIND
(which may not be redistributed) or holding a file open while DuckDB writes it is a failure
nobody wants to debug. So the data directory is `LEDE_DATA` when set, otherwise `C:/data/lede`
on Windows and `~/lede-data` elsewhere, and any path with a OneDrive folder in it is refused.
"""

from __future__ import annotations

import os
from pathlib import Path


class DataDirRefused(RuntimeError):
    pass


def default_data_dir() -> Path:
    if os.name == "nt":
        return Path("C:/data/lede")
    return Path.home() / "lede-data"


def check_data_dir(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    onedrive_roots = [
        Path(v).resolve()
        for k in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial")
        if (v := os.environ.get(k))
    ]
    under_root = any(resolved.is_relative_to(r) for r in onedrive_roots)
    if under_root or any(part.lower().startswith("onedrive") for part in resolved.parts):
        raise DataDirRefused(
            f"{resolved} is under OneDrive; set LEDE_DATA to a directory outside it"
        )
    return resolved


def data_dir() -> Path:
    env = os.environ.get("LEDE_DATA")
    return check_data_dir(Path(env) if env else default_data_dir())


def repo_root() -> Path:
    """The repository this package was imported from (the seal check reads its history)."""
    return Path(__file__).resolve().parent.parent
