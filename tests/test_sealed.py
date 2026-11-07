"""The sealed loader refuses without a committed seal, and refuses when anything the seal covers
has moved; it opens the random-exposure log only when the seal holds."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from lede.data.random import load_random_exposure, random_log_path
from lede.eval.sealed import ESTIMATES_FILE, SEALED_FILE, SealBroken, check_sealed, write_seal


def git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), "-c", "core.hooksPath=/dev/null", *args],
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q", "-b", "main")
    git(r, "config", "user.name", "Test")
    git(r, "config", "user.email", "test@example.invalid")
    git(r, "config", "core.autocrlf", "true")  # the Windows default; the seal must survive it
    (r / ".gitattributes").write_text("sealed/** -text\n")
    git(r, "add", ".gitattributes")
    git(r, "commit", "-q", "-m", "init")
    (r / "sealed").mkdir()
    (r / ESTIMATES_FILE).write_bytes(json.dumps({"ips": {"pop": 0.31}}).encode() + b"\r\n")
    return r


@pytest.fixture
def data(tmp_path: Path) -> Path:
    d = tmp_path / "data"
    p = random_log_path(d)
    p.parent.mkdir(parents=True)
    p.write_text("user_id,video_id,is_click\n1,2,0\n")
    return d


def seal_and_commit(repo: Path) -> None:
    write_seal(repo)
    git(repo, "add", SEALED_FILE)
    git(repo, "commit", "-q", "-m", "seal")


def test_without_a_seal_the_random_log_is_not_opened(repo: Path, data: Path) -> None:
    with pytest.raises(SealBroken, match="not in the committed history"):
        load_random_exposure(data, repo)


def test_a_seal_written_but_not_committed_is_refused(repo: Path, data: Path) -> None:
    write_seal(repo)
    with pytest.raises(SealBroken, match="not in the committed history"):
        load_random_exposure(data, repo)


def test_a_committed_seal_that_matches_opens_the_log(repo: Path, data: Path) -> None:
    seal_and_commit(repo)
    frame, seal = load_random_exposure(data, repo)
    assert list(frame.columns) == ["user_id", "video_id", "is_click"]
    assert seal.estimates == ESTIMATES_FILE
    assert len(seal.commit) == 40


def test_estimates_edited_after_the_seal_are_refused(repo: Path, data: Path) -> None:
    seal_and_commit(repo)
    (repo / ESTIMATES_FILE).write_text('{"ips": {"pop": 0.29}}')
    with pytest.raises(SealBroken, match="does not hash"):
        load_random_exposure(data, repo)


def test_an_uncommitted_edit_to_the_seal_is_refused(repo: Path) -> None:
    seal_and_commit(repo)
    (repo / SEALED_FILE).write_text('{"sha256": "0", "estimates": "sealed/estimates.json"}\n')
    with pytest.raises(SealBroken, match="differs from the committed"):
        check_sealed(repo)


def test_a_second_seal_commit_is_refused(repo: Path) -> None:
    seal_and_commit(repo)
    (repo / ESTIMATES_FILE).write_text('{"ips": {"pop": 0.29}}')
    (repo / SEALED_FILE).unlink()
    seal_and_commit(repo)
    with pytest.raises(SealBroken, match="changed by 2 commits"):
        check_sealed(repo)


def test_a_seal_is_never_overwritten(repo: Path) -> None:
    write_seal(repo)
    with pytest.raises(SealBroken, match="written once"):
        write_seal(repo)


def test_the_revealed_file_must_be_the_sealed_one(repo: Path) -> None:
    seal_and_commit(repo)
    original = (repo / ESTIMATES_FILE).read_bytes()
    (repo / ESTIMATES_FILE).write_text('{"ips": {"pop": 0.29}}')
    git(repo, "add", ESTIMATES_FILE)
    git(repo, "commit", "-q", "-m", "reveal, but not what was sealed")
    (repo / ESTIMATES_FILE).write_bytes(original)
    with pytest.raises(SealBroken, match=r"committed sealed/estimates\.json does not hash"):
        check_sealed(repo)


def test_an_honest_reveal_still_passes(repo: Path) -> None:
    seal_and_commit(repo)
    git(repo, "add", ESTIMATES_FILE)
    git(repo, "commit", "-q", "-m", "reveal")
    assert check_sealed(repo).sha256
