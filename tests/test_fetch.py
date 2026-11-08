"""Fetch verification without the network: sizes, MD5, the first-recorded SHA-256, the random
log's separate directory, unsafe archives, and the token kept on huggingface.co."""

from __future__ import annotations

import email.message
import hashlib
import io
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import pytest

from lede.data.fetch import (
    SOURCES,
    FetchRefused,
    Record,
    Source,
    _DropAuthOffHost,
    extract,
    load_manifest,
    save_manifest,
    verify,
)
from lede.data.random import RANDOM_LOG

BODY = b"lede fixture bytes\n"


def _src(md5: str | None = None) -> Source:
    return Source("glove-100", "http://example.invalid/x.hdf5", len(BODY), md5=md5)


def _file(tmp_path: Path) -> Path:
    p = tmp_path / "x.hdf5"
    p.write_bytes(BODY)
    return p


def test_the_first_fetch_records_a_sha256(tmp_path: Path) -> None:
    r = verify(_src(), _file(tmp_path), None)
    assert r.sha256 == hashlib.sha256(BODY).hexdigest()


def test_a_wrong_size_is_refused(tmp_path: Path) -> None:
    src = Source("glove-100", "http://example.invalid/x.hdf5", len(BODY) + 1)
    with pytest.raises(FetchRefused, match="bytes"):
        verify(src, _file(tmp_path), None)


def test_a_wrong_md5_is_refused(tmp_path: Path) -> None:
    with pytest.raises(FetchRefused, match="MD5"):
        verify(_src(md5="0" * 32), _file(tmp_path), None)


def test_a_file_that_changed_since_it_was_recorded_is_refused(tmp_path: Path) -> None:
    old = Record(url="u", bytes=len(BODY), sha256="0" * 64, first_fetched="2026-11-08")
    with pytest.raises(FetchRefused, match="changed upstream"):
        verify(_src(), _file(tmp_path), old)


def test_the_manifest_round_trips(tmp_path: Path) -> None:
    rec = verify(_src(), _file(tmp_path), None)
    path = tmp_path / "manifests" / "checksums.json"
    save_manifest(path, {"glove-100": rec})
    assert load_manifest(path) == {"glove-100": rec}


def _kuairand_tar(path: Path, extra: str | None = None) -> None:
    with tarfile.open(path, "w:gz") as t:
        for name in [
            f"KuaiRand-Pure/data/{RANDOM_LOG}",
            "KuaiRand-Pure/data/log_standard_4_08_to_4_21_pure.csv",
            *([extra] if extra else []),
        ]:
            info = tarfile.TarInfo(name)
            info.size = 3
            t.addfile(info, io.BytesIO(b"a,b"))


def test_the_random_log_is_extracted_apart_from_the_ordinary_logs(tmp_path: Path) -> None:
    archive = tmp_path / "k.tar.gz"
    _kuairand_tar(archive)
    out = extract(SOURCES["kuairand-pure"], archive, tmp_path / "data")
    assert (out / "random" / RANDOM_LOG).is_file()
    assert (out / "pure" / "log_standard_4_08_to_4_21_pure.csv").is_file()
    assert not (out / "pure" / RANDOM_LOG).exists()


def test_a_zip_reaching_outside_its_directory_is_refused(tmp_path: Path) -> None:
    archive = tmp_path / "m.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("../escape.tsv", "x")
    with pytest.raises(FetchRefused, match="outside"):
        extract(SOURCES["mind-small-dev"], archive, tmp_path / "data")
    assert not (tmp_path / "escape.tsv").exists()


@pytest.mark.parametrize(
    ("target", "kept"),
    [
        ("https://huggingface.co/datasets/x/resolve/main/b.zip", True),
        ("https://cas-bridge.xethub.hf.co/blob?sig=1", False),
    ],
)
def test_the_token_stays_on_huggingface(target: str, kept: bool) -> None:
    req = urllib.request.Request("https://huggingface.co/datasets/x/resolve/main/a.zip")
    req.add_header("Authorization", "Bearer secret")
    new = _DropAuthOffHost().redirect_request(
        req, io.BytesIO(), 302, "Found", email.message.Message(), target
    )
    assert new is not None
    assert new.has_header("Authorization") is kept


def test_mind_needs_the_token_and_the_others_do_not() -> None:
    assert {n for n, s in SOURCES.items() if s.needs_hf_token} == {
        n for n in SOURCES if n.startswith("mind-")
    }


def test_mind_files_land_flat_whatever_folder_the_archive_wraps_them_in(tmp_path: Path) -> None:
    """The Hugging Face archives hold MINDlarge_dev/behaviors.tsv; the loaders read
    mind/large-dev/behaviors.tsv."""
    archive = tmp_path / "m.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("MINDsmall_dev/", "")
        z.writestr("MINDsmall_dev/behaviors.tsv", "b")
        z.writestr("MINDsmall_dev/news.tsv", "n")
    out = extract(SOURCES["mind-small-dev"], archive, tmp_path / "data")
    assert (out / "behaviors.tsv").read_text() == "b"
    assert (out / "news.tsv").read_text() == "n"
    assert not (out / "MINDsmall_dev").exists()
