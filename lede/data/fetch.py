"""Fetch and verify every dataset. Run on the rented machine, never through the laptop's network
(it inspects TLS). Nothing fetched is committed; `manifests/checksums.json` is.

Verification, per file: the byte count the source publishes, the MD5 where the source publishes
one (KuaiRand), and a SHA-256 recorded the first time the file is fetched and committed, so every
later fetch, by anyone, is checked against it. No source here publishes a SHA-256 itself
(checked 2026-11-07); the first fetch's value is what a stranger's fetch is compared with.

MIND sits behind a gated Hugging Face repository (msnews.github.io links there since the Azure
blob closed to public access): the reader accepts the Microsoft Research License Terms on the
dataset page and supplies a Hugging Face token in HF_TOKEN. The token is sent only to
huggingface.co and never printed.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import BaseModel

from lede.data.random import RANDOM_LOG

HF = "https://huggingface.co/datasets/yjw1029/MIND/resolve/main"
GLOVE_6B_FILE = "glove.6B.300d.txt"


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    bytes: int
    md5: str | None = None
    needs_hf_token: bool = False

    @property
    def filename(self) -> str:
        return self.url.rsplit("/", 1)[-1]


# Sizes from the sources' own listings, 2026-11-07: Hugging Face's API for MIND, Zenodo for
# KuaiRand (with its MD5), the servers' Content-Length for GloVe-100 and the Open Bandit Dataset;
# GloVe-6B's from Hugging Face's Content-Length, 2026-11-08.
SOURCES: dict[str, Source] = {
    s.name: s
    for s in [
        Source("mind-large-train", f"{HF}/MINDlarge_train.zip", 530_197_363, needs_hf_token=True),
        Source("mind-large-dev", f"{HF}/MINDlarge_dev.zip", 103_456_953, needs_hf_token=True),
        Source("mind-large-test", f"{HF}/MINDlarge_test.zip", 604_624_665, needs_hf_token=True),
        Source("mind-small-train", f"{HF}/MINDsmall_train.zip", 52_953_372, needs_hf_token=True),
        Source("mind-small-dev", f"{HF}/MINDsmall_dev.zip", 30_946_172, needs_hf_token=True),
        Source(
            "kuairand-pure",
            "https://zenodo.org/records/10439422/files/KuaiRand-Pure.tar.gz",
            47_432_272,
            md5="0820331067a3784d9691136f772b35a7",
        ),
        # Served over plain http by ann-benchmarks; the recorded SHA-256 is what makes it safe.
        Source("glove-100", "http://ann-benchmarks.com/glove-100-angular.hdf5", 485_413_888),
        # NRMS's word vectors, as recommenders 1.2.1 builds them (its MIND utilities, which shipped
        # them prebuilt, went with the Azure blob): Stanford's own mirror on Hugging Face, public.
        Source(
            "glove-6b",
            "https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip",
            862_182_753,
        ),
        Source(
            "obd",
            "https://research.zozo.com/data_release/open_bandit_dataset.zip",
            412_931_917,
        ),
    ]
}


class Record(BaseModel):
    url: str
    bytes: int
    sha256: str
    md5: str | None = None
    first_fetched: str


class FetchRefused(RuntimeError):
    pass


def load_manifest(path: Path) -> dict[str, Record]:
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {k: Record.model_validate(v) for k, v in raw.items()}


def save_manifest(path: Path, records: dict[str, Record]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {k: records[k].model_dump(exclude_none=True) for k in sorted(records)}
    path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8", newline="\n")


def hashes(path: Path) -> tuple[str, str]:
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
            md5.update(chunk)
    return sha.hexdigest(), md5.hexdigest()


def verify(source: Source, path: Path, recorded: Record | None) -> Record:
    """Check a downloaded file against everything known about it; return its record."""
    size = path.stat().st_size
    if size != source.bytes:
        raise FetchRefused(f"{source.name}: {size} bytes, the source lists {source.bytes}")
    sha, md5 = hashes(path)
    if source.md5 is not None and md5 != source.md5:
        raise FetchRefused(f"{source.name}: MD5 {md5}, the source lists {source.md5}")
    if recorded is not None:
        if recorded.sha256 != sha:
            raise FetchRefused(
                f"{source.name}: SHA-256 {sha} differs from the one first recorded "
                f"({recorded.sha256}, {recorded.first_fetched}); the file has changed upstream"
            )
        return recorded
    return Record(
        url=source.url,
        bytes=size,
        sha256=sha,
        md5=source.md5,
        first_fetched=datetime.now(UTC).date().isoformat(),
    )


class _DropAuthOffHost(urllib.request.HTTPRedirectHandler):
    """Hugging Face answers a file request with a redirect to its storage host. urllib would
    carry the Authorization header there; this keeps the token on huggingface.co."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).hostname != "huggingface.co":
            new.remove_header("Authorization")
        return new


def download(source: Source, dest: Path) -> Path:
    req = urllib.request.Request(source.url, headers={"User-Agent": "lede-fetch"})
    if source.needs_hf_token:
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise FetchRefused(
                f"{source.name} is gated: accept the Microsoft Research License Terms on "
                "https://huggingface.co/datasets/yjw1029/MIND and set HF_TOKEN"
            )
        req.add_header("Authorization", f"Bearer {token}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    opener = urllib.request.build_opener(_DropAuthOffHost)
    with opener.open(req, timeout=60) as r, part.open("wb") as f:
        for chunk in iter(lambda: r.read(1 << 20), b""):
            f.write(chunk)
    part.replace(dest)
    return dest


def _safe_member(name: str) -> bool:
    p = PurePosixPath(name)
    return not p.is_absolute() and ".." not in p.parts


def extract(source: Source, archive: Path, data: Path) -> Path:
    """Unpack into data/<dataset>/. KuaiRand's random-exposure log goes to its own directory,
    `kuairand/random/`, which only the sealed loader reads."""
    if source.name.startswith("mind-"):
        # The Hugging Face archives wrap their files in one folder (MINDlarge_dev/...); the
        # files are flat, so they land directly in data/mind/<size>-<split>/ (found 2026-11-08).
        out = data / "mind" / source.name.removeprefix("mind-")
        out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            if not all(_safe_member(n) for n in z.namelist()):
                raise FetchRefused(f"{archive} holds a path outside its directory")
            seen: set[str] = set()
            for info in z.infolist():
                base = PurePosixPath(info.filename).name
                if info.is_dir() or base.startswith("."):
                    continue
                if base in seen:
                    raise FetchRefused(f"{archive} holds two files named {base}")
                seen.add(base)
                with z.open(info) as src, (out / base).open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        return out
    if source.name == "kuairand-pure":
        out = data / "kuairand"
        with tarfile.open(archive, "r:gz") as t:
            for m in t.getmembers():
                if not m.isfile():
                    continue
                base = PurePosixPath(m.name).name
                sub = "random" if base == RANDOM_LOG else "pure"
                m.name = f"{sub}/{base}"
                t.extract(m, out, filter="data")
        return out
    if source.name == "obd":
        out = data / "obd"
        with zipfile.ZipFile(archive) as z:
            if not all(_safe_member(n) for n in z.namelist()):
                raise FetchRefused(f"{archive} holds a path outside its directory")
            z.extractall(out)
        return out
    if source.name == "glove-6b":
        # Only the 300-dimensional file, the one NRMS reads (data/glove/glove.6B.300d.txt).
        out = data / "glove"
        out.mkdir(parents=True, exist_ok=True)
        with (
            zipfile.ZipFile(archive) as z,
            z.open(GLOVE_6B_FILE) as src,
            (out / GLOVE_6B_FILE).open("wb") as dst,
        ):
            shutil.copyfileobj(src, dst)
        return out
    return archive  # GloVe-100 is read in place


def fetch(name: str, data: Path, manifest: Path) -> Record:
    source = SOURCES[name]
    records = load_manifest(manifest)
    archive = data / "raw" / source.filename
    if not archive.is_file():
        download(source, archive)
    record = verify(source, archive, records.get(name))
    extract(source, archive, data)
    if name not in records:
        records[name] = record
        save_manifest(manifest, records)
    return record
