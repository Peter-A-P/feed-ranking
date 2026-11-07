"""The seal: off-policy estimates are hashed and the hash committed before the randomly exposed
logs may be read.

The order (PLAN.md section 2.3):

1. `lede ope estimate` writes `sealed/estimates.json` (not committed yet).
2. `lede ope seal` writes `sealed/SEALED` holding the file's SHA-256; that file alone is
   committed. Its commit time is the public timestamp.
3. `lede data random` reads the randomly exposed logs only after `check_sealed` passes.
4. At the reveal the estimates file itself is committed, and anyone can hash it against the
   value committed earlier.

`check_sealed` refuses unless all of these hold:

- `sealed/SEALED` is in the committed history, touched by exactly one commit (a second commit
  would be a re-seal, which could follow a look at the truth);
- the working copy of `sealed/SEALED` is the committed one;
- the estimates file hashes to the committed value;
- if the estimates file is already committed, that committed version hashes to it too.

The check cannot stop a person from opening the file by hand. The commit order is the evidence,
and the README says so.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

SEALED_DIR = "sealed"
SEALED_FILE = f"{SEALED_DIR}/SEALED"
ESTIMATES_FILE = f"{SEALED_DIR}/estimates.json"


class SealBroken(RuntimeError):
    """The seal is missing, changed, or does not match the estimates."""


@dataclass(frozen=True)
class Seal:
    sha256: str
    estimates: str  # repository-relative path of the sealed file
    commit: str
    committed_at: str  # ISO 8601, the committer date


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise SealBroken(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout


def _blob(repo: Path, path: str) -> bytes:
    """The committed bytes at HEAD. `.gitattributes` marks sealed/ as binary, so these are the
    bytes that were hashed, with no line-ending conversion on any platform."""
    r = subprocess.run(
        ["git", "-C", str(repo), "show", f"HEAD:{path}"], capture_output=True, check=False
    )
    if r.returncode != 0:
        raise SealBroken(f"{path} is not readable at HEAD: {r.stderr.decode().strip()}")
    return r.stdout


def seal_text(sha256: str, estimates: str = ESTIMATES_FILE) -> str:
    return json.dumps({"sha256": sha256, "estimates": estimates}, indent=2) + "\n"


def write_seal(repo: Path, estimates: str = ESTIMATES_FILE) -> Path:
    """Write `sealed/SEALED` for the estimates file. Refuses to overwrite an existing seal."""
    target = repo / SEALED_FILE
    if target.exists():
        raise SealBroken(f"{SEALED_FILE} exists; a seal is written once")
    source = repo / estimates
    if not source.is_file():
        raise SealBroken(f"{estimates} does not exist; run the estimates first")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(seal_text(sha256_of(source), estimates), encoding="utf-8", newline="\n")
    return target


def check_sealed(repo: Path) -> Seal:
    commits = _git(repo, "log", "--format=%H %cI", "--", SEALED_FILE).split()
    if not commits:
        raise SealBroken(f"{SEALED_FILE} is not in the committed history; seal first")
    if len(commits) != 2:
        raise SealBroken(
            f"{SEALED_FILE} was changed by {len(commits) // 2} commits; a seal is committed once"
        )
    commit, committed_at = commits
    committed = _blob(repo, SEALED_FILE)
    working = repo / SEALED_FILE
    if not working.is_file() or working.read_bytes() != committed:
        raise SealBroken(f"the working copy of {SEALED_FILE} differs from the committed one")
    try:
        record = json.loads(committed)
        sha, estimates = str(record["sha256"]), str(record["estimates"])
    except (ValueError, KeyError, TypeError) as e:
        raise SealBroken(f"{SEALED_FILE} is not a seal record: {e}") from e
    source = repo / estimates
    if not source.is_file():
        raise SealBroken(f"{estimates}, named by the seal, does not exist")
    if sha256_of(source) != sha:
        raise SealBroken(f"{estimates} does not hash to the sealed value")
    committed_estimates = _git(repo, "ls-tree", "HEAD", "--", estimates).strip()
    if committed_estimates and hashlib.sha256(_blob(repo, estimates)).hexdigest() != sha:
        raise SealBroken(f"the committed {estimates} does not hash to the sealed value")
    return Seal(sha, estimates, commit, committed_at)
