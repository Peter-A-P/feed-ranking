"""Builds the static site from `site/` into `site/out/` (`lede site build`).

A page asks for a number with a {{token}}; the build refuses a token nothing supplies and a value
no page uses, so no measured number is typed into HTML. The architecture page is rendered from
docs/architecture.md: one section per diagram, the diagram first.
"""

from __future__ import annotations

import html
import json
import re
import shutil
from collections.abc import Mapping
from pathlib import Path

from lede.site.data import data, values

TOKEN = re.compile(r"\{\{(\w+)\}\}")


class SiteError(RuntimeError):
    pass


def fill(text: str, supplied: Mapping[str, str], name: str) -> tuple[str, set[str]]:
    used = set(TOKEN.findall(text))
    if missing := used - set(supplied):
        raise SiteError(f"{name} asks for {sorted(missing)}, which nothing supplies")
    return TOKEN.sub(lambda m: supplied[m.group(1)], text), used


def _inline(text: str) -> str:
    text = html.escape(text, quote=False)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", text)


def architecture(docs: Path) -> str:
    out = []
    document = (docs / "architecture.md").read_text(encoding="utf-8")
    for section in re.split(r"^## ", document, flags=re.M)[1:]:
        title, _, body = section.partition("\n")
        blocks = [b.strip() for b in body.strip().split("\n\n") if b.strip()]
        image = re.fullmatch(r"!\[(.*)\]\(architecture/([^)]+\.svg)\)", blocks[0], re.S)
        if image is None:
            raise SiteError(f"docs/architecture.md: {title!r} does not open with a diagram")
        alt, name = " ".join(image[1].split()), image[2]
        svg = (docs / "architecture" / name).read_text(encoding="utf-8")
        size = re.search(r'width="([\d.]+)" height="([\d.]+)"', svg)
        dims = f' width="{size[1]}" height="{size[2]}"' if size else ""
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
        prose = "\n".join(f"      <p>{_inline(' '.join(b.split()))}</p>" for b in blocks[1:])
        out.append(
            f'  <section class="section" id="{slug}">\n    <h2>{_inline(title.strip())}</h2>\n'
            f'    <figure class="arch-figure"><a href="architecture/{name}">'
            f'<img src="architecture/{name}"{dims} alt="{html.escape(alt)}"></a></figure>\n'
            f'    <div class="prose">\n{prose}\n    </div>\n  </section>\n'
        )
    return "\n".join(out)


def build(repo: Path, version: str, built: str) -> Path:
    source, out = repo / "site", repo / "site" / "out"
    supplied = values(repo) | {
        "version": version,
        "built": built,
        "architecture_sections": architecture(repo / "docs"),
    }
    pages, used = {}, set()
    for page in sorted(source.glob("*.html")):
        pages[page.name], asked = fill(page.read_text(encoding="utf-8"), supplied, page.name)
        used |= asked
    if unused := set(supplied) - used:
        raise SiteError(f"{sorted(unused)} are supplied and no page uses them")
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(source, out, ignore=shutil.ignore_patterns("*.html", "out"))
    (out / "architecture").mkdir()
    for svg in (repo / "docs" / "architecture").glob("*.svg"):
        shutil.copy2(svg, out / "architecture" / svg.name)
    for name, text in pages.items():
        (out / name).write_text(text, encoding="utf-8", newline="\n")
    series = json.dumps(data(repo / "manifests" / "results"), separators=(",", ":"))
    (out / "data.json").write_text(series, encoding="utf-8", newline="\n")
    return out
