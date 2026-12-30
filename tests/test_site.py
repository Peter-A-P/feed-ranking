"""The site is built from the result files: a page cannot hold a number nothing supplies, the page
agrees with the README, and nothing of MIND's text gets out."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from lede.site import build as site
from lede.site.data import data, values

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "manifests" / "results"


def test_a_token_nothing_supplies_is_refused() -> None:
    assert site.fill("{{a}} b", {"a": "1"}, "p") == ("1 b", {"a"})
    with pytest.raises(site.SiteError, match="missing"):
        site.fill("{{missing}}", {"a": "1"}, "p")


def test_every_value_is_used_and_every_token_filled() -> None:
    asked = {
        t for p in (REPO / "site").glob("*.html") for t in site.TOKEN.findall(p.read_text("utf-8"))
    }
    assert asked == set(values(REPO)) | {"version", "built", "architecture_sections"}


def test_the_page_says_what_the_readme_says() -> None:
    v = values(REPO)
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert (v["share_end"], v["unseen"]) == ("14%", "86%")
    assert "14 percent against 99" in readme
    opening = " ".join(readme.split("**See it happen:**")[0].split())
    assert f"got {v['clicks_up']} more" in opening and f"{v['unseen']} of its stories" in opening
    assert f"{v['wrong_cost']} lower on clicks" in opening
    simulator = (REPO / "docs" / "simulator.md").read_text(encoding="utf-8")
    assert v["clicks_up"] == "55%" and "55 percent [42, 67]" in simulator
    assert (v["clicks_up_low"], v["clicks_up_high"]) == ("27", "67%")
    assert "27 to 67 percent" in simulator and v["wrong_cost"] == "23%"
    assert (v["clicks_low"], v["clicks_high"]) == ("34", "47%") and "34 to 47 percent" in readme
    assert v["wrong_estimates"] == "3 of 4"
    assert v["collapsed"] == "one" and v["explore_wider"] == "none" and v["mmr_wider"] == "five"


def test_the_charts_hold_every_feed_and_only_known_labels() -> None:
    d = data(RESULTS)
    feeds = d["simulator"]["feeds"]
    assert len(feeds) == 54
    assert all(len(s["coverage"]) == len(s["entropy"]) == 31 for s in feeds.values())
    truths = [r["truth"]["p"] for r in d["sealed"]["rows"]]
    assert truths == sorted(truths, reverse=True)
    # No story identifiers, titles or readers: every string in the file is one of our own labels.
    assert not re.search(r'"[NU]\d{3,}"', json.dumps(d))


def test_the_architecture_page_shows_every_diagram() -> None:
    page = site.architecture(REPO / "docs")
    for svg in (REPO / "docs" / "architecture").glob("*.svg"):
        assert f'src="architecture/{svg.name}"' in page
