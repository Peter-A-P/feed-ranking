"""The frozen sentence vectors for every story, once per dataset size."""

from __future__ import annotations

import time
from typing import Any

from lede.models.prepare import Mind, save_text_vectors
from lede.models.textenc import SENTENCE_MODEL, SENTENCE_REVISION, embed_texts, story_texts


def run(m: Mind) -> dict[str, Any]:
    t0 = time.time()
    v = embed_texts(story_texts(m.stories))
    save_text_vectors(m.size, m.stories, v)
    return {
        "model": SENTENCE_MODEL,
        "revision": SENTENCE_REVISION,
        "stories": len(v) - 1,
        "dim": int(v.shape[1]),
        "seconds": time.time() - t0,
    }
