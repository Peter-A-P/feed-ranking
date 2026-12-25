"""The from-scratch HNSW against exact neighbours, its graph's rules checked by hand, and FAISS's
HNSW beside it where installed. Uncompiled on the laptop, so the sets are small there."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lede.index import bench, hnsw

N = 2000 if hnsw.COMPILED else 400


@pytest.fixture(scope="module")
def data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(12, 16))
    x = centres[rng.integers(0, 12, N + 50)] + 0.6 * rng.normal(size=(N + 50, 16))
    return x[:N], x[N:]


@pytest.fixture(scope="module")
def index(data: tuple[np.ndarray, np.ndarray]) -> hnsw.HNSW:
    return hnsw.HNSW(m=8, ef_construction=64).build(data[0])


def test_a_wide_search_finds_the_exact_neighbours(
    index: hnsw.HNSW, data: tuple[np.ndarray, np.ndarray]
) -> None:
    truth = hnsw.exact(data[0], data[1], 10)
    assert np.array_equal(index.search(data[1], 10, ef=N), truth)


def test_recall_rises_with_the_search_width(
    index: hnsw.HNSW, data: tuple[np.ndarray, np.ndarray]
) -> None:
    truth = hnsw.exact(data[0], data[1], 10)
    r = [float(hnsw.recall(index.search(data[1], 10, ef), truth).mean()) for ef in (10, 30, 150)]
    assert r[0] <= r[1] <= r[2]
    assert r[2] > 0.98


def test_the_graph_keeps_the_rules(index: hnsw.HNSW) -> None:
    for v in range(N):
        for level in range(int(index.level[v]) + 1):
            nb = index.neighbours(v, level)
            assert len(nb) <= (2 * index.m if level == 0 else index.m)
            assert v not in nb
            assert len(set(nb.tolist())) == len(nb)
            assert np.all(index.level[nb] >= level)
    assert index.level[index.entry] == index.level.max()


def test_links_are_spread_not_clustered() -> None:
    # Candidates b and c sit together; d is in another direction and further from the query a.
    x = hnsw.unit(np.array([[1.0, 0.0], [0.95, 0.30], [0.94, 0.33], [0.90, -0.43]]))
    ids = np.array([1, 2, 3], dtype=np.int32)
    s = (x[ids] @ x[0]).astype(np.float32)
    keep = np.empty(2, dtype=np.int32)
    assert hnsw._choose(x, s, ids, 3, 2, keep) == 2
    assert keep.tolist() == [1, 3]


def test_the_same_seed_builds_the_same_graph(data: tuple[np.ndarray, np.ndarray]) -> None:
    a = hnsw.HNSW(m=6, ef_construction=30, seed=4).build(data[0][:200])
    b = hnsw.HNSW(m=6, ef_construction=30, seed=4).build(data[0][:200])
    assert np.array_equal(a.links0, b.links0)


def test_recall_near_faiss_at_the_same_settings(data: tuple[np.ndarray, np.ndarray]) -> None:
    faiss = pytest.importorskip("faiss")
    x, q = hnsw.unit(data[0]), hnsw.unit(data[1])
    truth = hnsw.exact(x, q, 10)
    ref = faiss.IndexHNSWFlat(x.shape[1], 8, faiss.METRIC_INNER_PRODUCT)
    ref.hnsw.efConstruction = 64
    ref.add(x)
    ref.hnsw.efSearch = 40
    mine = hnsw.HNSW(m=8, ef_construction=64).build(x).search(q, 10, ef=40)
    theirs = ref.search(q, 10)[1]
    assert abs(hnsw.recall(mine, truth).mean() - hnsw.recall(theirs, truth).mean()) < 0.03


@pytest.mark.skipif(hnsw.COMPILED, reason="compiled code takes plain arrays only")
def test_a_search_never_copies_an_array_as_long_as_the_collection() -> None:
    """The fault of 2026-12-25: the layer's shift was added to every vector's offset on each
    search, so at 1.18 million vectors no query took under 2.9 ms and the build took 53 minutes."""

    class NoCopy(np.ndarray):
        def __add__(self, other: object) -> np.ndarray:
            raise AssertionError("the whole offset array was copied")

    x = np.random.default_rng(1).normal(size=(300, 8))
    index = hnsw.HNSW(m=4, ef_construction=20).build(x)
    assert index.level.max() >= 2
    index.off_up = index.off_up.view(NoCopy)
    index.search(x[:3], 5, ef=20)


def test_the_story_index_leaves_out_the_padding_row(tmp_path: Path) -> None:
    v = hnsw.unit(np.random.default_rng(3).normal(size=(41, 8)))
    np.save(tmp_path / "story_vectors.npy", v)
    np.save(tmp_path / "reader_vectors.npy", v[[0, 7]])
    x, q, truth = bench.load_mind_stories(tmp_path)
    assert len(x) == 40
    assert np.array_equal(x[truth[1, 0]], v[7])  # a story's own vector is its nearest
    assert q.shape == (2, 8)
