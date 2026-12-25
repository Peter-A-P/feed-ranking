# The index benchmark

`lede index bench <kind>` runs one index on GloVe-100-angular (1,183,514 vectors of 100
dimensions, 10,000 queries, exact neighbours supplied by ann-benchmarks) and writes
`manifests/results/index-glove-<kind>.json`. The README shows each index at the narrowest search
that reaches 0.9 recall; the files hold the whole curve.

## How it is run

- **One index a process, one process at a time**, with nothing else on the machine, so memory and
  time are the index's own. The machine, its CPU and the library versions are in each file.
- **Queries go one at a time on one thread**, after 100 to warm the caches. Exact search answers
  500 queries rather than 10,000, because each takes about 36 ms.
- **Both HNSWs use M 16 and a construction width of 100**, chosen before the runs. The from-scratch
  build is single-threaded, so FAISS's is built once on one thread for a like comparison and once on
  all sixteen, which is what a user would do.
- **IVF-PQ** uses 4 times the square root of n lists and 25 one-byte codes a vector, and scores its
  best 100 again on the full vectors, which it therefore keeps. Its size counts them.
- **Recall@10** is the share of the ten true nearest that were found, averaged over queries, with a
  normal 95 percent interval over queries.

## The from-scratch HNSW

`lede/index/hnsw.py`: the paper's insert, layer search and link-choosing algorithms in NumPy, with
the inner loops compiled by Numba. The tests check it against exact neighbours at a wide search,
check the link limits on every vector at every level, check by hand that links are spread across
directions, and hold its recall within three points of FAISS's at the same settings.

## What happened on GloVe-100

Run 2026-12-25 on one m6i.4xlarge (Intel Xeon Platinum 8375C, 16 vCPUs), FAISS 1.15.1, Numba
0.68.1, NumPy 2.5.4. Both HNSWs on one thread:

| Search width | Recall@10, from scratch | Recall@10, FAISS | p50, from scratch | p50, FAISS |
|---|---|---|---|---|
| 10 | 0.451 [0.444, 0.458] | 0.453 [0.446, 0.460] | 0.05 ms | 0.04 ms |
| 40 | 0.685 [0.678, 0.691] | 0.679 [0.673, 0.686] | 0.11 ms | 0.11 ms |
| 160 | 0.834 [0.829, 0.839] | 0.828 [0.823, 0.833] | 0.35 ms | 0.36 ms |
| 640 | 0.922 [0.920, 0.925] | 0.916 [0.913, 0.919] | 1.15 ms | 1.32 ms |

- **The plan expected recall within a point and a build several times slower. The first held and the
  second did not.** The from-scratch build took 246 s and FAISS's 266 s, one run each, so read it as
  about the same and not as faster. FAISS on all sixteen threads took 29 s, and the from-scratch
  build has no such mode.
- **HNSW at these settings needs a wide search here.** Neither reaches nine in ten below a width of
  640. A larger M would raise recall for more memory; it was not tried.
- **IVF-PQ is the smallest approximate index** (491 MB against 614) and reaches 0.936 in 1.3 ms. Most
  of its size is the full vectors kept for rescoring.
- **Exact search takes 36 ms**, about thirty times the from-scratch index's 1.15 ms at 0.92 recall.

## On MIND's stories

`--dataset mind`, same machine and day: the two-tower's 128-number vectors for the 104,151 stories in
the two labelled files, and 10,000 validation-day readers drawn at random as queries, so the search is
the one a feed would make. The queries come from seed 0's saved weights, and the run refuses if
those weights do not give back the saved story vectors.

- **The from-scratch HNSW is within a point of FAISS here too**: 0.942 against 0.944 at a width of 160,
  0.992 against 0.990 at 640. It built in 9.9 s against 11.2 on one thread.
- **Both do far better than on GloVe**, 0.94 against 0.83 at a width of 160, with a tenth as many
  vectors.
- **Exact search takes 2.8 ms**, so at this size an index saves about 2.6 ms a query. Its recall reads
  0.9992 and not 1 because of ties: 3,260 stories share a vector exactly with another, and for 1.2
  percent of readers the tenth and eleventh places score the same, so either is right.

## A fault the first run showed

The first from-scratch run on 2026-12-25 built in 3,202 s, and no query took less than 2.9 ms at any
width. A time that does not fall with the width is not spent searching. Finding a layer's links added
that layer's shift to the whole array of offsets, one entry a vector, so every search and every insert
made copies as long as the collection. At 50,000 vectors it cost too little to notice (15.9 s against
FAISS's 13.7). Adding the shift one row at a time took the build to 246 s and the narrowest search to
0.05 ms. Recall at every width is the same to four decimals, a test holds that no search touches the
whole array, and the table above is the second run.
