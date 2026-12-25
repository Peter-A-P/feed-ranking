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
