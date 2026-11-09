# Data

Every dataset here is fetched by `lede data fetch <name>` on a rented Linux machine and verified
before use. Nothing raw is committed. `manifests/checksums.json` holds each file's SHA-256 from
its first fetch, so any later fetch, by anyone, is checked against it. The licences below were
read and quoted on 2026-11-07, before the first fetch.

| Name | Dataset | Bytes (as listed) | Published checksum | Licence |
|---|---|---:|---|---|
| `mind-large-train`, `mind-large-dev`, `mind-large-test` | MIND-large | 530,197,363 / 103,456,953 / 604,624,665 | none | Microsoft Research License Terms |
| `mind-small-train`, `mind-small-dev` | MIND-small (development only) | 52,953,372 / 30,946,172 | none | Microsoft Research License Terms |
| `kuairand-pure` | KuaiRand-Pure | 47,432,272 | MD5 `0820331067a3784d9691136f772b35a7` | CC BY-SA 4.0 (GitHub) and CC BY 4.0 (Zenodo); the stricter is followed |
| `glove-6b` | GloVe 6B (Wikipedia 2014 and Gigaword 5), for NRMS's word embeddings | 862,182,753 | none | ODC Public Domain Dedication and License 1.0 |
| `glove-100` | GloVe-100-angular from ann-benchmarks | 485,413,888 | none | Vectors: ODC Public Domain Dedication and License 1.0 |
| `obd` | Open Bandit Dataset (fallback only) | 412,931,917 | none | CC BY 4.0 |

## MIND

**Source.** https://msnews.github.io/ links the five archives from a Hugging Face repository,
`https://huggingface.co/datasets/yjw1029/MIND/resolve/main/<file>.zip`. That repository is
gated: a reader logs in to Hugging Face, accepts the terms on the dataset page, and supplies a
token in `HF_TOKEN`. The fetch sends the token to huggingface.co only and drops it on the
redirect to the storage host. **The Azure Open Datasets container `mind201910small`, which the
plan named, answers "409 Public access is not permitted on this storage account" for every file
as of 2026-11-07**, so it is not used.

**Licence.** "MICROSOFT RESEARCH LICENSE TERMS", from
https://github.com/msnews/MIND/blob/master/MSR%20License_Data.pdf:

> "1) USE RIGHTS. Subject to the terms of this agreement, you have the right to use and modify
> the Dataset: a) for non-commercial, non-revenue generating, research purposes. Examples of
> non-commercial uses are teaching, academic research, public demonstrations and personal
> experimentation; b) for analyzing and testing purposes; and c) to publish (or present papers
> or articles) on your results from using such Dataset, provided that no material portion of
> the Dataset is included in any such publication or presentation."

> "2) SCOPE OF LICENSE. The Dataset is licensed, not sold. Microsoft reserves all other rights.
> Unless applicable law gives you more rights despite this limitation, you will not (and have no
> right to): a) distribute the Dataset; b) alter any copyright, trademark or patent notice in
> the Dataset; c) use Microsoft's trademarks in a way that suggests your derivative works or
> modifications come from or are endorsed by Microsoft; or d) include the Dataset in malicious,
> deceptive or unlawful programs."

The format notes (https://github.com/msnews/msnews.github.io/blob/master/assets/doc/introduction.md)
add: "The datasets are intended for non-commercial research purposes only to promote
advancement in the field of artificial intelligence and related areas, and is made available
free of charge without extending any license or other intellectual property rights. ... Upon
violation of any of these terms, your rights to use the dataset will end automatically."

**What this repository does under it.** It is non-commercial research and publishes results,
which 1(a) and 1(c) allow. It distributes nothing from MIND: no file, no title, no abstract, no
per-impression record. The README, the site and `manifests/` carry counts, categories and
metrics only, which is not "a material portion of the Dataset". The licence asks for no
attribution; the site asks for the paper to be cited, and the README cites it: Wu et al., "MIND:
A Large-scale Dataset for News Recommendation", ACL 2020.

**Reader's step.** Accepting the licence is a step each reader takes on the Hugging Face page;
the fetch refuses without a token.

**Format, from the format notes and the paper.** `behaviors.tsv` has five tab-separated columns:
impression id, user id, time ("MM/DD/YYYY HH:MM:SS AM/PM"), history ("The news click history (ID
list of clicked news) of this user before this impression. The clicked news articles are
ordered by time.") and impressions ("The orders of news in a impressions have been shuffled.").
`news.tsv` has eight columns (the notes say seven and list eight): news id, category,
subcategory, title, abstract, URL (expired), title entities, abstract entities. Impression ids
restart at 1 in each file.

**What the history column covers.** The paper: "For samples in training set, we used the click
behaviors in the first four weeks to construct the news click history. For samples in test set,
the time period for news click history extraction is the first five weeks." So a training-week
history holds no clicks from the training week itself. **Checked on the files 2026-11-08** (`lede
data counts`, a binding check): every user has one history across all of their impressions,
0 of 711,222 MIND-large training users have two, and all 216,778 users in both the training and
validation files have the same one in both. A history that never grows cannot hold a click from
the logging window. It also means the validation day's histories do not include the training
week's clicks; a model that wants them builds them from the training impressions, with times. It matters for the leakage test: MIND's own history cannot leak,
and anything this project builds from in-window clicks carries a click time that is checked
against its impression (`lede/data/leakage.py`).

**Splits.** Fit on the training file before its last calendar day; tune on that last day; the
headline on the dev file (the validation day). The test week is unlabelled and unused.

## KuaiRand-Pure

**Source.** https://zenodo.org/records/10439422/files/KuaiRand-Pure.tar.gz, MD5
`0820331067a3784d9691136f772b35a7` (the README and the Zenodo API agree), 47,432,272 bytes.

**Licence, stated two ways.**

- The GitHub repository (https://github.com/chongminggao/KuaiRand): the README's badge reads
  "LICENSE: CC BY-SA 4.0" and links to its `LICENSE` file, whose first line is "Attribution-
  ShareAlike 4.0 International".
- The Zenodo record that serves the file: "Creative Commons Attribution 4.0 International", with
  the note "Creative Commons Attribution license allows re-distribution and re-use of a licensed
  work on the condition that the creator is appropriately credited."

Both allow research use and published results with attribution. The stricter, CC BY-SA 4.0, is
followed. ShareAlike binds redistributed adaptations, and nothing from KuaiRand is
redistributed. Attribution: Gao et al., "KuaiRand: An Unbiased Sequential Recommendation Dataset
with Randomly Exposed Videos", CIKM 2022, doi 10.1145/3511808.3557624.

**Files.** `log_standard_4_08_to_4_21_pure.csv`, `log_standard_4_22_to_5_08_pure.csv`,
`log_random_4_22_to_5_08_pure.csv`, `user_features_pure.csv`, `video_features_basic_pure.csv`,
`video_features_statistic_pure.csv`. The README gives 27,285 users, 7,551 items and 1,436,609
interactions under the fifteen ordinary policies, and 27,285 users, 7,583 items and 1,186,059
interactions under the random policy; week 1 checks those counts on the files and against the
paper.

**The random log is extracted apart.** The fetch writes
`log_random_4_22_to_5_08_pure.csv` to `kuairand/random/` and everything else to
`kuairand/pure/`. Only `lede/data/random.py` names that directory, and it opens the file only
after the seal check passes (PLAN.md section 2.3). The fetch verifies the archive's MD5 and
SHA-256 as bytes; it does not parse the random log.

## GloVe-100-angular

**Source.** http://ann-benchmarks.com/glove-100-angular.hdf5 (plain http, as ann-benchmarks
publishes it; the recorded SHA-256 is what makes a later fetch trustworthy). 485,413,888 bytes by
the server's Content-Length on 2026-11-07 (the ann-benchmarks table says 463 MB). 1,183,514
train vectors of 100 dimensions, 10,000 queries, 100 exact neighbours each, angular distance;
HDF5 keys `train`, `test`, `neighbors`, `distances`.

**Provenance.** ann-benchmarks builds it from the GloVe Twitter vectors
(`glove.twitter.27B.zip`, "Twitter (2B tweets, 27B tokens, 1.2M vocab, uncased, 25d, 50d, 100d,
& 200d vectors, 1.42 GB download)").

**Licence.** The GloVe project page, read from the Wayback Machine's 2025-06-01 copy because
nlp.stanford.edu refused connections on 2026-11-07: "Pre-trained word vectors. This data is made
available under the Public Domain Dedication and License v1.0 whose full text can be found at:
http://www.opendatacommons.org/licenses/pddl/1.0/." The current GloVe repository README
(https://github.com/stanfordnlp/GloVe) agrees: "Pre-trained word vectors are made available
under the Public Domain Dedication and License." The ann-benchmarks code is MIT ("MIT License /
Copyright (c) 2018 Erik Bernhardsson"); none of it is copied here.

## GloVe 6B (NRMS only)

**Source.** https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip, Stanford NLP's
own Hugging Face repository, because nlp.stanford.edu refused connections on 2026-11-08.
862,182,753 bytes; SHA-256 `6471382c...32009c837` (in full in `manifests/checksums.json`),
recorded on first fetch (2026-11-08). Only `glove.6B.300d.txt` is extracted. It is the
embedding recommenders' `mind_utils` notebook builds NRMS's word matrix from: 37,302 of the
41,030 training-title words have a vector.

**Licence.** The same GloVe project statement quoted under GloVe-100 above covers all of its
pre-trained vectors, 6B among them: "This data is made available under the Public Domain
Dedication and License v1.0".

## Open Bandit Dataset (fallback only)

Used only if KuaiRand fails a week 1 check. **Source:**
https://research.zozo.com/data_release/open_bandit_dataset.zip, 412,931,917 bytes (Content-
Length, 2026-11-07). **Licence**, from the paper (https://arxiv.org/abs/2008.07146, v5): "The
dataset is licensed under CC BY 4.0." and, in its appendix D, "Open Bandit Dataset is published
under CC BY 4.0. license, which means everyone can use this dataset for non-commercial research
purposes." The second sentence is narrower than CC BY 4.0 itself, which does not restrict
commercial use; this project is non-commercial either way. The data page asks for the paper to
be cited (Saito et al., 2020). The `zr-obp` code is Apache 2.0 and is not the data's licence.

## Counts as fetched (2026-11-08)

`lede data counts` counts every file and writes `manifests/counts.json`; the SHA-256 of every
archive is in `manifests/checksums.json` from the first fetch. Each archive matched its published
size, and KuaiRand its published MD5.

| File | Impressions | Users | Clicks | News rows | Days |
|---|---:|---:|---:|---:|---|
| MIND-large train | 2,232,748 | 711,222 | 3,383,656 | 101,527 | 2019-11-09 to 11-14 |
| MIND-large dev | 376,471 | 255,990 | 574,845 | 72,023 | 2019-11-15 |
| MIND-large test (unlabelled, counted only) | 2,370,727 | 702,005 | | 120,961 | 2019-11-16 to 11-22 |
| MIND-small train | 156,965 | 50,000 | 236,344 | 51,282 | 2019-11-09 to 11-14 |
| MIND-small dev | 73,152 | 50,000 | 111,383 | 42,416 | 2019-11-15 |

**The MIND paper's totals are not the release's.** Table 1 of the paper gives 1,000,000 users
and 161,013 news. The three released MIND-large files hold 876,956 users and 130,379 news, and
every news id named in any history or impression is listed in a news file, so nothing is
missing from what was downloaded; the paper counts the collection the release was sampled from.
Reported in `counts.json`, not treated as a failed fetch. MIND-small's figure ("randomly
sampling 50,000 users") holds per file: 50,000 in each, 94,057 across the two.

**KuaiRand-Pure, ordinary logs** (the random-exposure log is not opened before the seal):
1,141,112 and 295,497 rows, 1,436,609 in all, as the README gives; 7,551 videos, as given;
27,285 users in the user table, as given, of whom 27,077 appear in the ordinary logs; 660,342
clicks; no row carries `is_rand`.

## Not yet confirmed

- The KuaiRand random-exposure counts (1,186,059 interactions, 7,583 items): read after the
  reveal, by the sealed loader.
- Whether the Open Bandit Dataset archive carries its own licence file.
