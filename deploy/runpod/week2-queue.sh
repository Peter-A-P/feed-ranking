#!/usr/bin/env bash
# On the pod, after pod-setup.sh with ENVS=week2: week 2's rankers and tables (PLAN.md section 6).
#   1. the test suite in both environments (the Keras loss against its NumPy reference, FAISS
#      against exact neighbours, and everything the laptop runs);
#   2. a smoke pass on MIND-small through every step, the re-ranker on 20,000 clicks;
#   3. MIND-large: sentence vectors, the two-tower's tuning, its three seeds and the retrieval
#      table, the re-ranker, the variety sweep, the ranking table with the gate's side files.
# Each line of outcome starts "ok" or "FAIL". The results go to /root/results.tar: manifests/
# for the repository, data/ for the laptop's data directory.
set -euo pipefail
cd "$(dirname "$0")/../.."
export LEDE_DATA=/root/lede-data PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=1
L=.venv/bin/lede
T=/root/text-env/bin/lede

.venv/bin/python -m pytest -q
/root/text-env/bin/python -m pytest -q
echo "ok tests"

# SMOKE=0 skips the small pass once it has gone through on the same code (2026-11-10: every step
# passed on MIND-small except the table, which was then offered MIND-large's NRMS scores and
# refused them, as line_up should).
if [ "${SMOKE:-1}" = 1 ]; then
  $T text embed --size small
  $L train twotower --size small --stage tune
  $L train twotower --size small --stage final
  $T train crossenc --size small --train-groups 20000
  $L rerank sweep --size small --n-boot 50
  $L rank table --size small --n-boot 50
  echo "ok smoke"
fi

$T text embed --size large
echo "ok text vectors"
$L train twotower --size large --stage tune
echo "ok two-tower tuning"
$L train twotower --size large --stage final
echo "ok two-tower"
$T train crossenc --size large
echo "ok re-ranker"
$L rerank sweep --size large
echo "ok variety"

# The results so far are packed before the table, which re-scores the baselines and needs the
# most memory: if it fails, everything else is still fetched and the table runs elsewhere.
pack() {
  local W=work/mind-large
  rm -rf /root/pack && mkdir -p /root/pack/data
  ln -s /root/lede/manifests /root/pack/manifests
  ln -s "$LEDE_DATA/work" /root/pack/data/work
  [ -d "$LEDE_DATA/gate" ] && ln -s "$LEDE_DATA/gate" /root/pack/data/gate
  tar -chf /root/results.tmp -C /root/pack manifests/results manifests/checksums.json \
    data/$W/text_vectors.npy data/$W/text_vectors_ids.parquet \
    data/$W/twotower data/$W/crossenc $( [ -d "$LEDE_DATA/gate" ] && echo data/gate )
  mv /root/results.tmp /root/results.tar
}
pack
echo "ok packed"
$L rank table --size large
pack
echo "ok table"
