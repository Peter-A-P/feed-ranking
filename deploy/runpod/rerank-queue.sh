#!/usr/bin/env bash
# On the pod, after pod-setup.sh with ENVS=week2: the re-ranker again, scored in full precision
# (docs/models.md, "The re-ranker's scores were rounded"), and what depends on it. The rest of week
# 2 is not rerun: PUSH_DATA brings the two-tower's scores, the sentence vectors and NRMS's scores.
#   QUEUE=deploy/runpod/rerank-queue.sh ENVS=week2 MIN_MEMORY=62 NAME=lede-rerank-1 \
#     PUSH_DATA="runs/nrms-out/scores.parquet work/mind-large/text_vectors.npy ..." \
#     bash deploy/runpod/pod-run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export LEDE_DATA=/root/lede-data PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=1
L=.venv/bin/lede
T=/root/text-env/bin/lede

.venv/bin/python -m pytest -q
/root/text-env/bin/python -m pytest -q
echo "ok tests"
pack() {
  local W=work/mind-large
  rm -rf /root/pack && mkdir -p /root/pack/data
  ln -s /root/lede/manifests /root/pack/manifests
  ln -s "$LEDE_DATA/work" /root/pack/data/work
  [ -d "$LEDE_DATA/gate" ] && ln -s "$LEDE_DATA/gate" /root/pack/data/gate
  tar -chf /root/results.tmp -C /root/pack manifests/results data/$W/crossenc \
    $( [ -d "$LEDE_DATA/gate" ] && echo data/gate )
  mv /root/results.tmp /root/results.tar
}
$T train crossenc --size large
echo "ok re-ranker"
pack
$L rerank sweep --size large
echo "ok variety"
pack
$L rank table --size large
echo "ok table"
pack
$L train twotower --size large --stage recall
pack
echo "ok tuning-day recall"
