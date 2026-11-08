#!/usr/bin/env bash
# On the pod, after pod-setup.sh: a smoke run on MIND-small (one epoch cut at 500 steps, the
# whole path from utilities to the evaluator), then the reference run on MIND-large. Each line
# of outcome starts "ok" or "FAIL"; the results go to /root/results.tar for pod-run.sh to fetch.
set -euo pipefail
cd "$(dirname "$0")/../.."
export LEDE_DATA=/root/lede-data PYTHONUNBUFFERED=1
D=$LEDE_DATA
nrms() {  # size, out, extra args
  /root/nrms-env/bin/python nrms/run_nrms.py --train "$D/mind/$1-train" --dev "$D/mind/$1-dev" \
    --glove "$D/glove/glove.6B.300d.txt" --out "$2" "${@:3}"
}
nrms small /root/nrms-smoke --epochs 1 --step-limit 500
.venv/bin/lede rank external --name nrms-smoke --size small --n-boot 50 \
  --scores /root/nrms-smoke/scores.parquet
echo "ok smoke"
nrms large /root/nrms-out
.venv/bin/lede rank external --name nrms --size large \
  --scores /root/nrms-out/scores.parquet --run-record /root/nrms-out/nrms-run.json
tar -cf /root/results.tar manifests/results/nrms-mind-large.json manifests/checksums.json \
  -C /root nrms-out/scores.parquet nrms-out/nrms-run.json
echo "ok nrms"
