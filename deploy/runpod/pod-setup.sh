#!/usr/bin/env bash
# On a rented pod, from the unpacked repository, with /root/lede/.env (RUNPOD_API_KEY,
# RUNPOD_POD_ID) and /root/.lede.env (HF_TOKEN) beside it. Order matters (17's, kept):
#   1. the watchdog, before anything else, with the image's own Python (it needs only the
#      standard library), so a pod whose setup hangs or fails still deletes itself; its cap is
#      11 hours because NRMS on MIND-large takes about 8 (docs/models.md);
#   2. the card: the driver, then TensorFlow seeing the GPU and running a matrix multiply, which
#      a bad host fails (06 rented two such hosts);
#   3. the environments (ENVS=nrms: this project's and NRMS's own; ENVS=week2: TensorFlow with
#      the index tools, and PyTorch in /root/text-env) and the data, each file checked against
#      manifests/checksums.json.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/bin:$PATH" UV_LINK_MODE=copy PYTHONUNBUFFERED=1 LEDE_DATA=/root/lede-data
set -a; . ./.env; . /root/.lede.env; set +a

nohup python3 -c "
import os, time
from lede.ops import idle, watchdog as wd
# Idle is under half of one core, not under 10 percent of the machine: on 2026-12-25 a step with one
# core busy on a many-core host read as idle and the pod was deleted before its last two steps.
cores = int(os.environ.get('RUNPOD_CPU_COUNT') or os.cpu_count() or 1)
wd.watch(wd.RunPod(wd.key_from_env()), wd.Policy(idle_minutes=30, max_hours=${MAX_HOURS:-11}, cpu_idle_pct=idle.half_a_core_pct(cores)),
         self_id=os.environ['RUNPOD_POD_ID'], clock=time.time)
" > /root/watchdog.log 2>&1 &
echo "watchdog pid $!"

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
case "${ENVS:-nrms}" in
  nrms)  # this project's base environment, and NRMS's own (docs/models.md)
    uv sync --frozen
    uv venv /root/nrms-env --python 3.11 -q
    uv pip install -q --python /root/nrms-env/bin/python -r nrms/requirements.txt
    uv pip install -q --python /root/nrms-env/bin/python --no-deps recommenders==1.2.1
    TF_PY=/root/nrms-env/bin/python
    ;;
  week2)  # TensorFlow with the index tools, and PyTorch apart (their CUDA wheels conflict)
    uv sync --frozen --extra tf --extra index
    UV_PROJECT_ENVIRONMENT=/root/text-env uv sync --frozen --extra text
    TF_PY=.venv/bin/python
    /root/text-env/bin/python -c "
import torch
assert torch.cuda.is_available(), 'PyTorch sees no GPU'
a = torch.randn(4096, 4096, device='cuda')
print(torch.__version__, torch.cuda.get_device_name(0), float((a @ a).sum()))
"
    ;;
  *) echo "unknown ENVS ${ENVS}"; exit 1 ;;
esac
"$TF_PY" -c "
import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
assert gpus, 'TensorFlow sees no GPU'
a = tf.random.normal([4096, 4096])
print(tf.__version__, gpus, float(tf.reduce_sum(a @ a)))
"
.venv/bin/lede data fetch ${DATASETS:-mind-small-train mind-small-dev mind-large-train mind-large-dev glove-6b}
echo SETUPDONE
