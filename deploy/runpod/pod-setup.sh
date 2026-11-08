#!/usr/bin/env bash
# On a rented pod, from the unpacked repository, with /root/lede/.env (RUNPOD_API_KEY,
# RUNPOD_POD_ID) and /root/.lede.env (HF_TOKEN) beside it. Order matters (17's, kept):
#   1. the watchdog, before anything else, with the image's own Python (it needs only the
#      standard library), so a pod whose setup hangs or fails still deletes itself; its cap is
#      11 hours because NRMS on MIND-large takes about 8 (docs/models.md);
#   2. the card: the driver, then TensorFlow seeing the GPU and running a matrix multiply, which
#      a bad host fails (06 rented two such hosts);
#   3. the two environments (this project's, and NRMS's own) and the data, each file checked
#      against manifests/checksums.json.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/bin:$PATH" UV_LINK_MODE=copy PYTHONUNBUFFERED=1 LEDE_DATA=/root/lede-data
set -a; . ./.env; . /root/.lede.env; set +a

nohup python3 -c "
import os, time
from lede.ops import watchdog as wd
wd.watch(wd.RunPod(wd.key_from_env()), wd.Policy(idle_minutes=30, max_hours=${MAX_HOURS:-11}),
         self_id=os.environ['RUNPOD_POD_ID'], clock=time.time)
" > /root/watchdog.log 2>&1 &
echo "watchdog pid $!"

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --frozen
uv venv /root/nrms-env --python 3.11 -q
uv pip install -q --python /root/nrms-env/bin/python -r nrms/requirements.txt
uv pip install -q --python /root/nrms-env/bin/python --no-deps recommenders==1.2.1
/root/nrms-env/bin/python - <<'PY'
import tensorflow as tf
gpus = tf.config.list_physical_devices("GPU")
assert gpus, "TensorFlow sees no GPU"
a = tf.random.normal([4096, 4096])
print(tf.__version__, gpus, float(tf.reduce_sum(a @ a)))
PY
.venv/bin/lede data fetch ${DATASETS:-mind-small-train mind-small-dev mind-large-train mind-large-dev glove-6b}
echo SETUPDONE
