#!/usr/bin/env bash
# From the laptop: rent one pod, run pod-setup.sh then a queue on it, copy the results back,
# and delete the pod. Ported from 17 (ops/pod-run.sh). The pod's own watchdog deletes it if this
# script or the laptop goes away; this script deletes it on every exit path it controls.
#
#   bash deploy/runpod/pod-run.sh                     # the NRMS reference run
#   QUEUE=deploy/runpod/week2-queue.sh ENVS=week2 PUSH_DATA=runs/nrms-out/scores.parquet \
#     MIN_MEMORY=62 bash deploy/runpod/pod-run.sh      # week 2: two-tower, re-ranker, table
#
# PUSH_DATA lists files under the data directory to copy to the pod's before the queue starts.
# The results tar holds manifests/ (extracted into the repository) and, from week 2, data/
# (extracted into the data directory); the NRMS run's nrms-out/ goes to the data directory's runs/.
#
# GPUS lists the cards to try, cheapest first; the first in supply is rented. All are 24 GB or
# more and of a generation TensorFlow 2.15's CUDA 12.2 build supports.
#
# Secrets: the code goes as `git archive HEAD` (nothing ignored, so no .env); the pod's .env
# carries only the RunPod key and the pod's own id; the Hugging Face token is copied from the AWS
# machine's ~/.lede.env straight into the pod's, through this script's pipe and never onto disk
# here. Nothing prints any of them.
set -euo pipefail
cd "$(dirname "$0")/../.."
NAME="${NAME:-lede-nrms-1}"
CLOUD="${CLOUD:-COMMUNITY}"
GPUS="${GPUS:-NVIDIA RTX A5000,NVIDIA GeForce RTX 3090,NVIDIA RTX A6000,NVIDIA A40,NVIDIA GeForce RTX 4090}"
QUEUE="${QUEUE:-deploy/runpod/nrms-queue.sh}"
ENVS="${ENVS:-nrms}"
MIN_MEMORY="${MIN_MEMORY:-48}"
PUSH_DATA="${PUSH_DATA:-}"
# HF_SECRET names a RunPod secret holding the Hugging Face token. With it, RunPod puts the token
# in the pod's environment and the AWS machine is not started (2026-11-10: its spot pool had no
# capacity, so the copy below could not run).
HF_SECRET="${HF_SECRET:-}"
# Not KEY: deploy/aws/common.sh reads KEY for the AWS machine's key (found 2026-11-08, when the
# token copy below tried the pod's key on the AWS machine).
POD_KEY="${POD_KEY:-$HOME/.ssh/runpod_smallprint}"
DATA="${LEDE_DATA:-C:/data/lede}"
LOGS="$DATA/pod-logs"
mkdir -p "$LOGS"

sweep() { uv run --no-sync lede ops pod-down --name "$NAME" || echo "SWEEP FAILED: check the console"; }
# Before the queue starts, every exit sweeps. Once it runs, an exit that is not the end leaves the
# pod to its own watchdog, which deletes it when idle: on 2026-11-08 this script swept a training
# pod it could not reach over SSH for twenty minutes, and the run was lost.
STARTED=""
FINISHED=""
on_exit() {
  if [ -z "$STARTED" ] || [ -n "$FINISHED" ]; then
    echo "exit: sweeping pods named $NAME"; sweep
  else
    echo "exit: leaving pod $id to its own watchdog ($(uv run --no-sync lede ops pod-status "$id" 2>/dev/null))"
  fi
}
trap on_exit EXIT
info=""
IFS=, read -ra cards <<< "$GPUS"
for GPU in "${cards[@]}"; do
  if info=$(uv run --no-sync lede ops pod-up --name "$NAME" --gpu "$GPU" --cloud "$CLOUD" --min-memory-gb "$MIN_MEMORY" --hf-secret "$HF_SECRET" 2>"$LOGS/pod-up.err"); then break; fi
  info=""
  if ! grep -q "SUPPLY_CONSTRAINT\|no longer any instances\|does not have the resources\|no .* available" "$LOGS/pod-up.err"; then
    echo "pod-up failed on $GPU:"; tail -5 "$LOGS/pod-up.err"; exit 1
  fi
done
[ -n "$info" ] || { echo "no card in supply"; exit 1; }
read -r id host port cost < <(python -c "import json,sys; d=json.loads(sys.argv[1]); print(d['id'], d['host'], d['port'], d['cost_per_hr'])" "$info")
echo "pod $id ($GPU, US\$$cost/h) at $host:$port, $(date -u +%FT%TZ)"

SSH=(ssh -i "$POD_KEY" -o BatchMode=yes -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$HOME/.ssh/known_hosts_lede_pod" -o ServerAliveInterval=30 -o ConnectTimeout=30 -p "$port" "root@$host")
# A fresh pod's sshd sometimes resets the first connections (17, 2026-11-02): each step retries.
retry() { for i in 1 2 3 4 5 6; do "$@" && return 0; echo "retry $i: $1"; sleep 20; done; return 1; }
for i in $(seq 1 20); do "${SSH[@]}" true 2>/dev/null && break; sleep 15; done
push_code() { git archive --format=tar HEAD | "${SSH[@]}" "mkdir -p /root/lede && tar -x -C /root/lede"; }
push_env() {
  {
    grep -E '^RUNPOD_API_KEY=' .env
    echo "RUNPOD_POD_ID=$id"
  } | "${SSH[@]}" "umask 077 && cat > /root/lede/.env"
}
push_hf_token() {
  # Stopped again only if this started it: a benchmark may be running there.
  local ok=0 was_up=""
  (. deploy/aws/common.sh; host) >/dev/null 2>&1 && was_up=1
  bash deploy/aws/provision.sh start >/dev/null || return 1
  (. deploy/aws/common.sh; on 'cat ~/.lede.env') |
    "${SSH[@]}" "umask 077 && cat > /root/.lede.env && grep -q '^HF_TOKEN=hf_' /root/.lede.env" || ok=1
  [ -n "$was_up" ] || bash deploy/aws/provision.sh stop >/dev/null
  return "$ok"  # the copy's status, not the stop's
}
retry push_code
retry push_env
# The token from the pod's own environment (RunPod's secret), never printed.
pod_hf_token() {
  "${SSH[@]}" "umask 077 && tr '\\0' '\\n' < /proc/1/environ | grep '^HF_TOKEN=hf_' > /root/.lede.env"
}
if [ -n "$HF_SECRET" ]; then retry pod_hf_token; else retry push_hf_token; fi
push_data() {
  local f
  for f in $PUSH_DATA; do
    "${SSH[@]}" "mkdir -p /root/lede-data/$(dirname "$f")" &&
      scp -q -i "$POD_KEY" -o UserKnownHostsFile="$HOME/.ssh/known_hosts_lede_pod" -P "$port" "$DATA/$f" "root@$host:/root/lede-data/$f" || return 1
  done
}
retry push_data
# The queue runs in its own session with no terminal, so it outlives the ssh call that started
# it (the settings are exported, so the queue sees SMOKE as well as the setup), and the start counts only once the log has a line in it (17 lost an hour and a half to an
# empty log taken for a running queue).
start() {
  "${SSH[@]}" "cd /root/lede && test -s /root/run.log || { setsid nohup bash -c 'export MAX_HOURS=${MAX_HOURS:-11} ENVS=$ENVS SMOKE=${SMOKE:-1}; bash deploy/runpod/pod-setup.sh && bash $QUEUE; echo ALLDONE \$?' > /root/run.log 2>&1 < /dev/null & disown; }" &&
    for _ in 1 2 3 4 5 6; do sleep 10; "${SSH[@]}" "test -s /root/run.log" && return 0; done
  echo "the queue left no log line within a minute"; return 1
}
retry start
STARTED=1

# The log and, once there, the results come back on every poll, so whatever finished is here even
# if the pod is lost.
pull() {
  scp -q -i "$POD_KEY" -o UserKnownHostsFile="$HOME/.ssh/known_hosts_lede_pod" -P "$port" "root@$host:/root/run.log" "$LOGS/$NAME.log" 2>/dev/null
  # The tar is fetched again only when it has changed size (week 2's is about a gigabyte).
  local remote local_size
  remote=$("${SSH[@]}" "stat -c %s /root/results.tar 2>/dev/null" 2>/dev/null) || remote=""
  local_size=$(stat -c %s "$LOGS/$NAME.tar" 2>/dev/null) || local_size=""
  if [ -n "$remote" ] && [ "$remote" != "$local_size" ]; then
    scp -q -i "$POD_KEY" -o UserKnownHostsFile="$HOME/.ssh/known_hosts_lede_pod" -P "$port" "root@$host:/root/results.tar" "$LOGS/$NAME.tar" 2>/dev/null
  fi
}
# When SSH fails, RunPod's API says whether the pod is still there; only a pod that is gone or
# no longer running ends the wait. An unreachable pod that is still working is waited for.
until "${SSH[@]}" "grep -q ALLDONE /root/run.log" 2>/dev/null; do
  if "${SSH[@]}" true 2>/dev/null; then
    pull || true
  else
    st=$(uv run --no-sync lede ops pod-status "$id" 2>/dev/null || echo "UNKNOWN (API failed)")
    echo "$(date -u +%FT%TZ) no SSH; RunPod says: $st"
    case "$st" in GONE*|EXITED*|TERMINATED*) echo "the pod is gone"; FINISHED=1; exit 1 ;; esac
  fi
  sleep 120
done
FINISHED=1
retry pull
grep -E "^(ok|FAIL)|ALLDONE|Error" "$LOGS/$NAME.log" | tail -5 || true
if [ -f "$LOGS/$NAME.tar" ]; then
  # The manifests go into the repository; scores, vectors and run records stay in the data dir.
  T="$LOGS/$NAME.tar"
  tar --force-local -xf "$T" manifests
  # The listing is read whole first: `tar | grep -q` stops tar at the first match, and pipefail
  # then calls that a failure (2026-12-25: the data was in the tar and was not extracted).
  members=$(tar --force-local -tf "$T")
  if grep -q '^data/' <<< "$members"; then
    tar --force-local -xf "$T" -C "$DATA" --strip-components=1 data
  fi
  if grep -q '^nrms-out/' <<< "$members"; then
    mkdir -p "$DATA/runs" && tar --force-local -xf "$T" -C "$DATA/runs" nrms-out
  fi
fi
echo "done $(date -u +%FT%TZ)"
