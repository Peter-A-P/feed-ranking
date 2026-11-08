#!/usr/bin/env bash
# A lede command on the rented machine, with ~/.lede.env loaded if it is there:
#   run.sh data fetch mind-small-train mind-small-dev
set -euo pipefail
. "$(dirname "$0")/common.sh"
args=$(printf '%q ' "$@")
on "cd ~/lede && if [ -f ~/.lede.env ]; then set -a; . ~/.lede.env; set +a; fi && .venv/bin/lede $args"
