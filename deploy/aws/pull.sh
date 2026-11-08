#!/usr/bin/env bash
# Copy files from the machine's checkout back into this one, for what gets committed: the
# manifest after a first fetch, split and count summaries. Paths are relative to the repository.
#   pull.sh manifests/checksums.json
set -euo pipefail
. "$(dirname "$0")/common.sh"
for p in "$@"; do
  mkdir -p "$REPO/$(dirname "$p")"
  scp "${SSH_OPTS[@]}" "ubuntu@$(host):lede/$p" "$REPO/$p"
done
