#!/usr/bin/env bash
# Run by hand, once per machine: asks for the Hugging Face read token without echoing it and
# writes it to ~/.lede.env on the rented machine (mode 600). It is never stored on the desktop,
# never in shell history and never in the repository. run.sh loads it for each command.
set -euo pipefail
. "$(dirname "$0")/common.sh"
read -rsp "Hugging Face read token: " T
echo
printf 'HF_TOKEN=%s\n' "$T" | on 'umask 077 && cat > ~/.lede.env'
unset T
echo "stored on $(host)"
