#!/usr/bin/env bash
# Run by hand, once per machine: asks for the Hugging Face read token without echoing it, checks
# it with Hugging Face from the rented machine, and only then writes it to ~/.lede.env there
# (mode 600). It is never stored on the desktop, never in shell history and never in the
# repository. run.sh loads it for each command.
#
# The input is cleaned first: on 2026-11-08 a second paste stored a token Hugging Face refused,
# most likely with the terminal's bracketed-paste markers or stray whitespace in it.
set -euo pipefail
. "$(dirname "$0")/common.sh"
read -rsp "Hugging Face read token: " T
echo
T=${T//$'\e[200~'/}
T=${T//$'\e[201~'/}
T=$(printf '%s' "$T" | tr -d '[:space:][:cntrl:]')
case "$T" in
  hf_*) ;;
  *) echo "that does not start with hf_ (${#T} characters); nothing stored" >&2; exit 1 ;;
esac
CODE=$(printf '%s' "$T" | on 'read -r T; curl -s -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $T" https://huggingface.co/api/whoami-v2')
if [ "$CODE" != 200 ]; then
  echo "Hugging Face answered $CODE to that token (${#T} characters); nothing stored" >&2
  exit 1
fi
printf 'HF_TOKEN=%s\n' "$T" | on 'umask 077 && cat > ~/.lede.env'
unset T
echo "token accepted by Hugging Face and stored on $(host)"
