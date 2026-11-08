#!/usr/bin/env bash
# Run once, with the account's own login: makes the IAM user `lede` with only the rights in
# iam-policy.json (EC2 in ca-central-1, stop and terminate only what is tagged project=lede, this
# project's budget) and stores its access key as the local profile `lede`. The key goes straight
# into ~/.aws/credentials and is never printed. To remove it all:
#   aws iam list-access-keys --user-name lede, then delete-access-key for each,
#   aws iam delete-user-policy --user-name lede --policy-name lede,
#   aws iam delete-user --user-name lede
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export AWS_PROFILE=${ROOT_PROFILE:-default}
export MSYS_NO_PATHCONV=1
POLICY="$(cygpath -m "$HERE" 2>/dev/null || echo "$HERE")/iam-policy.json"

aws iam get-user --user-name lede >/dev/null 2>&1 \
  || aws iam create-user --user-name lede --tags Key=project,Value=lede >/dev/null
aws iam put-user-policy --user-name lede --policy-name lede --policy-document "file://$POLICY"
# A profile missing either half is remade from a fresh key: the first run on 2026-11-07 stored
# the id but not the secret (text output read through a process substitution in Git Bash), so
# the key is now parsed from JSON, and any key the profile cannot use is deleted.
if ! aws configure get aws_secret_access_key --profile lede >/dev/null 2>&1; then
  for old in $(aws iam list-access-keys --user-name lede --query 'AccessKeyMetadata[].AccessKeyId' --output text); do
    aws iam delete-access-key --user-name lede --access-key-id "$old"
  done
  KEYJSON=$(aws iam create-access-key --user-name lede --output json)
  KID=$(printf '%s' "$KEYJSON" | python -c "import json,sys; print(json.load(sys.stdin)['AccessKey']['AccessKeyId'])")
  SECRET=$(printf '%s' "$KEYJSON" | python -c "import json,sys; print(json.load(sys.stdin)['AccessKey']['SecretAccessKey'])")
  unset KEYJSON
  [ ${#SECRET} -ge 30 ] || { echo "no secret in the new key; nothing stored" >&2; exit 1; }
  aws configure set aws_access_key_id "${KID%$'\r'}" --profile lede
  aws configure set aws_secret_access_key "${SECRET%$'\r'}" --profile lede
  aws configure set region ca-central-1 --profile lede
  unset SECRET
fi
AWS_PROFILE=lede aws sts get-caller-identity --query Arn --output text
echo "profile lede ready"
