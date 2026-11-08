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
if ! aws configure get aws_access_key_id --profile lede >/dev/null 2>&1; then
  read -r KID SECRET < <(aws iam create-access-key --user-name lede \
    --query 'AccessKey.[AccessKeyId,SecretAccessKey]' --output text)
  aws configure set aws_access_key_id "$KID" --profile lede
  aws configure set aws_secret_access_key "$SECRET" --profile lede
  aws configure set region ca-central-1 --profile lede
  unset SECRET
fi
echo "profile lede ready"
