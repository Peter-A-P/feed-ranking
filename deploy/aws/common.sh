# Sourced by every script here. One project tag, one region, one named profile with only the
# rights in iam-policy.json (iam-user.sh makes it); the account's root login is never used to
# launch.
export AWS_PROFILE=${AWS_PROFILE:-lede}
export AWS_REGION=ca-central-1
export MSYS_NO_PATHCONV=1  # Git Bash would rewrite /aws/service/... and /home/... as paths
NAME=lede-cpu
TAG="Key=project,Value=lede"
KEY=${KEY:-$HOME/.ssh/lede_cpu}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# A Windows-form path in Git Bash: with MSYS_NO_PATHCONV set, git.exe cannot read /c/...
REPO=$(cd "$HERE/../.." && { pwd -W 2>/dev/null || pwd; })

# The instance's id and public address, looked up by tag every time: the address changes
# whenever the instance stops and starts.
instance_id() {
  aws ec2 describe-instances --filters "Name=tag:Name,Values=$NAME" \
    Name=instance-state-name,Values=pending,running,stopping,stopped \
    --query 'Reservations[0].Instances[0].InstanceId' --output text
}
host() {
  local ip
  ip=$(aws ec2 describe-instances --filters "Name=tag:Name,Values=$NAME" \
    Name=instance-state-name,Values=running \
    --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
  if [ "$ip" = "None" ]; then
    echo "no running $NAME" >&2
    return 1
  fi
  echo "$ip"
}
SSH_OPTS=(-i "$KEY" -o StrictHostKeyChecking=accept-new
  -o "UserKnownHostsFile=$HOME/.ssh/known_hosts_lede" -o ConnectTimeout=10
  -o ServerAliveInterval=15 -o ServerAliveCountMax=4)  # a machine taken back never says goodbye
on() { ssh "${SSH_OPTS[@]}" "ubuntu@$(host)" "$@"; }
