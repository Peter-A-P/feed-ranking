#!/usr/bin/env bash
# After provision.sh (it calls this): waits for cloud-init, copies the committed tree at HEAD
# (git archive, so nothing ignored travels: no .env, no data, no private notes), installs the
# CPU extras, and starts the idle guard as a service that comes back on every boot. Run it again
# after any commit the machine needs.
set -euo pipefail
. "$(dirname "$0")/common.sh"

for _ in $(seq 1 60); do
  if on true 2>/dev/null; then break; fi
  sleep 5
done
on 'cloud-init status --wait >/dev/null; mkdir -p ~/lede ~/lede-data'
git -C "$REPO" archive --format=tar HEAD | on 'tar -x -C ~/lede'
git -C "$REPO" rev-parse HEAD | on 'cat > ~/lede/COMMIT'
on 'cd ~/lede && ~/.local/bin/uv sync --frozen --extra index --extra spark --extra gbdt --extra tf -q'
on 'sudo tee /etc/systemd/system/lede-idle.service >/dev/null' < "$HERE/lede-idle.service"
on 'sudo systemctl daemon-reload && sudo systemctl enable -q lede-idle.service && sudo systemctl restart lede-idle.service'
on 'systemctl is-active lede-idle.service lede-lifetime.service; nproc; free -g | sed -n 2p'
echo "ready: $(git -C "$REPO" rev-parse --short HEAD) on $(host)"
