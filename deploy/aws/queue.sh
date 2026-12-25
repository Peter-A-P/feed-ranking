#!/usr/bin/env bash
# Runs on the rented machine. `queue.sh <steps file>`: each line is a name, then a command. A step that
# ended is not run again: it leaves <name>.ok or <name>.fail in ~/queue. One that was cut off leaves
# neither, so it is run again when the machine comes back. Cron calls this every minute and the lock
# lets one copy run, so a spot interruption needs nobody to notice it.
set -uo pipefail
exec 9> ~/queue.lock
flock -n 9 || exit 0
mkdir -p ~/queue
export PATH=$HOME/lede/.venv/bin:$PATH TF_CPP_MIN_LOG_LEVEL=2
while read -r name command; do
  case "$name" in '' | '#'*) continue ;; esac
  [ -f ~/queue/"$name.ok" ] || [ -f ~/queue/"$name.fail" ] && continue
  start=$(date +%s)
  if bash -c "$command" > ~/queue/"$name.log" 2>&1 9>&- < /dev/null; then r=ok; else r=fail; fi
  echo "$name $r $(($(date +%s) - start)) s, ended $(date -u +%FT%TZ)" | tee ~/queue/"$name.$r" >> ~/queue/log
done < "$1"
