#!/bin/bash
# Run on the login node:  bash v2test/watch.sh
# Whenever the v2 branch of this repository changes, run v2test/run.sh as one short GPU job and show
# the result. Stops after 15 jobs, at 23:30 Hong Kong time, or with Ctrl+C.
cd "$(dirname "$0")/.." || exit 1
last="" jobs=0
while [ $jobs -lt 15 ] && [ "$(TZ=Asia/Hong_Kong date +%H%M)" -lt 2330 ]; do
  git fetch -q --depth 1 origin v2 2>/dev/null
  new=$(git rev-parse FETCH_HEAD)
  if [ "$new" != "$last" ]; then
    git reset -q --hard "$new"; last=$new; jobs=$((jobs + 1))
    echo "[$(TZ=Asia/Hong_Kong date +%H:%M)] version ${new:0:7}, job $jobs of 15 is running ..."
    j=$(sbatch --parsable --wait v2test/run.sh); sleep 2
    clear; echo "=== version ${new:0:7} ==="; tail -48 "v2-$j.out"
    echo "=== done $(TZ=Asia/Hong_Kong date +%H:%M), waiting for the next version ==="
  fi
  sleep 20
done
echo "Watcher stopped."
