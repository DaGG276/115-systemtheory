#!/usr/bin/env bash
# [Kuan project] Every 5 minutes, append available memory, load and the number of bus36 DQN processes to
# team/logs/mem.log (about 51 per 4 runs: 4 main + 40 workers + helpers; a sudden drop = a training died).
# Stops by itself after HOURS hours (default 50).
# Start (fully detached, in team/):  setsid -f nohup scripts/mem_monitor.sh [HOURS] [GRID] > /dev/null 2>&1 < /dev/null
# GRID (default bus36) picks which DQN runs are counted, e.g. bus118 (added 2026-12-14).
cd "$(dirname "$0")/.." || exit 1
HOURS=${1:-50}
GRID=${2:-bus36}
END=$(( $(date +%s) + HOURS * 3600 ))
echo "# $(date '+%F %T') monitor started for ${HOURS} h, counting ${GRID} DQN processes (pid $$)" >> logs/mem.log
while [ "$(date +%s)" -lt "$END" ]; do
  avail=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
  load=$(cut -d' ' -f1 /proc/loadavg)
  n=$(pgrep -u "$(id -u)" -fc "main.py --alg DQN .*${GRID}")
  echo "$(date '+%F %T') avail_MB=${avail} load=${load} dqn_${GRID}_procs=${n}" >> logs/mem.log
  sleep 300
done
