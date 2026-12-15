#!/usr/bin/env bash
# [Kuan project] bus36 version of ../queue_runner.sh: keep at most MAX_SLOTS DQN trainings running; when a slot
# frees up, start the next run listed in team/run_queue.txt (via team/run_dqn36.sh).
#
# Start (fully detached, in team/):  setsid -f nohup ./queue_runner.sh [PID ...] > /dev/null 2>&1 < /dev/null
#   PID ... : trainings that are already running, so that they count as busy slots
# Queue file run_queue.txt: one run per line "VARIANT SEED" (e.g. "dueling 1"); the top line is started next;
#   lines starting with # are ignored. The line is removed from the file when the run starts.
# Pause / stop the queue:  touch queue.STOP   (running trainings are NOT affected)
# Log: team/logs/queue.log
cd "$(dirname "$0")" || exit 1
ROOT=$(pwd)
QUEUE=$ROOT/run_queue.txt
LOG=$ROOT/logs/queue.log
MAX_SLOTS=4          # trainings at the same time (each: 10 parallel copies, ~7 GB at the end)
MIN_FREE_GB=12       # do not start a run if the server has less free memory than this
MIN_RUNTIME_MIN=15   # a run that ends sooner than this probably crashed -> pause the queue

declare -A START NAME   # pid -> start time (epoch, 0 = unknown), description
for p in "$@"; do START[$p]=0; NAME[$p]="already-running pid $p"; done

log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
alive() { kill -0 "$1" 2>/dev/null && [[ "$(ps -o stat= -p "$1")" != Z* ]]; }

mkdir -p "$ROOT/logs"
log "queue runner started (pid $$); already running: ${*:-none}"
while true; do
  # 1. forget runs that have finished
  for p in "${!START[@]}"; do
    if ! alive "$p"; then
      if [ "${START[$p]}" -ne 0 ]; then
        ran=$(( ($(date +%s) - START[$p]) / 60 ))
        log "finished: ${NAME[$p]} after ${ran} min"
        if [ "$ran" -lt "$MIN_RUNTIME_MIN" ]; then
          log "WARNING: it stopped after only ${ran} min (crash?) -> queue paused (remove queue.STOP to resume)"
          touch "$ROOT/queue.STOP"
        fi
      else
        log "finished: ${NAME[$p]}"
      fi
      unset "START[$p]" "NAME[$p]"
    fi
  done

  # 2. paused?
  if [ -e "$ROOT/queue.STOP" ]; then
    if [ ${#START[@]} -eq 0 ]; then log "queue paused and nothing running -> exit"; exit 0; fi
    sleep 60; continue
  fi

  # 3. next run in the queue
  next=$(grep -v '^\s*#' "$QUEUE" 2>/dev/null | grep -v '^\s*$' | head -1)
  if [ -z "$next" ]; then
    if [ ${#START[@]} -eq 0 ]; then log "queue empty and nothing running -> exit"; exit 0; fi
    sleep 60; continue
  fi

  # 4. start it if a slot and enough memory are free
  free_gb=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
  if [ ${#START[@]} -lt $MAX_SLOTS ]; then
    if [ "$free_gb" -ge $MIN_FREE_GB ]; then
      line_no=$(grep -n -v '^\s*#' "$QUEUE" | grep -v '^[0-9]*:\s*$' | head -1 | cut -d: -f1)
      sed -i "${line_no}d" "$QUEUE"
      read -r VARIANT SEED <<< "$next"
      ./run_dqn36.sh "$VARIANT" "$SEED" > /dev/null 2>&1 < /dev/null &
      p=$!
      START[$p]=$(date +%s); NAME[$p]="DQN36 $VARIANT seed $SEED (pid $p)"
      log "started: ${NAME[$p]}; free memory ${free_gb} GB"
      sleep 120   # let it allocate its memory before starting anything else
    else
      log "slot free, but only ${free_gb} GB memory available (< ${MIN_FREE_GB} GB) -> waiting"
      sleep 300
    fi
  else
    sleep 60
  fi
done
