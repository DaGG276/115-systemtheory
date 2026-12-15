#!/usr/bin/env bash
# [Kuan project] Learning curve of one training run on the team's fixed test split: evaluate every snapshot
# in RL2Grid/checkpoint/snapshots/<RUN>/step_*.tar with evaluate.py (pure policy, no simulate), skipping
# snapshots already evaluated. Our version of Frank's eval_snapshots.sh (our snapshots live in a folder per run).
#
# Usage (in team/scripts):  ./eval_run_curve.sh <RUN folder name> [split json] [workers] [extra evaluate.py args]
#   e.g. ./eval_run_curve.sh DQN_bus36-MO-v0_T_0_0_H___double_1796... ../splits/bus36-MO-v0.json 8
# Output: ../results/curve/<alg>_<RUN>_step_*_test.json ; prints "global_step mean_survival ci95" per snapshot.
set -euo pipefail
cd "$(dirname "$0")"
PY=python
RUN=$1; SPLIT=${2:-../splits/bus36-MO-v0.json}; WORKERS=${3:-8}; shift; [ $# -gt 0 ] && shift; [ $# -gt 0 ] && shift
SNAP=../RL2Grid/checkpoint/snapshots/$RUN
mkdir -p ../results/curve
for f in $(ls "$SNAP"/step_*.tar | sort -V); do
    out=../results/curve/${RUN}_$(basename "$f" .tar)_test.json
    [ -f "$out" ] || OMP_NUM_THREADS=1 $PY evaluate.py --ckpt "$f" --split "$SPLIT" --subset test --workers "$WORKERS" --out "$out" "$@" > /dev/null 2>&1
    $PY -c "import json; s=json.load(open('$out'))['summary']; print(s['global_step'], round(s['mean_survival'], 4), round(s['ci95'], 3))"
done
