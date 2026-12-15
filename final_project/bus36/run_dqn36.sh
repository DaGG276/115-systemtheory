#!/usr/bin/env bash
# [Kuan project] Direction A (DQN family) on bus36 with the team's common protocol (team/frank_docs/baseline.md):
#   AsprinChina 208 actions, reconnect heuristic, macro reward, agent acts when max rho >= 0.85,
#   Frank's train/val/test split, 10 parallel copies.
# Budget (Kuan 2026-12-01, same as our bus14 DQN runs, NOT the team's fixed 1M steps): at most 5,000,000 steps
#   (RL2Grid default; epsilon decays over the first 2.5M) and at most 2790 min (46.5 h), whichever comes first.
#   The snapshot at 1M steps can be compared with the team's 1M-step runs (note: epsilon is still ~0.62 there).
# DQN hyper-parameters: RL2Grid paper, Table F.1 (topology), as in our bus14 runs.
# Overload weight: 1.0 (RL2Grid code default = what the rest of the team uses; reward is part of the common protocol).
#
# Usage:  ./run_dqn36.sh VARIANT SEED [extra main.py args ...]
#   VARIANT : vanilla  (target = max of the target net)
#             double   (RL2Grid's DQN as is: online net selects, target net evaluates)
#             dueling  (double + dueling network)
#             per      (double + dueling + prioritized replay)
#   SEED    : 0, 1, 2
# Extra args are appended last and override the defaults (used for short tests).
# Set LOG_SUFFIX (e.g. LOG_SUFFIX=_smoke) to write to a different log file.
#
# Log: team/logs/DQN36_<VARIANT>_s<SEED><LOG_SUFFIX>.log
# Checkpoints: RL2Grid/checkpoint/ (run name contains the variant), snapshots every 50k steps in
#              RL2Grid/checkpoint/snapshots/<run>/step_*.tar
set -euo pipefail

VARIANT=$1; SEED=$2; shift 2
TEAM=$(cd "$(dirname "$0")" && pwd)
RL2GRID=$(cd "$TEAM/../RL2Grid" && pwd)
PY=python

COMMON=(--env-id bus36-MO-v0 --action-type topology --difficulty 0
        --action-file "$TEAM/data/bus36_asprin208_rl.npy"
        --use-heuristic True --heuristic-type reconnect --heuristic-reward macro --heuristic-threshold 0.85
        --split-file "$TEAM/splits/bus36-MO-v0.json"
        --n-envs 10 --seed "$SEED" --gamma 0.9 --overload-weight 1.0
        --time-limit 2790 --eval-freq 50000 --ckpt-freq 50000 --n-threads 4)

ALGO=(--alg DQN --total-timesteps 5000000 --learning-starts 20000 --train-freq 50
      --tg-qnet-freq 5000 --buffer-size 1000000 --batch-size 128 --lr 0.0003 --eps-decay-frac 0.5)

case $VARIANT in
  vanilla) VAR=(--dqn-target vanilla) ;;
  double)  VAR=() ;;
  dueling) VAR=(--dueling True) ;;
  per)     VAR=(--dueling True --per True) ;;
  *) echo "VARIANT must be vanilla, double, dueling or per"; exit 1 ;;
esac

mkdir -p "$TEAM/logs"
LOG="$TEAM/logs/DQN36_${VARIANT}_s${SEED}${LOG_SUFFIX:-}.log"
cd "$RL2GRID"
echo "[$(date '+%F %T')] python -u main.py ${ALGO[*]} ${VAR[*]} ${COMMON[*]} --run-tag $VARIANT $*" > "$LOG"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 exec "$PY" -u main.py "${ALGO[@]}" "${VAR[@]}" "${COMMON[@]}" --run-tag "$VARIANT" "$@" >> "$LOG" 2>&1
