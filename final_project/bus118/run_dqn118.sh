#!/usr/bin/env bash
# [Kuan project] bus118 trial (Kuan 2026-12-13): one DQN on bus118-MOB-v0 (l2rpn_wcci_2022) with the SAME protocol as our
# bus36 DQN runs (team/run_dqn36.sh): reconnect heuristic, macro reward, agent acts when max rho >= 0.85, 10 parallel
# copies, Table F.1 DQN hyper-parameters, at most 5,000,000 steps or 2790 min (46.5 h).
# Only difference: no curated action set exists for bus118, so the actions are RL2Grid's own list at difficulty 0
# (the first 50 of env/action_spaces/bus118-MOB-v0_action_space.npy). Not directly comparable with the paper's 0.27
# (the paper uses agent-only reward and threshold 0.95).
# Split: team/splits/bus118-MOB-v0.json, made with team/scripts/make_split.py (index % 10 == 0 -> test, == 5 -> val).
#
# Usage:  ./run_dqn118.sh VARIANT SEED [extra main.py args ...]      (VARIANT as in run_dqn36.sh; Kuan chose double)
# Set LOG_SUFFIX (e.g. LOG_SUFFIX=_smoke) to write to a different log file.
# Log: team/logs/DQN118_<VARIANT>_s<SEED><LOG_SUFFIX>.log
set -euo pipefail

VARIANT=$1; SEED=$2; shift 2
TEAM=$(cd "$(dirname "$0")" && pwd)
RL2GRID=$(cd "$TEAM/../RL2Grid" && pwd)
PY=python

COMMON=(--env-id bus118-MOB-v0 --action-type topology --difficulty 0
        --use-heuristic True --heuristic-type reconnect --heuristic-reward macro --heuristic-threshold 0.85
        --split-file "$TEAM/splits/bus118-MOB-v0.json"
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
LOG="$TEAM/logs/DQN118_${VARIANT}_s${SEED}${LOG_SUFFIX:-}.log"
cd "$RL2GRID"
echo "[$(date '+%F %T')] python -u main.py ${ALGO[*]} ${VAR[*]} ${COMMON[*]} --run-tag $VARIANT $*" > "$LOG"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 exec "$PY" -u main.py "${ALGO[@]}" "${VAR[@]}" "${COMMON[@]}" --run-tag "$VARIANT" "$@" >> "$LOG" 2>&1
