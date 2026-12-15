#!/usr/bin/env bash
# Launch one RL2Grid training run on bus14 with the RL2Grid paper's settings
# (Appendix F, Table F.1, topology column).
#
# Usage:  ./run_rl2grid.sh ALG VARIANT SEED N_ENVS [extra main.py args ...]
#   ALG     : PPO | DQN | SAC
#   VARIANT : V (vanilla) | I (idle heuristic) | R (recovery heuristic)
#   SEED    : random seed, e.g. 0
#   N_ENVS  : parallel copies of bus14; must divide 50 (2, 5, 10, 25, 50) so that
#             train-freq 50 and the PPO batch of 20,000 steps stay valid
# Extra args are appended last and override the defaults below (used for short tests).
# Set LOG_SUFFIX (e.g. LOG_SUFFIX=_test) to write to a different log file.
#
# Log: RL2Grid/logs/<ALG>_<VARIANT>_s<SEED><LOG_SUFFIX>.log
set -euo pipefail

ALG=$1; VARIANT=$2; SEED=$3; NENVS=$4; shift 4
ROOT=$(cd "$(dirname "$0")" && pwd)
PY=python
TEST_CHRONICS=(0000 0001 0002 0003 0004 0005 0006 0007 0008 0009)   # held-out test scenarios

# Shared settings
COMMON=(--env-id bus14 --action-type topology --difficulty 0 --n-envs "$NENVS" --seed "$SEED"
        --gamma 0.9 --overload-weight 0.5 --exclude-chronics "${TEST_CHRONICS[@]}"
        --time-limit 2790 --eval-freq 50000 --ckpt-freq 50000 --n-threads 4)

case $VARIANT in
  V) HEUR=(--use-heuristic False) ;;
  I) HEUR=(--use-heuristic True --heuristic-type idle) ;;
  R) HEUR=(--use-heuristic True --heuristic-type reconnect) ;;
  *) echo "VARIANT must be V, I or R"; exit 1 ;;
esac

# Algorithm settings (paper Table F.1; total timesteps = RL2Grid code defaults, not given in the paper)
case $ALG in
  PPO) ALGO=(--alg PPO --total-timesteps 80000000 --n-steps $((20000 / NENVS)) --n-minibatches 4
             --update-epochs 40 --actor-lr 0.0003 --critic-lr 0.0003 --clip-coef 0.2 --max-grad-norm 10) ;;
  DQN) ALGO=(--alg DQN --total-timesteps 5000000 --learning-starts 20000 --train-freq 50
             --tg-qnet-freq 5000 --buffer-size 1000000 --batch-size 128 --lr 0.0003 --eps-decay-frac 0.5) ;;
  SAC) ALGO=(--alg SAC --total-timesteps 10000000 --learning-starts 20000 --train-freq 50
             --actor-train-freq 2 --noise-clip 0.5 --buffer-size 500000 --batch-size 128
             --actor-lr 0.0003 --critic-lr 0.0003 --autotune False --alpha 0.2) ;;
  *) echo "ALG must be PPO, DQN or SAC"; exit 1 ;;
esac

LOG="$ROOT/RL2Grid/logs/${ALG}_${VARIANT}_s${SEED}${LOG_SUFFIX:-}.log"
cd "$ROOT/RL2Grid"
echo "[$(date '+%F %T')] python -u main.py ${ALGO[*]} ${HEUR[*]} ${COMMON[*]} $*" > "$LOG"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 exec "$PY" -u main.py "${ALGO[@]}" "${HEUR[@]}" "${COMMON[@]}" "$@" >> "$LOG" 2>&1
