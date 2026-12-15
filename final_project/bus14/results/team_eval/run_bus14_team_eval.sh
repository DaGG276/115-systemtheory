#!/usr/bin/env bash
# [Kuan project] 2026-12-15, for final_report.md: evaluate bus14 baselines and the bus14 heuristic models
# with the team's scripts (team/scripts/baselines.py, evaluate.py) on our test scenarios 0000-0009,
# so that bus14 can be compared with bus36 / bus118 under the same control flow:
#   - Greedy-50 (RL2Grid's first 50 actions, threshold 0.95) and do-nothing
#   - DQN / PPO with the idle (I) or recovery (R) heuristic: policy only, and sequential simulation
#     (--topk 50 --stop-rho 0.9: try actions in the policy's order, play the first with simulated max rho < 0.9)
# V models are not included (no heuristic: the policy acts every step, a different control flow);
# SAC is not included (team evaluate.py only reads DQN / PPO checkpoints).
# Note: the team scripts count survival without the step where the grid fails (ours counts it): < 0.02% difference.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
SPLIT="$HERE/bus14_test0000-0009.json"
SNAP="$ROOT/RL2Grid/checkpoint/snapshots"
PY=${PY:-python}
cd "$ROOT/team/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

$PY baselines.py --agent donothing --split "$SPLIT" --workers 10 --out "$HERE/baseline_donothing_bus14_test10.json"
$PY baselines.py --agent greedy --split "$SPLIT" --action-file "$ROOT/RL2Grid/env/action_spaces/bus14_action_space.npy" \
    --n-actions 50 --threshold 0.95 --workers 10 --out "$HERE/baseline_greedy50_bus14_test10.json"

for spec in PPO_I:PPO_bus14_T_0_0_H_I__1795238895_25097/step_013040000.tar \
            PPO_R:PPO_bus14_T_0_0_H___1795608006_8920/step_020580000.tar \
            DQN_I:DQN_bus14_T_0_0_H_I__1795428270_46072/step_004214790.tar \
            DQN_R:DQN_bus14_T_0_0_H___1795609566_14529/step_004999990.tar; do
  name=${spec%%:*}; ckpt="$SNAP/${spec#*:}"
  $PY evaluate.py --ckpt "$ckpt" --split "$SPLIT" --workers 10 --out "$HERE/${name}_s0_policy_test10.json"
  $PY evaluate.py --ckpt "$ckpt" --split "$SPLIT" --topk 50 --stop-rho 0.9 --workers 10 --out "$HERE/${name}_s0_top50_stop0.9_test10.json"
done
echo "done $(date '+%F %T')"
