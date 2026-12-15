"""[Kuan project] Run once: wait for the bus118 DQN training (Kuan 2026-12-13, team/run_dqn118.sh) to end, then evaluate it
on the bus118 test split with evaluate.py, with the same rule as bus14 / bus36 (after_dqn36.py):

  official result = the final model (last snapshot of the run), evaluated once
      pure policy                                   -> ../results/dqn_<RUN>_step_<N>_test.json
      + simulate in policy order, stop when safe     -> ../results/dqn_<RUN>_step_<N>_top50_stop0.9_test.json
        (--topk 50 --stop-rho 0.9: all 50 actions of RL2Grid's difficulty-0 list, like top209 on bus36)
  learning curve  = 19 evenly spaced snapshots (closest to k/20 of the final step, k = 1..19), pure policy
                                                    -> ../results/curve/<RUN>_step_<N>_test.json
Results that already exist are not recomputed. At the end: ../results/summary_dqn118.csv.
Log: ../logs/after_dqn118.log

Start (fully detached, in team/scripts):
    setsid -f nohup python after_dqn118.py PID > /dev/null 2>&1 < /dev/null
PID = main.py process of the training to wait for (none: start evaluating immediately).
"""
import csv
import json
import os
import subprocess
import sys
import time

import after_dqn36 as base

HERE = base.HERE
TEAM = base.TEAM
RESULTS, CURVE = base.RESULTS, base.CURVE
SPLIT = os.path.join(TEAM, "splits", "bus118-MOB-v0.json")
LOG = os.path.join(base.LOGS, "after_dqn118.log")
VARIANT, SEED = "double", 0
TOPK_ARGS = ["--topk", "50", "--stop-rho", "0.9"]
TOPK_TAG = "top50_stop0.9"

# reuse the bus36 helpers with the bus118 split and log
base.SPLIT = SPLIT
base.LOG = LOG
base.WORKERS = 6     # bus118 copies are bigger; keep the exam light while other jobs run


def run_folder():
    import glob
    folders = sorted(glob.glob(os.path.join(base.SNAP_ROOT, f"DQN_bus118-MOB-v0_T_{SEED}_0_H___{VARIANT}_*")))
    return folders[-1] if folders else None


def train_eval_last10():
    import re
    path = os.path.join(base.LOGS, f"DQN118_{VARIANT}_s{SEED}.log")
    vals = [float(m.group(1)) for m in re.finditer(r"Eval at step \d+, survival=([\d.]+)%", open(path).read())]
    return round(sum(vals[-10:]) / len(vals[-10:]) / 100, 4) if vals else None


def main():
    pids = [int(p) for p in sys.argv[1:]]
    base.log(f"started (pid {os.getpid()}); waiting for training {pids or 'none'}")
    while any(base.alive(p) for p in pids):
        time.sleep(300)
    base.log("training ended")
    time.sleep(60)

    folder = run_folder()
    if folder is None or not base.snapshots(folder):
        base.log("no snapshots found, nothing to evaluate")
        return
    run, snaps = os.path.basename(folder), base.snapshots(folder)
    step, path = snaps[-1]
    base.log(f"{run}: {len(snaps)} snapshots, final at {step:,} steps")
    os.makedirs(CURVE, exist_ok=True)

    row = {"variant": VARIANT, "seed": SEED, "run": run, "final_step": step,
           "ended_by": "total steps" if step >= base.TOTAL_STEPS - 100 else "time limit",
           "train_eval_last10": train_eval_last10()}
    base.log("1/3 official result: final model, pure policy")
    s = base.evaluate(path, os.path.join(RESULTS, f"dqn_{run}_step_{step:09d}_test.json"))
    if s:
        row.update(test_survival=round(s["mean_survival"], 4), test_ci95=round(s["ci95"], 4),
                   test_full=round(s["full_completion_rate"], 4), test_mean_actions=round(s["mean_actions"], 1))
    base.log(f"2/3 official result: final model, simulate in policy order and stop when safe ({TOPK_TAG})")
    s = base.evaluate(path, os.path.join(RESULTS, f"dqn_{run}_step_{step:09d}_{TOPK_TAG}_test.json"), TOPK_ARGS)
    if s:
        row.update(topk_survival=round(s["mean_survival"], 4), topk_ci95=round(s["ci95"], 4),
                   topk_full=round(s["full_completion_rate"], 4),
                   topk_sim_per_step=round(s["mean_simulate_per_step"], 2))
    base.log("3/3 learning curve: 19 evenly spaced snapshots, pure policy")
    best = (step, row.get("test_survival", 0.0))
    for st, p in base.pick_curve(snaps):
        s = base.evaluate(p, os.path.join(CURVE, f"{run}_step_{st:09d}_test.json"))
        if s and s["mean_survival"] > best[1]:
            best = (st, round(s["mean_survival"], 4))
    row.update(curve_best_step=best[0], curve_best_survival=best[1])

    out = os.path.join(RESULTS, "summary_dqn118.csv")
    fields = ["variant", "seed", "run", "final_step", "ended_by", "train_eval_last10", "test_survival", "test_ci95",
              "test_full", "test_mean_actions", "topk_survival", "topk_ci95", "topk_full", "topk_sim_per_step",
              "curve_best_step", "curve_best_survival"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerow(row)
    base.log(f"done; summary in {out}")


if __name__ == "__main__":
    main()
