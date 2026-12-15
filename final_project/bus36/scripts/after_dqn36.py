"""[Kuan project] Run once: wait for the four bus36 DQN trainings (seed 0) to end, then evaluate them on the
team's test split (58 scenarios) with evaluate.py, following our rule (decided 2026-11-23 for bus14):

  official result = the final model (last snapshot of the run), evaluated once
      pure policy                                   -> ../results/dqn_<RUN>_step_<N>_test.json
      + simulate in policy order, stop when safe     -> ../results/dqn_<RUN>_step_<N>_top209_stop0.9_test.json
        (--topk 209 --stop-rho 0.9; CLAUDE.md, direction A step 4)
  learning curve  = 19 evenly spaced snapshots (closest to k/20 of the final step, k = 1..19), pure policy
                                                    -> ../results/curve/<RUN>_step_<N>_test.json
Results that already exist are not recomputed. At the end: ../results/summary_dqn36.csv.
Log: ../logs/after_dqn36.log

Start (fully detached, in team/scripts):
    setsid -f nohup python after_dqn36.py PID ... > /dev/null 2>&1 < /dev/null
PID ... = main.py processes of the trainings to wait for (none: start evaluating immediately).
"""
import csv
import glob
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
TEAM = os.path.dirname(HERE)
SNAP_ROOT = os.path.join(TEAM, "RL2Grid", "checkpoint", "snapshots")
RESULTS = os.path.join(TEAM, "results")
CURVE = os.path.join(RESULTS, "curve")
SPLIT = os.path.join(TEAM, "splits", "bus36-MO-v0.json")
LOGS = os.path.join(TEAM, "logs")
LOG = os.path.join(LOGS, "after_dqn36.log")
VARIANTS = ["vanilla", "double", "dueling", "per"]
POINTS = 20
WORKERS = 10
TOPK_ARGS = ["--topk", "209", "--stop-rho", "0.9"]
TOTAL_STEPS = 5_000_000


def log(msg):
    with open(LOG, "a") as f:
        f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}\n")


def alive(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def run_folder(variant):
    folders = sorted(glob.glob(os.path.join(SNAP_ROOT, f"DQN_bus36-MO-v0_T_0_0_H___{variant}_*")))
    return folders[-1] if folders else None


def snapshots(folder):
    snaps = []
    for f in os.listdir(folder):
        m = re.fullmatch(r"step_(\d+)\.tar", f)
        if m:
            snaps.append((int(m.group(1)), os.path.join(folder, f)))
    return sorted(snaps)


def pick_curve(snaps):
    final_step = snaps[-1][0]
    picked = []
    for k in range(1, POINTS):
        best = min(snaps[:-1], key=lambda s: abs(s[0] - final_step * k / POINTS))
        if best not in picked:
            picked.append(best)
    return picked


def evaluate(ckpt, out, extra=()):
    if not os.path.exists(out):
        cmd = [sys.executable, "evaluate.py", "--ckpt", ckpt, "--split", SPLIT, "--subset", "test",
               "--workers", str(WORKERS), "--out", out, *extra]
        res = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "1"})
        if res.returncode != 0 or not os.path.exists(out):
            log(f"FAILED {os.path.basename(out)}\n{res.stdout[-1500:]}\n{res.stderr[-1500:]}")
            return None
    s = json.load(open(out))["summary"]
    log(f"{os.path.basename(out)}: mean survival {s['mean_survival']:.3f} +/- {s['ci95']:.3f} "
        f"(full {s['full_completion_rate']:.2f}, {s['wall_seconds']} s)")
    return s


def train_eval_last10(variant):
    path = os.path.join(LOGS, f"DQN36_{variant}_s0.log")
    vals = [float(m.group(1)) for m in re.finditer(r"Eval at step \d+, survival=([\d.]+)%", open(path).read())]
    return round(sum(vals[-10:]) / len(vals[-10:]) / 100, 4) if vals else None


def main():
    pids = [int(p) for p in sys.argv[1:]]
    log(f"started (pid {os.getpid()}); waiting for trainings {pids or 'none'}")
    while any(alive(p) for p in pids):
        time.sleep(300)
    left = subprocess.run(["pgrep", "-f", "main.py --alg DQN .*bus36"], capture_output=True, text=True).stdout.split()
    log(f"all trainings ended; leftover bus36 DQN processes: {left or 'none'}")
    time.sleep(60)

    runs = {}
    for v in VARIANTS:
        folder = run_folder(v)
        if folder is None or not snapshots(folder):
            log(f"{v}: no snapshots found, skipped")
            continue
        runs[v] = (os.path.basename(folder), snapshots(folder))
        log(f"{v}: {runs[v][0]}, {len(runs[v][1])} snapshots, final at {runs[v][1][-1][0]:,} steps")

    os.makedirs(CURVE, exist_ok=True)
    rows = {}
    log("1/3 official result: final models, pure policy")
    for v, (run, snaps) in runs.items():
        step, path = snaps[-1]
        rows[v] = {"variant": v, "run": run, "final_step": step,
                   "ended_by": "total steps" if step >= TOTAL_STEPS - 100 else "time limit",
                   "train_eval_last10": train_eval_last10(v)}
        s = evaluate(path, os.path.join(RESULTS, f"dqn_{run}_step_{step:09d}_test.json"))
        if s:
            rows[v].update(test_survival=round(s["mean_survival"], 4), test_ci95=round(s["ci95"], 4),
                           test_full=round(s["full_completion_rate"], 4), test_mean_actions=round(s["mean_actions"], 1))
    log("2/3 official result: final models, simulate in policy order and stop when safe (top209, stop 0.9)")
    for v, (run, snaps) in runs.items():
        step, path = snaps[-1]
        s = evaluate(path, os.path.join(RESULTS, f"dqn_{run}_step_{step:09d}_top209_stop0.9_test.json"), TOPK_ARGS)
        if s:
            rows[v].update(top209_survival=round(s["mean_survival"], 4), top209_ci95=round(s["ci95"], 4),
                           top209_full=round(s["full_completion_rate"], 4),
                           top209_sim_per_step=round(s["mean_simulate_per_step"], 2))
    log("3/3 learning curves: 19 evenly spaced snapshots, pure policy")
    for v, (run, snaps) in runs.items():
        best = (rows[v]["final_step"], rows[v].get("test_survival", 0.0))
        for step, path in pick_curve(snaps):
            s = evaluate(path, os.path.join(CURVE, f"{run}_step_{step:09d}_test.json"))
            if s and s["mean_survival"] > best[1]:
                best = (step, round(s["mean_survival"], 4))
        rows[v].update(curve_best_step=best[0], curve_best_survival=best[1])

    out = os.path.join(RESULTS, "summary_dqn36.csv")
    fields = ["variant", "run", "final_step", "ended_by", "train_eval_last10", "test_survival", "test_ci95",
              "test_full", "test_mean_actions", "top209_survival", "top209_ci95", "top209_full",
              "top209_sim_per_step", "curve_best_step", "curve_best_survival"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows.values())
    log(f"done; summary in {out}")


if __name__ == "__main__":
    main()
