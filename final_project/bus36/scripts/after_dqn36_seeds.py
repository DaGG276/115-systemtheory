"""[Kuan project] Seeds 1 and 2 of the bus36 DQN runs (Kuan 2026-12-07: "run the 3 seeds").

Waits until the given processes have ended (normally the queue runner, which exits when the queue is empty and
every training has finished), then evaluates every seed exactly like after_dqn36.py did for seed 0
(same evaluate.py calls, same file names, results that already exist are not recomputed):

  official result = final model (last snapshot), pure policy        -> ../results/dqn_<RUN>_step_<N>_test.json
                    final model, --topk 209 --stop-rho 0.9         -> ../results/dqn_<RUN>_step_<N>_top209_stop0.9_test.json
  learning curve  = 19 evenly spaced snapshots, pure policy        -> ../results/curve/<RUN>_step_<N>_test.json

The seed is part of the run name (DQN_bus36-MO-v0_T_<seed>_0_H___<variant>_<time>_<rand>), so seed 0 is found
exactly as before and its existing results are only read.

Outputs (seed 0's summary_dqn36.csv is left untouched):
  ../results/summary_dqn36_seeds.csv      one row per (variant, seed)
  ../results/summary_dqn36_seed_mean.csv  one row per variant: mean, SD and 95% CI over seeds
Log: ../logs/after_dqn36_seeds.log

Start (fully detached, in team/scripts):
    setsid -f nohup python after_dqn36_seeds.py --wait <QUEUE_RUNNER_PID> \
        > /dev/null 2>&1 < /dev/null
"""
import argparse
import csv
import glob
import os
import re
import statistics
import subprocess
import time

import after_dqn36 as base

base.LOG = os.path.join(base.LOGS, "after_dqn36_seeds.log")  # base.log() writes here from now on
log = base.log
T_975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}  # Student t, two-sided 95%, by number of seeds


def run_folder(variant, seed):
    folders = sorted(glob.glob(os.path.join(base.SNAP_ROOT, f"DQN_bus36-MO-v0_T_{seed}_0_H___{variant}_*")))
    folders = [f for f in folders if re.fullmatch(rf"DQN_bus36-MO-v0_T_{seed}_0_H___{variant}_\d+_\d+", os.path.basename(f))]
    return folders[-1] if folders else None


def train_eval_last10(variant, seed):
    path = os.path.join(base.LOGS, f"DQN36_{variant}_s{seed}.log")
    if not os.path.exists(path):
        return None
    vals = [float(m.group(1)) for m in re.finditer(r"Eval at step \d+, survival=([\d.]+)%", open(path).read())]
    return round(sum(vals[-10:]) / len(vals[-10:]) / 100, 4) if vals else None


def dqn36_processes():
    """(pid, parent pid) of our bus36 DQN processes (main processes and their workers share the command line)."""
    out = subprocess.run(["pgrep", "-u", str(os.getuid()), "-f", "main.py --alg DQN .*bus36"],
                         capture_output=True, text=True).stdout.split()
    procs = []
    for pid in out:
        try:
            with open(f"/proc/{pid}/stat") as f:
                procs.append((int(pid), int(f.read().rsplit(")", 1)[1].split()[1])))
        except (FileNotFoundError, ValueError):
            continue
    return procs


def queue_ended_normally():
    path = os.path.join(base.LOGS, "queue.log")
    last = open(path).read().strip().splitlines()[-1] if os.path.exists(path) else ""
    return last.endswith("nothing running -> exit")


def wait_for_trainings():
    """Each finished training leaves one orphaned worker (parent = 1) behind (CLAUDE.md). They are stopped only
    when the queue runner ended normally (it then saw every training end); otherwise a live training whose
    parent died would also have parent 1, so nothing is killed and we just wait."""
    normal = queue_ended_normally()
    log(f"queue runner ended {'normally' if normal else 'ABNORMALLY (see queue.log); orphans are not stopped'}")
    while True:
        procs = dqn36_processes()
        live = [p for p, pp in procs if pp != 1]
        orphans = [p for p, pp in procs if pp == 1]
        if orphans and normal:
            for p in orphans:
                subprocess.run(["kill", "-TERM", str(p)])
            log(f"stopped orphaned training workers {orphans}")
        if not live and (normal or not orphans):
            return
        log(f"bus36 DQN processes still running: {live + orphans}; waiting")
        time.sleep(300)


def evaluate_run(variant, seed):
    folder = run_folder(variant, seed)
    if folder is None or not base.snapshots(folder):
        log(f"{variant} seed {seed}: no snapshots found, skipped")
        return None
    run, snaps = os.path.basename(folder), base.snapshots(folder)
    step, path = snaps[-1]
    log(f"{variant} seed {seed}: {run}, {len(snaps)} snapshots, final at {step:,} steps")
    row = {"variant": variant, "seed": seed, "run": run, "final_step": step,
           "ended_by": "total steps" if step >= base.TOTAL_STEPS - 100 else "time limit",
           "train_eval_last10": train_eval_last10(variant, seed)}
    s = base.evaluate(path, os.path.join(base.RESULTS, f"dqn_{run}_step_{step:09d}_test.json"))
    if s:
        row.update(test_survival=round(s["mean_survival"], 4), test_ci95=round(s["ci95"], 4),
                   test_full=round(s["full_completion_rate"], 4), test_mean_actions=round(s["mean_actions"], 1))
    s = base.evaluate(path, os.path.join(base.RESULTS, f"dqn_{run}_step_{step:09d}_top209_stop0.9_test.json"),
                      base.TOPK_ARGS)
    if s:
        row.update(top209_survival=round(s["mean_survival"], 4), top209_ci95=round(s["ci95"], 4),
                   top209_full=round(s["full_completion_rate"], 4),
                   top209_sim_per_step=round(s["mean_simulate_per_step"], 2))
    best = (step, row.get("test_survival", 0.0))
    for st, p in base.pick_curve(snaps):
        s = base.evaluate(p, os.path.join(base.CURVE, f"{run}_step_{st:09d}_test.json"))
        if s and s["mean_survival"] > best[1]:
            best = (st, round(s["mean_survival"], 4))
    row.update(curve_best_step=best[0], curve_best_survival=best[1])
    return row


def seed_stats(values):
    n = len(values)
    if n == 0:
        return "", "", ""
    mean = statistics.fmean(values)
    if n == 1:
        return round(mean, 4), "", ""
    sd = statistics.stdev(values)
    return round(mean, 4), round(sd, 4), round(T_975.get(n, 1.96) * sd / n ** 0.5, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait", type=int, nargs="*", default=[], help="pids to wait for (queue runner)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--summary-dir", default=base.RESULTS)
    args = ap.parse_args()

    log(f"started (pid {os.getpid()}); waiting for {args.wait or 'nothing'}; seeds {args.seeds}")
    while any(base.alive(p) for p in args.wait):
        time.sleep(300)
    wait_for_trainings()
    log("no bus36 DQN training running; start evaluating")
    time.sleep(60)

    os.makedirs(base.CURVE, exist_ok=True)
    rows = [r for seed in args.seeds for v in base.VARIANTS if (r := evaluate_run(v, seed))]

    fields = ["variant", "seed", "run", "final_step", "ended_by", "train_eval_last10", "test_survival", "test_ci95",
              "test_full", "test_mean_actions", "top209_survival", "top209_ci95", "top209_full",
              "top209_sim_per_step", "curve_best_step", "curve_best_survival"]
    out = os.path.join(args.summary_dir, "summary_dqn36_seeds.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    mean_fields = ["variant", "n_seeds", "seeds", "test_mean", "test_sd", "test_ci95_seeds", "test_values",
                   "top209_mean", "top209_sd", "top209_ci95_seeds", "top209_values"]
    out_mean = os.path.join(args.summary_dir, "summary_dqn36_seed_mean.csv")
    with open(out_mean, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=mean_fields)
        w.writeheader()
        for v in base.VARIANTS:
            vr = [r for r in rows if r["variant"] == v and "test_survival" in r]
            test = [r["test_survival"] for r in vr]
            top = [r["top209_survival"] for r in vr if "top209_survival" in r]
            tm, tsd, tci = seed_stats(test)
            pm, psd, pci = seed_stats(top)
            w.writerow({"variant": v, "n_seeds": len(vr), "seeds": " ".join(str(r["seed"]) for r in vr),
                        "test_mean": tm, "test_sd": tsd, "test_ci95_seeds": tci,
                        "test_values": " ".join(f"{x:.4f}" for x in test),
                        "top209_mean": pm, "top209_sd": psd, "top209_ci95_seeds": pci,
                        "top209_values": " ".join(f"{x:.4f}" for x in top)})
    log(f"done; summaries in {out} and {out_mean}")


if __name__ == "__main__":
    main()
