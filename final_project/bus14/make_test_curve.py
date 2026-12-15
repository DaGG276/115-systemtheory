"""Official test result and test-set learning curve of one finished training run.

Rule (decided with Kuan on 2026-11-23)
- Official result = the FINAL model only (the last snapshot of the run), evaluated once on the test
  scenarios 0000-0009 -> results/<RUN>_step<X>M.csv  (one file per training run).
- Learning curve = POINTS evenly spaced snapshots: the snapshot closest to k/POINTS of the trained steps,
  k = 1 ... POINTS-1 -> results/curve/<RUN>_step<X>M.csv. Its last point is the official result above,
  so the final model is not stored twice.
Files that already exist are not evaluated again (evaluate.py is deterministic: same model, same seed,
same result).

Usage (run with the rl2grid conda env, in grid2op_project):
    python make_test_curve.py RUN SNAPSHOT_DIR [--points 20]
    e.g. python make_test_curve.py PPO_V_s0 RL2Grid/checkpoint/snapshots/PPO_bus14_T_0_0__I__1795238896_34105
RUN is the short name used in the figures: <ALG>_<VARIANT>_s<SEED>, e.g. PPO_V_s0, DQN_I_s0.
"""
import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")
CURVE = os.path.join(RESULTS, "curve")


def snapshot_steps(folder):
    """Sorted list of (training step, path) of the snapshots in a folder."""
    snaps = []
    for f in os.listdir(folder):
        m = re.fullmatch(r"step_(\d+)\.tar", f)
        if m:
            snaps.append((int(m.group(1)), os.path.join(folder, f)))
    return sorted(snaps)


def pick_curve_points(snaps, points):
    """Snapshots closest to k/points of the final step, k = 1..points-1 (without duplicates or the final one)."""
    final_step = snaps[-1][0]
    picked = []
    for k in range(1, points):
        target = final_step * k / points
        step, path = min(snaps[:-1], key=lambda s: abs(s[0] - target))
        if (step, path) not in picked:
            picked.append((step, path))
    return picked


def evaluate(path, name, out_dir):
    out = os.path.join(out_dir, f"{name}.csv")
    if os.path.exists(out):
        print(f"  {name}: already done")
        return
    res = subprocess.run([sys.executable, os.path.join(ROOT, "evaluate.py"), path, "--name", name,
                          "--out-dir", out_dir], capture_output=True, text=True,
                         env={**os.environ, "OMP_NUM_THREADS": "1"})
    mean = [l for l in res.stdout.splitlines() if l.startswith("Mean survival rate")]
    if res.returncode != 0 or not mean:
        print(f"  {name}: FAILED\n{res.stdout[-2000:]}\n{res.stderr[-2000:]}")
        sys.exit(1)
    print(f"  {name}: {mean[0]}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="short run name, e.g. PPO_V_s0")
    parser.add_argument("snapshot_dir", help="RL2Grid/checkpoint/snapshots/<run folder>")
    parser.add_argument("--points", type=int, default=20)
    opts = parser.parse_args()

    snaps = snapshot_steps(opts.snapshot_dir)
    if not snaps:
        sys.exit(f"no snapshots in {opts.snapshot_dir}")
    final_step, final_path = snaps[-1]
    print(f"{opts.run}: {len(snaps)} snapshots, final model at {final_step:,} steps")

    print("Official result (final model):")
    evaluate(final_path, f"{opts.run}_step{final_step / 1e6:.2f}M", RESULTS)

    curve = pick_curve_points(snaps, opts.points)
    print(f"Learning curve ({len(curve)} snapshots + the final model):")
    for step, path in curve:
        evaluate(path, f"{opts.run}_step{step / 1e6:.2f}M", CURVE)


if __name__ == "__main__":
    main()
