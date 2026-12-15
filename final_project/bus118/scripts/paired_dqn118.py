"""[Kuan project] 2026-12-15, for final_report.md: paired comparisons on the 167 bus118-MOB-v0 test scenarios.

Same method as paired_dqn36.py / Frank's compare_results.py: for each pair (A, B), per-scenario difference B - A,
mean +/- 1.96 sd / sqrt(n), and the number of scenarios where B is better / worse by more than 0.01.
Also prints the test learning curve (policy only) of the DQN snapshots.

Run (in team/scripts):  python paired_dqn118.py      -> ../results/paired_dqn118.csv
"""
import csv, glob, json, os, re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")
RUN = "DQN_bus118-MOB-v0_T_0_0_H___double_1797220241_4652"
FILES = {
    "Do-Nothing": "baseline_donothing_bus118-MOB-v0_test.json",
    "Reconnect": "baseline_reconnect_bus118-MOB-v0_test.json",
    "Greedy-50": "baseline_greedy50_bus118-MOB-v0_test.json",
    "DQN": f"dqn_{RUN}_step_004999990_test.json",
    "DQN + sim": f"dqn_{RUN}_step_004999990_top50_stop0.9_test.json",
}
PAIRS = [("Reconnect", "DQN"), ("Do-Nothing", "DQN"), ("Greedy-50", "DQN"), ("DQN", "DQN + sim"),
         ("Greedy-50", "DQN + sim"), ("Reconnect", "Greedy-50")]


def load(fn):
    d = json.load(open(os.path.join(RES, fn)))
    return d["summary"], {c["chronic"]: c for c in d["per_chronic"]}


def main():
    data = {k: load(v) for k, v in FILES.items()}
    print("method, mean survival, full, mean simulate per step, simulate per action decision")
    for k, (s, pc) in data.items():
        nsim = sum(c.get("n_simulate", 0) for c in pc.values())
        ndec = sum(c.get("n_decisions", 0) for c in pc.values())
        per_dec = nsim / ndec if ndec else float("nan")
        print(f"  {k:12s} {s['mean_survival']:.3f} +/- {s['ci95']:.3f}  full {s['full_completion_rate']:.3f}  "
              f"sim/step {s.get('mean_simulate_per_step', 0):.2f}  sim/decision {per_dec:.1f}")
    rows = []
    for a, b in PAIRS:
        pa, pb = data[a][1], data[b][1]
        names = sorted(set(pa) & set(pb))
        diff = np.array([pb[n]["survival"] - pa[n]["survival"] for n in names])
        m, ci = diff.mean(), 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))
        better, worse = int((diff > 0.01).sum()), int((diff < -0.01).sum())
        rows.append(dict(A=a, B=b, n=len(names), diff=round(m, 4), ci95=round(ci, 4), better=better, worse=worse))
        print(f"{b} - {a}: {m:+.3f} +/- {ci:.3f}  ({better} better / {worse} worse, n={len(names)})")
    with open(os.path.join(RES, "paired_dqn118.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("test learning curve (policy only):")
    for fn in sorted(glob.glob(os.path.join(RES, "curve", f"{RUN}_step_*_test.json"))):
        step = int(re.search(r"step_(\d+)", fn).group(1))
        print(f"  {step / 1e6:5.2f}M  {json.load(open(fn))['summary']['mean_survival']:.3f}")


if __name__ == "__main__":
    main()
