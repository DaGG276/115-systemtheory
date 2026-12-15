"""[Kuan project] 2026-12-15: two IEEE-style figures for final_report.md, same style as ../../plot_results.py.

    fig9_dqn118_test_curve : bus118 DQN (double + reconnect, seed 0): in-training evaluations, test snapshots,
                             final model (policy only and with sequential simulation), baselines
    fig10_cross_grid       : the same pipeline on bus14 / bus36 / bus118: do-nothing, greedy search,
                             DQN policy only and DQN with sequential simulation (95% CI over test scenarios)

Run (rl2grid python, anywhere):  python team/scripts/plot_final_report.py
Reads team/results (bus36, bus118; in-training evaluations of bus118 from team/logs/DQN118_double_s0.log or
team/results/train_eval_DQN118_double_s0.csv) and results/team_eval (bus14, made by
results/team_eval/run_bus14_team_eval.sh). Captions: figures/captions.md.
"""
import glob
import json
import os
import re
import sys

import numpy as np

TEAM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(TEAM)
sys.path.insert(0, ROOT)
import plot_results as pr  # noqa: E402  (IEEE rcParams, COL_W, save, read_log, TEST_COLOR)
import matplotlib.pyplot as plt  # noqa: E402

RES = os.path.join(TEAM, "results")
B14 = os.path.join(ROOT, "results", "team_eval")
RUN118 = "DQN_bus118-MOB-v0_T_0_0_H___double_1797220241_4652"


def load(path):
    d = json.load(open(path))
    return d["summary"], {c["chronic"]: c["survival"] for c in d["per_chronic"]}


def train_evals():
    """In-training evaluations (step, survival %) of the bus118 run. Read from the training log when it exists
    (and saved to results/train_eval_DQN118_double_s0.csv, since logs are not published), else from that CSV."""
    log = pr.Path(TEAM) / "logs" / "DQN118_double_s0.log"
    out = os.path.join(RES, "train_eval_DQN118_double_s0.csv")
    if log.exists():
        evals, _ = pr.read_log(log)
        with open(out, "w") as f:
            f.write("step,survival_pct\n" + "".join(f"{s},{v}\n" for s, v in evals))
        return evals
    rows = [line.split(",") for line in open(out).read().split("\n")[1:] if line]
    return [(int(s), float(v)) for s, v in rows]


def fig_bus118():
    evals = train_evals()
    x = [s / 1e6 for s, _ in evals]
    y = [v for _, v in evals]
    w = 10
    pts = []
    for p in glob.glob(os.path.join(RES, "curve", f"{RUN118}_step_*_test.json")):
        s, _ = load(p)
        pts.append((s["global_step"] / 1e6, 100 * s["mean_survival"]))
    final, _ = load(os.path.join(RES, f"dqn_{RUN118}_step_004999990_test.json"))
    sim, _ = load(os.path.join(RES, f"dqn_{RUN118}_step_004999990_top50_stop0.9_test.json"))
    pts = sorted(pts) + [(final["global_step"] / 1e6, 100 * final["mean_survival"])]
    base = {k: load(os.path.join(RES, f"baseline_{k}_bus118-MOB-v0_test.json"))[0]["mean_survival"]
            for k in ("donothing", "reconnect", "greedy50")}

    fig, ax = plt.subplots(figsize=(pr.COL_W, 2.5))
    ax.plot(x, y, ls="none", marker=".", ms=1.5, color="0.72", label="In-training evaluation (val. scenarios)")
    ax.plot(x[w - 1:], [sum(y[k:k + w]) / w for k in range(len(y) - w + 1)], color="black", lw=0.9,
            label="Moving average (10 evaluations)")
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=pr.TEST_COLOR, lw=0.8, marker="o", ms=2.4, mfc="white",
            mew=0.6, label="Test, snapshots (policy only)")
    ax.plot([pts[-1][0]], [pts[-1][1]], ls="none", marker="*", ms=7, color=pr.TEST_COLOR, mec="black", mew=0.5,
            label="Test, final model (policy only)")
    ax.plot([5.0], [100 * sim["mean_survival"]], ls="none", marker="D", ms=3.5, mfc="white", mec="black", mew=0.7,
            label="Test, final model + sequential simulation")
    for k, ls, c, name in (("greedy50", ":", "0.3", "Greedy (50 actions)"), ("reconnect", "--", "0.5", "Reconnect"),
                           ("donothing", "--", "0.75", "Do-nothing")):
        ax.axhline(100 * base[k], color=c, lw=0.8, ls=ls, label=name)
    ax.axvline(2.5, color="0.8", lw=0.6, zorder=0)
    ax.text(2.55, 1.5, r"$\epsilon$ reaches 0.05", fontsize=6, color="0.4", va="bottom")
    ax.set_xlim(0, 5.15)
    ax.set_ylim(0, 75)
    ax.set_xlabel(r"Training steps ($\times 10^6$)")
    ax.set_ylabel("Survival rate (%)")
    ax.legend(loc="upper left", fontsize=5.5, ncol=2, columnspacing=0.8, handlelength=2.0)
    pr.save(fig, "fig9_dqn118_test_curve")


def pooled_bus36(topk):
    """Per-scenario survival averaged over the 12 bus36 DQN runs (4 variants x 3 seeds)."""
    tag = "_top209_stop0.9" if topk else ""
    files = [f for f in glob.glob(os.path.join(RES, f"dqn_DQN_bus36-MO-v0_T_*_step_004999990{tag}_test.json"))
             if topk or "top209" not in f]
    assert len(files) == 12, files
    per = [load(f)[1] for f in files]
    return {c: float(np.mean([p[c] for p in per])) for c in per[0]}


def fig_cross_grid():
    def vec(path):
        return load(path)[1]

    grids = [
        ("bus14\n(10 test scen.)", [
            vec(os.path.join(B14, "baseline_donothing_bus14_test10.json")),
            vec(os.path.join(B14, "baseline_greedy50_bus14_test10.json")),
            vec(os.path.join(B14, "DQN_R_s0_policy_test10.json")),
            vec(os.path.join(B14, "DQN_R_s0_top50_stop0.9_test10.json"))]),
        ("bus36\n(58 test scen.)", [
            vec(os.path.join(RES, "baseline_donothing_bus36-MO-v0_test.json")),
            vec(os.path.join(RES, "baseline_greedy_asprin208_bus36-MO-v0_test.json")),
            pooled_bus36(False), pooled_bus36(True)]),
        ("bus118\n(167 test scen.)", [
            vec(os.path.join(RES, "baseline_donothing_bus118-MOB-v0_test.json")),
            vec(os.path.join(RES, "baseline_greedy50_bus118-MOB-v0_test.json")),
            vec(os.path.join(RES, f"dqn_{RUN118}_step_004999990_test.json")),
            vec(os.path.join(RES, f"dqn_{RUN118}_step_004999990_top50_stop0.9_test.json"))]),
    ]
    bars = [("Do-nothing", "white", ""), ("Greedy search", pr.BAR_FILL, ""),
            ("DQN, policy only", "white", "////"), ("DQN + sequential simulation", "0.35", "")]
    fig, ax = plt.subplots(figsize=(pr.COL_W, 2.4))
    wdt = 0.2
    for g, (_, vecs) in enumerate(grids):
        for b, ((name, fill, hatch), v) in enumerate(zip(bars, vecs)):
            vals = 100 * np.array(list(v.values()))
            m = vals.mean()
            ci = 1.96 * vals.std(ddof=1) / np.sqrt(len(vals))
            xpos = g + (b - 1.5) * wdt
            ax.bar(xpos, m, width=wdt, color=fill, edgecolor="black", lw=0.6, hatch=hatch,
                   label=name if g == 0 else None)
            ax.errorbar(xpos, m, yerr=ci, color="black", lw=0.6, capsize=1.2, fmt="none")
            ax.text(xpos, min(m + ci, 104) + 1.5, f"{m:.0f}", ha="center", va="bottom", fontsize=5.5)
    ax.set_xticks(range(len(grids)), [g[0] for g in grids])
    ax.tick_params(axis="x", which="both", top=False, bottom=False)
    ax.set_ylim(0, 118)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Test survival rate (%)")
    ax.legend(loc="upper right", fontsize=6, ncol=1, handlelength=1.6)
    pr.save(fig, "fig10_cross_grid")


if __name__ == "__main__":
    plt.rcParams["hatch.linewidth"] = 0.4
    fig_bus118()
    fig_cross_grid()
    print("saved figures/fig9_dqn118_test_curve and fig10_cross_grid")
