"""[Kuan project] IEEE-style figures of the bus36 DQN runs (direction A), same style as ../../plot_results.py.

Run (rl2grid python, anywhere), after paired_dqn36.py:
    python team/scripts/plot_dqn36.py
Reads team/results/curve/*.json, team/results/dqn_*_test.json, team/results/baseline_*.json,
team/results/paired_dqn36.csv and Frank's PPO results in team/frank_results/2026-12-09/; writes
figures/fig6_dqn36_test_curves, fig7_dqn36_final and fig8_dqn36_paired (.png and .pdf).
Every seed found in team/results is used (seeds 0, 1 and 2 since 2026-12-11). Captions: figures/captions.md.
"""
import csv
import glob
import json
import os
import re
import sys

import numpy as np

TEAM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(TEAM)
sys.path.insert(0, ROOT)
import plot_results as pr  # noqa: E402  (IEEE rcParams, COL_W, save)
import matplotlib.pyplot as plt  # noqa: E402

RES = os.path.join(TEAM, "results")
FR = os.path.join(TEAM, "frank_results", "2026-12-09")
VARIANTS = [  # key, label, line style
    ("vanilla", "Vanilla DQN", dict(color="black", marker="o", ls="-", mfc="white")),
    ("double", "Double DQN", dict(color="0.45", marker="s", ls="--", mfc="0.45")),
    ("dueling", "Dueling DQN", dict(color="#b2182b", marker="^", ls="-", mfc="#b2182b")),
    ("per", "Double + dueling + PER", dict(color="#2166ac", marker="D", ls="-.", mfc="white")),
]
# Frank's PPO (reconnect, 208 actions, macro reward, 1M steps, trained with threshold 0.95), three seeds
PPO95 = [("0_0", "1795869322_45222"), ("1_0", "1795964920_22626"), ("2_0", "1796107253_19821")]
PPO_FILE = "ppo_final_final_PPO_bus36-MO-v0_T_{}_H___{}_{}"


def summary(path):
    return json.load(open(path))["summary"]


def runs(variant):
    """{seed: run name} of every finished run of one variant (from the final-model result files)."""
    out = {}
    for p in glob.glob(os.path.join(RES, f"dqn_DQN_bus36-MO-v0_T_*_0_H___{variant}_*_test.json")):
        name = os.path.basename(p)
        if "top209" in name:
            continue
        run = name.removeprefix("dqn_").split("_step_")[0]
        out[int(re.search(r"_T_(\d+)_0_H___", run).group(1))] = run
    return dict(sorted(out.items()))


def final_path(run, topk=False):
    """Official result of the final model: pure policy, or top209 / stop 0.9 (exact file name match)."""
    pat = rf"dqn_{re.escape(run)}_step_\d+{'_top209_stop0\\.9' if topk else ''}_test\.json"
    return [os.path.join(RES, f) for f in os.listdir(RES) if re.fullmatch(pat, f)][0]


def curve(run):
    """{step in millions: survival %}: 19 evenly spaced snapshots + the final model, pure policy."""
    pts = {}
    for p in glob.glob(os.path.join(RES, "curve", f"{run}_step_*_test.json")) + [final_path(run)]:
        s = summary(p)
        pts[round(s["global_step"] / 1e6, 2)] = 100 * s["mean_survival"]
    return pts


BASE = {k: summary(os.path.join(RES, f"baseline_{k}_bus36-MO-v0_test.json")) for k in ("donothing", "reconnect")}
BASE["greedy208"] = summary(os.path.join(RES, "baseline_greedy_asprin208_bus36-MO-v0_test.json"))
# Greedy over all 209 candidates inside the same control flow as the sequential simulation (threshold 0.85)
GREEDY_CF = summary(os.path.join(FR, PPO_FILE.format("0_0", "1795869322_45222", "top209_thr0.85_test.json")))


def seeds_label(n_by_variant):
    seeds = sorted({s for v in n_by_variant.values() for s in v})
    return ", ".join(map(str, seeds))


def fig_curves():
    fig, ax = plt.subplots(figsize=(pr.COL_W, 2.5))
    for v, label, style in VARIANTS:
        curves = [curve(r) for r in runs(v).values()]
        steps = sorted(set.intersection(*[set(c) for c in curves]))
        for c in curves:  # every seed, thin
            ax.plot(steps, [c[s] for s in steps], color=style["color"], ls=style["ls"], lw=0.5, alpha=0.35)
        mean = [np.mean([c[s] for c in curves]) for s in steps]
        ax.plot(steps, mean, label=label, ms=3, lw=0.9, **style)
    ax.axhline(100 * BASE["greedy208"]["mean_survival"], color="0.3", lw=0.8, ls=":", label="Greedy (208 actions)")
    ax.axhline(100 * BASE["reconnect"]["mean_survival"], color="0.5", lw=0.8, ls="--", label="Reconnect")
    ax.axhline(100 * BASE["donothing"]["mean_survival"], color="0.7", lw=0.8, ls="--", label="Do-nothing")
    ax.axvline(2.5, color="0.8", lw=0.6, zorder=0)
    ax.text(2.55, 0.8, r"$\epsilon$ reaches 0.05", fontsize=6, color="0.4", va="bottom")
    ax.set_xlim(0, 5.1)
    ax.set_ylim(0, 33)
    ax.set_xlabel(r"Training steps ($\times 10^6$)")
    ax.set_ylabel("Test survival rate (%)")
    ax.legend(loc="upper left", fontsize=6, ncol=2, columnspacing=1.0, handlelength=2.2)
    pr.save(fig, "fig6_dqn36_test_curves")


def fig_final():
    rows = []
    for v, label, _ in VARIANTS:
        rs = runs(v).values()
        rows.append((label, [100 * summary(final_path(r))["mean_survival"] for r in rs],
                     [100 * summary(final_path(r, topk=True))["mean_survival"] for r in rs]))
    rows.append(("PPO (teammate, 1M steps)",
                 [100 * summary(os.path.join(FR, PPO_FILE.format(t, r, "test.json")))["mean_survival"] for t, r in PPO95],
                 [100 * summary(os.path.join(FR, PPO_FILE.format(t, r, "top209_stop0.9_thr0.85_test.json")))["mean_survival"]
                  for t, r in PPO95]))
    fig, ax = plt.subplots(figsize=(pr.COL_W, 2.5))
    y = list(range(len(rows)))[::-1]
    h = 0.36
    for yi, (label, pure, sim) in zip(y, rows):
        for vals, off, fill, name in ((pure, h / 2, pr.BAR_FILL, "Policy only"),
                                      (sim, -h / 2, "0.35", "Policy + sequential simulation")):
            m = float(np.mean(vals))
            ax.barh(yi + off, m, height=h, color=fill, edgecolor="black", lw=0.6, label=name if yi == y[0] else None)
            ax.plot(vals, [yi + off] * len(vals), ls="none", marker="o", ms=2.2, mfc="white", mec="black", mew=0.5,
                    label="Individual seeds" if (yi == y[0] and off > 0) else None)
            ax.text(max(vals) + 0.9, yi + off, f"{m:.1f}", va="center", fontsize=6)
    for val, ls, name, dy in [(BASE["reconnect"]["mean_survival"], "--", "Reconnect", 0),
                              (BASE["greedy208"]["mean_survival"], ":", "Greedy (208)", 0),
                              (GREEDY_CF["mean_survival"], "-.", "Greedy, same flow", 0)]:
        ax.axvline(100 * val, color="0.4", lw=0.8, ls=ls)
        ax.text(100 * val + 0.4, y[0] + 0.62 + dy, name, fontsize=6, color="0.3", ha="left", va="bottom")
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", which="both", left=False, right=False)
    ax.set_xlim(0, 60)
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.set_xlabel("Test survival rate (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=6, handlelength=1.5,
              columnspacing=0.8)
    pr.save(fig, "fig7_dqn36_final")


def fig_paired():
    """Forest plot of paired differences (B - A) on the 58 test scenarios, from paired_dqn36.csv."""
    rows = list(csv.DictReader(open(os.path.join(RES, "paired_dqn36.csv"))))

    def pick(mode, a, b):
        return next(r for r in rows if r["mode"] == mode and r["A"] == a and r["B"] == b)

    fam, fam_s = "DQN (4 variants pooled)", "DQN (4 variants pooled) + sim"
    items = [("Between variants, policy only", None)]
    for a, b, name in (("vanilla", "double", "Double $-$ vanilla"), ("double", "dueling", "Dueling $-$ double"),
                       ("dueling", "per", "PER $-$ dueling")):
        items.append((name, pick("pure", f"DQN {a}", f"DQN {b}")))
    items.append(("Between variants, with simulation", None))
    for a, b, name in (("vanilla", "double", "Double $-$ vanilla"), ("double", "dueling", "Dueling $-$ double"),
                       ("dueling", "per", "PER $-$ dueling")):
        items.append((name, pick("sim", f"DQN {a} + sim", f"DQN {b} + sim")))
    items.append(("DQN (all variants) vs. references", None))
    items.append(("DQN $-$ Greedy (208)", pick("pure", "Greedy-208 (baselines.py, 0.95)", fam)))
    items.append(("DQN $-$ PPO", pick("pure", "PPO macro, 0.95-trained, pure (acts at 0.95)", fam)))
    items.append(("DQN + sim. $-$ Greedy, same flow", pick("sim", "Greedy-208, same control flow (0.85)", fam_s)))
    items.append(("DQN + sim. $-$ PPO + sim.", pick("sim", "PPO macro, 0.95-trained + sim (0.85)", fam_s)))

    fig, ax = plt.subplots(figsize=(pr.COL_W, 3.0))
    n = len(items)
    labels = []
    for i, (name, r) in enumerate(items):
        y = n - 1 - i
        if r is None:
            labels.append(name)
            if i:
                ax.axhline(y + 0.5, color="0.85", lw=0.5)
            continue
        labels.append(name)
        d, ci = 100 * float(r["diff_B_minus_A"]), 100 * float(r["ci95"])
        ax.errorbar(d, y, xerr=ci, fmt="s", ms=3, color="black", mfc="black", lw=0.8, capsize=1.5)
        per_seed = [100 * float(x) for x in r["per_seed_diff"].split()] if r["per_seed_diff"] else []
        if len(per_seed) > 1:
            ax.plot(per_seed, [y - 0.22] * len(per_seed), ls="none", marker="o", ms=2, mfc="white", mec="0.3",
                    mew=0.5)
        ax.text(16.5, y, f"{r['better']}/{r['worse']}", va="center", ha="right", fontsize=6, color="0.3")
    ax.text(16.5, n - 1, "better/worse", va="center", ha="right", fontsize=6, color="0.3")
    ax.axvline(0, color="0.4", lw=0.7, ls="--")
    ax.set_yticks(range(n)[::-1], labels)
    for tick, (_, r) in zip(ax.get_yticklabels(), items):
        if r is None:
            tick.set_fontstyle("italic")
    ax.tick_params(axis="y", which="both", left=False, right=False)
    ax.set_ylim(-0.7, n - 0.4)
    ax.set_xlim(-13, 17)
    ax.set_xlabel("Difference in test survival rate (percentage points)")
    pr.save(fig, "fig8_dqn36_paired")


if __name__ == "__main__":
    fig_curves()
    fig_final()
    fig_paired()
    print("saved figures/fig6_dqn36_test_curves, fig7_dqn36_final and fig8_dqn36_paired")
