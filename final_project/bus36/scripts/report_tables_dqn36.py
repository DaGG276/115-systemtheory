"""[Kuan project] Markdown tables for team/report_dqn36.md (Kuan 2026-12-09). Prints to stdout; paste into the report.

Run (in team/scripts, after paired_dqn36.py):  python report_tables_dqn36.py
Uses every seed found in ../results (seed 2 shows as 〔待補〕 until its results exist).
"""
import csv
import glob
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TEAM = os.path.dirname(HERE)
RES = os.path.join(TEAM, "results")
FR = os.path.join(TEAM, "frank_results", "2026-12-09")
VARIANTS = [("vanilla", "vanilla"), ("double", "double"), ("dueling", "dueling"), ("per", "per（double + dueling + PER）")]
SEEDS = [0, 1, 2]
PPO = "ppo_final_final_PPO_bus36-MO-v0_T_{}_H___{}_{}"
PPO95 = [("0_0", "1795869322_45222"), ("1_0", "1795964920_22626"), ("2_0", "1796107253_19821")]
PPO85 = ("0_0", "1796005339_37312")


def load(p):
    return json.load(open(p))


def runs(variant):
    out = {}
    for p in glob.glob(os.path.join(RES, f"dqn_DQN_bus36-MO-v0_T_*_0_H___{variant}_*_test.json")):
        if "top209" in p:
            continue
        run = os.path.basename(p).removeprefix("dqn_").split("_step_")[0]
        out[int(re.search(r"_T_(\d+)_0_H___", run).group(1))] = p
    return out


def sim_path(p):
    q = p.replace("_test.json", "_top209_stop0.9_test.json")
    return q if os.path.exists(q) else None


def cost(paths):
    sims = steps = dec = 0
    for p in paths:
        for r in load(p)["per_chronic"]:
            sims += r["n_simulate"]
            steps += r["steps"]
            dec += r.get("n_decisions", 0)
    return sims / steps, (sims / dec if dec else float("nan"))


def curve(final):
    run = os.path.basename(final).removeprefix("dqn_").split("_step_")[0]
    pts = {}
    for c in glob.glob(os.path.join(RES, "curve", f"{run}_step_*_test.json")):
        s = load(c)["summary"]
        pts[s["global_step"]] = s["mean_survival"]
    s = load(final)["summary"]
    pts[s["global_step"]] = s["mean_survival"]
    return pts


def fmt_seeds(vals):
    return " / ".join(f"{vals[s]:.3f}" if s in vals else "〔待補〕" for s in SEEDS)


def main():
    all_pure, all_sim, all_pure_p, all_sim_p = [], [], [], []
    print("| 變體 | 只靠模型（種子 0 / 1 / 2） | 平均 | 依序模擬（種子 0 / 1 / 2） | 平均 | 每步模擬 | 每次出手模擬 |")
    print("|---|---|---|---|---|---|---|")
    for v, label in VARIANTS:
        rs = runs(v)
        pure = {s: load(p)["summary"]["mean_survival"] for s, p in rs.items()}
        simp = {s: sim_path(p) for s, p in rs.items() if sim_path(p)}
        sim = {s: load(p)["summary"]["mean_survival"] for s, p in simp.items()}
        per_step, per_dec = cost(simp.values())
        all_pure += pure.values()
        all_sim += sim.values()
        all_pure_p += rs.values()
        all_sim_p += simp.values()
        print(f"| {label} | {fmt_seeds(pure)} | **{np.mean(list(pure.values())):.3f}** | {fmt_seeds(sim)} | "
              f"**{np.mean(list(sim.values())):.3f}** | {per_step:.2f} | {per_dec:.1f} |")
    per_step, per_dec = cost(all_sim_p)
    print(f"| 4 個變體合併 | {min(all_pure):.3f}–{max(all_pure):.3f} | **{np.mean(all_pure):.3f}** | "
          f"{min(all_sim):.3f}–{max(all_sim):.3f} | **{np.mean(all_sim):.3f}** | {per_step:.2f} | {per_dec:.1f} |")
    print()

    # curve milestones over every run
    curves = [curve(p) for v, _ in VARIANTS for p in runs(v).values()]
    print("curve milestones (mean over all runs, min-max):")
    for step in (1_000_000, 2_000_000, 2_500_000, 3_000_000, 4_000_000):
        vals = [c[step] for c in curves if step in c]
        print(f"  {step/1e6:.1f}M: mean {np.mean(vals):.3f}  range {min(vals):.3f}-{max(vals):.3f}  n={len(vals)}")
    vals = [c[max(c)] for c in curves]
    print(f"  final: mean {np.mean(vals):.3f}")
    for v, _ in VARIANTS:
        for s, p in sorted(runs(v).items()):
            c = curve(p)
            ks = sorted(c)
            first = lambda th: next((k / 1e6 for k in ks if c[k] >= th), None)  # noqa: E731
            best = max(ks, key=lambda k: c[k])
            print(f"  {v} s{s}: 1M {c.get(1_000_000, float('nan')):.3f}  >= reconnect(0.100) at {first(0.100)}M  "
                  f">= greedy(0.202) at {first(0.202)}M  best {c[best]:.3f} at {best/1e6:.2f}M  "
                  f"mean<=2.5M {np.mean([c[k] for k in ks if k <= 2_500_000]):.3f}  "
                  f"mean>2.5M {np.mean([c[k] for k in ks if k > 2_500_000]):.3f}")
    print()

    # comparison tables
    def ref(path):
        d = load(path)
        return d["summary"]["mean_survival"], cost([path])

    one_m = [c[1_000_000] for c in curves if 1_000_000 in c]
    n_runs = len(all_pure_p)
    ppo95_pure = [load(os.path.join(FR, PPO.format(t, r, "test.json")))["summary"]["mean_survival"] for t, r in PPO95]
    ppo85_pure = load(os.path.join(FR, PPO.format(*PPO85, "test.json")))["summary"]["mean_survival"]
    g = ref(os.path.join(RES, "baseline_greedy_asprin208_bus36-MO-v0_test.json"))
    print("| 方法 | 訓練步數 | 種子 | 存活率 | 每步模擬 |")
    print("|---|---|---|---|---|")
    print(f"| Do-Nothing | — | — | {load(os.path.join(RES, 'baseline_donothing_bus36-MO-v0_test.json'))['summary']['mean_survival']:.3f} | 0 |")
    print(f"| Reconnect | — | — | {load(os.path.join(RES, 'baseline_reconnect_bus36-MO-v0_test.json'))['summary']['mean_survival']:.3f} | 0 |")
    print(f"| Greedy-208（每次全部模擬，門檻 0.95） | — | — | {g[0]:.3f} | {g[1][0]:.2f} |")
    print(f"| PPO（Frank，用 0.95 訓練，出手門檻 0.95） | 100 萬 | 3 | {np.mean(ppo95_pure):.3f}"
          f"（{' / '.join(f'{x:.3f}' for x in ppo95_pure)}） | 0 |")
    print(f"| PPO（Frank，用 0.85 訓練） | 100 萬 | 1 | {ppo85_pure:.3f} | 0 |")
    print(f"| DQN 第 100 萬步的快照（ε 約 0.62） | 100 萬 | {len(one_m)} 個訓練 | {np.mean(one_m):.3f}"
          f"（{min(one_m):.3f}–{max(one_m):.3f}） | 0 |")
    print(f"| **DQN 最終模型**（4 個變體合併） | 500 萬 | {n_runs} 個訓練 | **{np.mean(all_pure):.3f}**"
          f"（{min(all_pure):.3f}–{max(all_pure):.3f}） | 0 |")
    print()
    print("| 方法（「先試哪個」由誰決定） | 種子 | 存活率 | 每步模擬 | 每次出手模擬 |")
    print("|---|---|---|---|---|")
    for label, path in (("MILP（DC 潮流最佳化選接法）", os.path.join(FR, "baseline_milp_v3_thr0.85_bus36-MO-v0_test.json")),
                        ("Greedy-100（清單前 100 個全部模擬，挑最低）",
                         os.path.join(FR, PPO.format(*PPO95[0], "top101_thr0.85_listorder_test.json"))),
                        ("Greedy-208（208 個全部模擬，挑最低）",
                         os.path.join(FR, PPO.format(*PPO95[0], "top209_thr0.85_test.json")))):
        s, (ps, pd) = ref(path)
        print(f"| {label} | — | {s:.3f} | {ps:.2f} | {pd:.1f} |")
    p85 = os.path.join(FR, PPO.format(*PPO85, "top209_stop0.9_thr0.85_test.json"))
    s, (ps, pd) = ref(p85)
    print(f"| PPO 排序（用 0.85 訓練） | 1 | {s:.3f} | {ps:.2f} | {pd:.1f} |")
    p95 = [os.path.join(FR, PPO.format(t, r, "top209_stop0.9_thr0.85_test.json")) for t, r in PPO95]
    v95 = [load(p)["summary"]["mean_survival"] for p in p95]
    ps, pd = cost(p95)
    print(f"| PPO 排序（用 0.95 訓練，Frank 的主系統） | 3 | {np.mean(v95):.3f}（{' / '.join(f'{x:.3f}' for x in v95)}） | "
          f"{ps:.2f} | {pd:.1f} |")
    ps, pd = cost(all_sim_p)
    print(f"| **DQN 的 Q 值排序**（4 個變體合併） | {n_runs} 個訓練 | **{np.mean(all_sim):.3f}**"
          f"（{min(all_sim):.3f}–{max(all_sim):.3f}） | {ps:.2f} | {pd:.1f} |")
    print()

    # decision share
    dec = sum(r["n_decisions"] for p in all_sim_p for r in load(p)["per_chronic"])
    steps = sum(r["steps"] for p in all_sim_p for r in load(p)["per_chronic"])
    print(f"agent decisions / grid steps (with simulation): {dec/steps:.3f}")
    full = [load(p)["summary"]["full_completion_rate"] for p in all_sim_p]
    fullp = [load(p)["summary"]["full_completion_rate"] for p in all_pure_p]
    print(f"full completion: pure {np.mean(fullp):.3f}, sim {np.mean(full):.3f}")
    ppo_s = [load(os.path.join(FR, PPO.format(t, r, "top209_stop0.9_thr0.85_test.json"))) for t, r in PPO95]
    print("PPO95 sim full:", [round(d["summary"]["full_completion_rate"], 3) for d in ppo_s])


if __name__ == "__main__":
    main()
