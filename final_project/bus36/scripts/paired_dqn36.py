"""[Kuan project] Paired comparisons for the bus36 DQN runs (Kuan 2026-12-09, for the team report).

Same method as Frank's scripts/compare_results.py: chronic-by-chronic differences on the 58 test scenarios,
mean +- 1.96 * SD / sqrt(n), "better" / "worse" = difference > 0.01 / < -0.01.

With several seeds:
  * main number: per-chronic survival averaged over the available seeds of each method, then paired
    (the CI reflects the scenarios, not the seed-to-seed spread);
  * per-seed differences are listed as well (seed k against seed k, or against the single run of a method that
    has one), to show whether the sign holds for every seed.

Inputs: our final-model results ../results/dqn_DQN_bus36-MO-v0_T_<seed>_0_H___<variant>_*_test.json,
our baselines ../results/baseline_*.json, Frank's results ../frank_results/2026-12-09/ (see SOURCE.txt there).
Outputs: ../results/paired_dqn36.csv and ../results/paired_dqn36.md
Run (in team/scripts):  python paired_dqn36.py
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
VARIANTS = ["vanilla", "double", "dueling", "per"]
PPO = "ppo_final_final_PPO_bus36-MO-v0_T_{}_H___{}_{}"
PPO95 = [("0_0", "1795869322_45222"), ("1_0", "1795964920_22626"), ("2_0", "1796107253_19821")]  # macro, 0.95-trained


def load(path):
    d = json.load(open(path))
    return {r["chronic"]: r for r in d["per_chronic"]}, d["summary"]


def dqn_files(variant, sim):
    """{seed: path} of the final-model results of one variant."""
    out = {}
    for p in glob.glob(os.path.join(RES, f"dqn_DQN_bus36-MO-v0_T_*_0_H___{variant}_*_test.json")):
        name = os.path.basename(p)
        if ("top209_stop0.9" in name) != sim:
            continue
        seed = int(re.search(r"_T_(\d+)_0_H___", name).group(1))
        out[seed] = p
    return dict(sorted(out.items()))


def method(label, files):
    """files: {seed: path}. Returns dict with per-seed per-chronic survival."""
    runs = {s: load(p) for s, p in files.items()}
    return {"label": label, "runs": runs}


def surv(m, seed=None):
    seeds = [seed] if seed is not None else list(m["runs"])
    chronics = sorted(set.intersection(*[set(m["runs"][s][0]) for s in seeds]))
    return {c: float(np.mean([m["runs"][s][0][c]["survival"] for s in seeds])) for c in chronics}


def paired(a, b):
    common = sorted(set(a) & set(b))
    d = np.array([b[c] - a[c] for c in common])
    ci = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), ci, int((d > 0.01).sum()), int((d < -0.01).sum()), len(d)


def compare(group, mode, A, B):
    """B - A."""
    mean_a, mean_b = np.mean(list(surv(A).values())), np.mean(list(surv(B).values()))
    diff, ci, better, worse, n = paired(surv(A), surv(B))
    per_seed = []
    sa, sb = list(A["runs"]), list(B["runs"])
    if len(sa) > 1 and len(sb) > 1:
        pairs = [(s, s) for s in sa if s in sb]
    elif len(sa) == 1:
        pairs = [(sa[0], s) for s in sb]
    else:
        pairs = [(s, sb[0]) for s in sa]
    for x, y in pairs:
        per_seed.append(paired(surv(A, x), surv(B, y))[0])
    return {"group": group, "mode": mode, "A": A["label"], "B": B["label"],
            "seeds_A": " ".join(map(str, sa)), "seeds_B": " ".join(map(str, sb)),
            "mean_A": round(mean_a, 4), "mean_B": round(mean_b, 4), "diff_B_minus_A": round(diff, 4),
            "ci95": round(ci, 4), "better": better, "worse": worse, "n": n,
            "per_seed_diff": " ".join(f"{x:+.3f}" for x in per_seed)}


def cost(m):
    """mean survival, simulate() calls per grid step and per agent decision, decisions per scenario."""
    sims = steps = dec = 0
    for _, (pc, _) in m["runs"].items():
        for r in pc.values():
            sims += r.get("n_simulate", 0)
            steps += r["steps"]
            dec += r.get("n_decisions", 0)
    n_runs = len(m["runs"])
    return {"method": m["label"], "seeds": n_runs, "survival": round(float(np.mean(list(surv(m).values()))), 4),
            "sim_per_step": round(sims / steps, 2), "sim_per_decision": round(sims / dec, 1) if dec else "",
            "decisions_per_scenario": round(dec / n_runs / 58, 1) if dec else ""}


def main():
    pure = {v: method(f"DQN {v}", dqn_files(v, sim=False)) for v in VARIANTS}
    sim = {v: method(f"DQN {v} + sim", dqn_files(v, sim=True)) for v in VARIANTS}
    # DQN family: every variant and seed pooled (the variants are not distinguishable, see the first table)
    fam_pure = {"label": "DQN (4 variants pooled)",
                "runs": {f"{v}{s}": r for v in VARIANTS for s, r in pure[v]["runs"].items()}}
    fam_sim = {"label": "DQN (4 variants pooled) + sim",
               "runs": {f"{v}{s}": r for v in VARIANTS for s, r in sim[v]["runs"].items()}}

    f = lambda name: os.path.join(FR, name)  # noqa: E731
    ref = {
        "donothing": method("Do-nothing", {0: os.path.join(RES, "baseline_donothing_bus36-MO-v0_test.json")}),
        "reconnect": method("Reconnect", {0: os.path.join(RES, "baseline_reconnect_bus36-MO-v0_test.json")}),
        "greedy_bl": method("Greedy-208 (baselines.py, 0.95)",
                            {0: os.path.join(RES, "baseline_greedy_asprin208_bus36-MO-v0_test.json")}),
        "greedy_cf": method("Greedy-208, same control flow (0.85)",
                            # simulate all 209 and take the lowest max rho: the PPO order plays no role
                            {0: f(PPO.format("0_0", "1795869322_45222", "top209_thr0.85_test.json"))}),
        "greedy100": method("Greedy-100, same control flow (0.85)",
                            {0: f(PPO.format("0_0", "1795869322_45222", "top101_thr0.85_listorder_test.json"))}),
        "milp": method("MILP (0.85)", {0: f("baseline_milp_v3_thr0.85_bus36-MO-v0_test.json")}),
        "ppo95_pure": method("PPO macro, 0.95-trained, pure (acts at 0.95)",
                             {i: f(PPO.format(t, r, "test.json")) for i, (t, r) in enumerate(PPO95)}),
        "ppo95_sim": method("PPO macro, 0.95-trained + sim (0.85)",
                            {i: f(PPO.format(t, r, "top209_stop0.9_thr0.85_test.json")) for i, (t, r) in enumerate(PPO95)}),
        "ppo85_pure": method("PPO macro, 0.85-trained, pure",
                             {0: f(PPO.format("0_0", "1796005339_37312", "test.json"))}),
        "ppo85_sim": method("PPO macro, 0.85-trained + sim",
                            {0: f(PPO.format("0_0", "1796005339_37312", "top209_stop0.9_thr0.85_test.json"))}),
    }

    rows = []
    # 1. what each DQN component adds
    for mode, M in (("pure", pure), ("sim", sim)):
        rows.append(compare("component", mode, M["vanilla"], M["double"]))
        rows.append(compare("component", mode, M["double"], M["dueling"]))
        rows.append(compare("component", mode, M["dueling"], M["per"]))
        rows.append(compare("component", mode, M["vanilla"], M["per"]))
    # 2. what the simulation adds
    for v in VARIANTS:
        rows.append(compare("simulation", "sim - pure", pure[v], sim[v]))
    rows.append(compare("simulation", "sim - pure", fam_pure, fam_sim))
    # 3. DQN against the references
    for key in ("reconnect", "greedy_bl", "ppo85_pure", "ppo95_pure"):
        for v in VARIANTS:
            rows.append(compare("vs reference", "pure", ref[key], pure[v]))
        rows.append(compare("vs reference", "pure", ref[key], fam_pure))
    for key in ("greedy_cf", "milp", "ppo85_sim", "ppo95_sim"):
        for v in VARIANTS:
            rows.append(compare("vs reference", "sim", ref[key], sim[v]))
        rows.append(compare("vs reference", "sim", ref[key], fam_sim))

    out = os.path.join(RES, "paired_dqn36.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    costs = [cost(m) for m in [*pure.values(), *sim.values(), ref["greedy_cf"], ref["greedy100"], ref["milp"],
                               ref["ppo95_sim"], ref["ppo85_sim"]]]
    lines = ["# bus36 DQN paired comparisons (generated by team/scripts/paired_dqn36.py)", "",
             "B - A on the 58 test scenarios: mean of per-scenario differences +- 95% CI (better / worse scenarios).",
             "Multi-seed methods: per-scenario survival averaged over seeds first; per-seed differences in the last column.", ""]
    for group in ("component", "simulation", "vs reference"):
        lines += [f"## {group}", "", "| mode | A | B | mean A | mean B | B - A | better / worse | per seed |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            if r["group"] == group:
                lines.append(f"| {r['mode']} | {r['A']} (seeds {r['seeds_A']}) | {r['B']} (seeds {r['seeds_B']}) | "
                             f"{r['mean_A']:.3f} | {r['mean_B']:.3f} | {r['diff_B_minus_A']:+.3f} +- {r['ci95']:.3f} | "
                             f"{r['better']} / {r['worse']} | {r['per_seed_diff']} |")
        lines.append("")
    lines += ["## computation", "", "| method | seeds | survival | simulate() per grid step | per agent decision | "
              "decisions per scenario |", "|---|---|---|---|---|---|"]
    for c in costs:
        lines.append(f"| {c['method']} | {c['seeds']} | {c['survival']:.3f} | {c['sim_per_step']} | "
                     f"{c['sim_per_decision']} | {c['decisions_per_scenario']} |")
    with open(os.path.join(RES, "paired_dqn36.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
