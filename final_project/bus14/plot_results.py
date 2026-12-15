"""把目前的實驗結果畫成 IEEE 期刊格式的圖，存到 figures/ 資料夾。

執行方式（在 grid2op_project 資料夾裡）：
    python plot_results.py

之後每跑完一個新的訓練，把它的 log 加到下面的 RUNS 清單，再執行一次就會更新圖。

格式（IEEE）：
- 單欄寬 3.5 吋，Times 系字型（Liberation Serif，字寬與 Times New Roman 相同），8 pt
- 圖上不放標題；圖說（caption）寫在 figures/captions.md，放到報告的圖下方
- 同時輸出 PNG（300 dpi，放簡報）和 PDF（向量圖，字型內嵌，放報告）
"""

import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 不開視窗，直接存檔
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "RL2Grid" / "logs"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

MAX_STEPS = 8064  # 一個情境的總步數（每步 5 分鐘，共 28 天）

# ---- 要畫的訓練紀錄 -------------------------------------------------------
RUNS = [
    {"log": "tests/smoke_ppo_4env.log", "label": "PPO (vanilla)", "style": "vanilla"},
    {"log": "tests/smoke_ppo_idle.log", "label": "PPO + idle", "style": "idle"},
]

# 黑白列印也分得出來：不同記號 + 不同填色
STYLES = {
    "vanilla": dict(color="black", marker="o", ls="-", mfc="white"),
    "idle": dict(color="#b2182b", marker="s", ls="-", mfc="#b2182b"),
}
BAR_FILL = "#bdbdbd"

COL_W = 3.5    # IEEE 單欄寬度（吋）
DBL_W = 7.16   # IEEE 雙欄寬度（吋），放 3x3 子圖用

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Nimbus Roman", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "black",
    "axes.grid": False,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": True,
    "legend.fancybox": False,
    "legend.edgecolor": "black",
    "legend.framealpha": 1.0,
    "patch.linewidth": 0.5,
    "lines.linewidth": 1.0,
    "lines.markersize": 4,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,  # PDF 內嵌 TrueType 字型（IEEE 投稿要求不能用 Type 3）
    "ps.fonttype": 42,
})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{name}.{ext}")
    plt.close(fig)


def read_log(path):
    """從 RL2Grid 的 log 讀出每次評估的 (步數, 存活率%) 和最後的 SPS。"""
    evals, sps = [], None
    for line in path.read_text(errors="ignore").splitlines():
        m = re.search(r"Eval at step (\d+), survival=([\d.]+)%", line)
        if m:
            evals.append((int(m.group(1)), float(m.group(2))))
        m = re.match(r"SPS=(\d+)", line)
        if m:
            sps = int(m.group(1))
    return evals, sps


def read_baseline():
    with open(ROOT / "do_nothing_baseline.csv") as f:
        rows = list(csv.DictReader(f))
    return [(r["scenario"], int(r["steps_survived"])) for r in rows]


# =============================================================================
# Fig. 1：do-nothing 基準線，每個情境撐了多久
# =============================================================================
def fig_baseline(base):
    names = [s for s, _ in base]
    surv = [n / MAX_STEPS * 100 for _, n in base]
    mean = sum(surv) / len(surv)

    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    ax.bar(names, surv, width=0.6, color=BAR_FILL, edgecolor="black")
    ax.axhline(mean, color="black", lw=0.8, ls="--", label=f"Mean ({mean:.1f}%)")

    for i, (_, n) in enumerate(base):
        if n < 50:  # 柱子太矮看不到時，標出步數
            ax.text(i, surv[i] + 0.8, f"{n} steps", ha="center", va="bottom", fontsize=6.5)

    ax.set_ylim(0, 45)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylabel("Survival rate (%)")
    ax.set_xlabel("Test scenario")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    ax.legend(loc="upper right")
    save(fig, "fig1_do_nothing_baseline")
    return mean


# =============================================================================
# Fig. 2：訓練中的評估存活率（目前只有冒煙測試）
# =============================================================================
def fig_survival(runs, base_mean):
    all_x = [s for r in runs for s, _ in r["evals"]]
    scale, unit = (1e6, 6) if max(all_x) >= 1e5 else (1e3, 3)

    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    for r in runs:
        xs = [s / scale for s, _ in r["evals"]]
        ys = [v for _, v in r["evals"]]
        ax.plot(xs, ys, label=r["label"], **STYLES[r["style"]])

    ax.axhline(base_mean, color="0.4", lw=0.8, ls=":", label="Do-nothing")

    ax.set_xlim(0, max(all_x) / scale * 1.1)
    ax.set_ylim(0, 25)
    ax.set_xlabel(rf"Training steps ($\times 10^{unit}$)")
    ax.set_ylabel("Evaluation survival rate (%)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.legend(loc="upper left")
    save(fig, "fig2_training_survival")


# =============================================================================
# Fig. 3：跑 100 萬步要多久
# =============================================================================
def fig_time(runs):
    labels = [r["label"] for r in runs]
    hours = [1_000_000 / r["sps"] / 3600 for r in runs]

    fig, ax = plt.subplots(figsize=(COL_W, 1.3))
    y = list(range(len(runs)))[::-1]
    ax.barh(y, hours, height=0.5, color=BAR_FILL, edgecolor="black")
    for yi, h in zip(y, hours):
        ax.text(h + 0.5, yi, f"{h:.1f} h", va="center", fontsize=7)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", which="both", left=False, right=False)
    ax.set_xlim(0, 32)
    ax.set_ylim(-0.6, len(runs) - 0.4)
    ax.set_xlabel(r"Wall-clock time for $10^6$ training steps (h)")
    save(fig, "fig3_training_time")


# =============================================================================
# Fig. 4：正式訓練（復刻論文設定）的學習曲線，3x3 子圖（列 = 演算法，行 = 原版／idle／recovery）
# Fig. 5：9 個設定的最終模型在測試情境上的成績（長條圖），並標出論文表 2 的數字
# =============================================================================
# paper: RL2Grid Table 2, bus14 (survival rate at the end of training, %)
# window: moving-average window in number of evaluations (one evaluation every 50,000 steps)
# test: file prefix of the test-scenario results written by make_test_curve.py (fixed scenarios 0000-0009):
#   results/<prefix>*M.csv        = official result (final model, one file per run) -> star
#   results/curve/<prefix>*M.csv  = evenly spaced snapshots                        -> line to the star
ALGS = ["PPO", "DQN", "SAC"]
VARIANTS = {"V": "vanilla", "I": "idle", "R": "recovery"}
PAPER = {("PPO", "V"): 74, ("PPO", "I"): 99, ("PPO", "R"): 97,
         ("DQN", "V"): 7, ("DQN", "I"): 86, ("DQN", "R"): 74,
         ("SAC", "V"): 17, ("SAC", "I"): 56, ("SAC", "R"): 16}
WINDOW = {("PPO", "V"): 40, ("PPO", "I"): 10, ("PPO", "R"): 10}   # others: 5 evaluations
FORMAL = [
    {"log": f"{a}_{v}_s0.log", "alg": a, "variant": v,
     "label": f"{a}, {VARIANTS[v]}" if v == "V" else f"{a} + {VARIANTS[v]}",
     "paper": PAPER[(a, v)], "window": WINDOW.get((a, v), 5), "test": f"{a}_{v}_s0_step"}
    for a in ALGS for v in VARIANTS
]
RESULTS_DIR = ROOT / "results"
TEST_COLOR = "#2166ac"   # test-scenario results (blue), distinct from the training curves
VARIANT_FILL = {"V": "white", "I": "#bdbdbd", "R": "#636363"}


def read_test_points(prefix, folder=RESULTS_DIR):
    """(steps in millions, mean survival %) from <folder>/<prefix><steps>M.csv files."""
    pts = []
    for p in sorted(folder.glob(f"{prefix}*M.csv")):
        m = re.search(r"step([\d.]+)M", p.name)
        with open(p) as f:
            vals = [float(r["survival_rate"]) for r in csv.DictReader(f)]
        pts.append((float(m.group(1)), 100 * sum(vals) / len(vals)))
    return sorted(pts)


def fig_learning_curves(base_mean):
    """3x3 grid: rows = algorithms, columns = vanilla / idle / recovery."""
    fig, axes = plt.subplots(len(ALGS), len(VARIANTS), figsize=(DBL_W, 5.6), squeeze=False)
    handles = None
    for r in FORMAL:
        i, j = ALGS.index(r["alg"]), list(VARIANTS).index(r["variant"])
        ax = axes[i, j]
        ax.set_title(f"({chr(97 + 3 * i + j)}) {r['label']}", loc="left", fontsize=8, pad=3)
        ax.set_ylim(0, 105)
        if j == 0:
            ax.set_ylabel("Survival rate (%)")
        if i == len(ALGS) - 1:
            ax.set_xlabel(r"Training steps ($\times 10^6$)")
        if not (LOG_DIR / r["log"]).exists():
            continue
        evals, _ = read_log(LOG_DIR / r["log"])
        x = [s / 1e6 for s, _ in evals]
        y = [v for _, v in evals]
        w = min(r["window"], len(y))
        ax.plot(x, y, ls="none", marker=".", ms=1.2, color="0.72",
                label="In-training evaluation (3 random training scenarios)")
        if w > 1:
            y_ma = [sum(y[k:k + w]) / w for k in range(len(y) - w + 1)]
            ax.plot(x[w - 1:], y_ma, color="black", lw=0.9, label="Moving average of in-training evaluations")
        ax.axhline(r["paper"], color="0.25", lw=0.8, ls=":", label="RL2Grid paper (Table 2)")
        ax.axhline(base_mean, color="0.5", lw=0.8, ls="--", label="Do-nothing (test scenarios)")
        final = read_test_points(r["test"])                      # official result: final model
        curve = read_test_points(r["test"], RESULTS_DIR / "curve") + final[-1:]
        if len(curve) > 1:
            ax.plot([p[0] for p in curve], [p[1] for p in curve], color=TEST_COLOR, lw=0.8, marker="o",
                    ms=2.2, mfc="white", mew=0.6, label="Test scenarios 0000-0009, snapshots")
        if final:
            ax.plot([final[-1][0]], [final[-1][1]], ls="none", marker="*", ms=7, color=TEST_COLOR,
                    mec="black", mew=0.5, label="Test scenarios 0000-0009, final model")
        ax.set_xlim(0, max(x + [p[0] for p in curve]) * 1.03)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        if handles is None and final and len(curve) > 1:
            handles = ax.get_legend_handles_labels()
    if handles:
        fig.legend(*handles, loc="lower center", ncol=3, fontsize=6.5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(h_pad=0.8, w_pad=0.6, rect=(0, 0.07, 1, 1))
    save(fig, "fig4_learning_curves")


def summary_rows():
    """One row per formal run: test result of the final model, in-training evaluation, paper value."""
    rows = []
    for r in FORMAL:
        final = sorted(RESULTS_DIR.glob(f"{r['test']}*M.csv"))
        if not (LOG_DIR / r["log"]).exists() or not final:
            continue
        with open(final[-1]) as f:
            sc = list(csv.DictReader(f))
        evals, _ = read_log(LOG_DIR / r["log"])
        last10 = [v for _, v in evals[-10:]]
        rows.append({
            "run": r["test"].removesuffix("_step"), "alg": r["alg"], "variant": r["variant"],
            "steps_M": float(re.search(r"step([\d.]+)M", final[-1].name).group(1)),
            "test_survival_pct": round(100 * sum(float(s["survival_rate"]) for s in sc) / len(sc), 1),
            "test_scenarios_full": sum(int(s["steps_survived"]) == MAX_STEPS for s in sc),
            "train_eval_last10_pct": round(sum(last10) / len(last10), 1),
            "paper_pct": r["paper"],
        })
    return rows


def fig_final_summary(rows, base_mean):
    """Grouped bars: final model on the test scenarios; diamonds: RL2Grid Table 2."""
    if not rows:
        return
    by_key = {(r["alg"], r["variant"]): r for r in rows}
    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    width = 0.26
    for j, v in enumerate(VARIANTS):
        for i, a in enumerate(ALGS):
            xc = i + (j - 1) * width
            r = by_key.get((a, v))
            if r:
                ax.bar(xc, r["test_survival_pct"], width=width, color=VARIANT_FILL[v], edgecolor="black",
                       lw=0.5, zorder=2, label=f"Ours, {VARIANTS[v]}" if i == 0 else None)
            ax.plot(xc, PAPER[(a, v)], ls="none", marker="D", ms=3.2, color="black", mfc="white", mew=0.7,
                    zorder=4, label="RL2Grid paper (Table 2)" if (i, j) == (0, 0) else None)
    ax.axhline(base_mean, color="0.5", lw=0.8, ls="--", zorder=3, label="Do-nothing")
    ax.set_xticks(range(len(ALGS)), ALGS)
    ax.tick_params(axis="x", which="both", top=False, bottom=False)
    ax.set_xlim(-0.55, len(ALGS) - 0.45)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Test survival rate (%)")
    h, l = ax.get_legend_handles_labels()
    # legend entries are filled column by column: row 1 = our three variants, row 2 = paper and do-nothing
    order = [l.index(s) for s in ["Ours, vanilla", "RL2Grid paper (Table 2)", "Ours, idle", "Do-nothing",
                                  "Ours, recovery"] if s in l]
    ax.legend([h[k] for k in order], [l[k] for k in order], loc="lower center", bbox_to_anchor=(0.5, 1.02),
              ncol=3, fontsize=6, columnspacing=1.0, handlelength=1.6, borderaxespad=0)
    save(fig, "fig5_final_test_results")


def write_summary(rows):
    if not rows:
        return
    out = RESULTS_DIR / "summary_formal_runs.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("summary:", out)
    for r in rows:
        print(f"  {r['run']:9s} {r['steps_M']:6.2f}M  test {r['test_survival_pct']:5.1f}% "
              f"({r['test_scenarios_full']}/10 full)  train-eval {r['train_eval_last10_pct']:5.1f}%  "
              f"paper {r['paper_pct']}%")


if __name__ == "__main__":
    base = read_baseline()
    runs = []
    for r in RUNS:
        evals, sps = read_log(LOG_DIR / r["log"])
        runs.append({**r, "evals": evals, "sps": sps})

    base_mean = fig_baseline(base)
    fig_survival(runs, base_mean)
    fig_time(runs)
    fig_learning_curves(base_mean)
    rows = summary_rows()
    fig_final_summary(rows, base_mean)
    write_summary(rows)
    print("圖已存到", FIG_DIR)
    for p in sorted(FIG_DIR.glob("fig*")):
        print(" ", p.name)
