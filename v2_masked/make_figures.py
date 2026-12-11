"""Build the report figures from results/*.csv.

    python3 make_figures.py

Colors come from a validated two-series categorical palette (blue #257de0,
orange #f47230): worst-pair CVD deltaE 26.6, normal-vision 35.2, both well
clear of the floors. Orange falls below 3:1 contrast on white, so every series
is directly labelled rather than identified by color alone.
"""

import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS, FIGURES = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")

SERIES = {"esarsa": "#257de0", "doubleq": "#f47230"}
LABEL = {"esarsa": "Expected SARSA", "doubleq": "Double Q-learning"}
INK, INK_2, GRID = "#191919", "#666666", "#e8e8e8"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": INK_2, "axes.linewidth": 0.8,
    "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "axes.labelcolor": INK,
    "figure.facecolor": "white", "axes.facecolor": "white",
})


def vi_tradeoff(page_id=0, n=300):
    """Pickups and color changes of the exact optimal policy, measured."""
    from env import ColoringEnv, make_page
    from vi_baseline import value_iteration
    env = ColoringEnv(make_page(page_id), seed=0, max_steps=2000)
    _, policy = value_iteration(env, verbose=False)
    ev = ColoringEnv(make_page(page_id), seed=11, max_steps=2000)
    pk, ch = [], []
    for _ in range(n):
        ev.reset()
        while True:
            _, _, term, trunc, info = ev.step(int(policy[ev.state_index(ev.state())]))
            if term or trunc:
                break
        if info["remaining"] == 0:
            pk.append(info["pickups"]); ch.append(info["color_changes"])
    return float(np.mean(pk)), float(np.mean(ch))


def load(name):
    with open(os.path.join(RESULTS, name), newline="") as fh:
        return list(csv.DictReader(fh))


def tidy(ax):
    """Recessive axes: no top/right spines, faint horizontal grid only."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# ---------- figure 1: where the representation runs out ----------
def fig_scaling():
    rows = load("scaling.csv")
    by_cells = {}
    for r in rows:
        by_cells[int(r["cells"])] = r
    cells = sorted(by_cells)
    states = [int(by_cells[c]["states"]) for c in cells]
    gb = [float(by_cells[c]["q_table_gb"]) for c in cells]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.6))

    ax1.plot(cells, states, color=SERIES["esarsa"], linewidth=2,
             marker="o", markersize=5)
    ax1.set_yscale("log")
    ax1.set_xlabel("cells needing color")
    ax1.set_ylabel("states in the Q-table")
    ax1.set_title("State space is exponential in cells colored", loc="left")
    tidy(ax1)
    # Memory labelled directly above the points it describes -- no leader lines
    # to cross each other.
    for c, st, g in zip(cells, states, gb):
        if c in (6, 12, 16, 20):
            ax1.annotate(f"{g:.2f} GB" if g >= 0.01 else "<0.01 GB",
                         (c, st), textcoords="offset points", xytext=(0, 9),
                         ha="center", fontsize=7.5, color=INK_2)
    ax1.axvline(21, color=INK_2, linestyle=":", linewidth=1)
    ax1.text(20.6, 2.4e4, "SPEC.md allows up to\n3 pairs = 21 cells",
             fontsize=8, color=INK_2, va="bottom", ha="right")
    ax1.set_xlim(4.5, 22.5)
    ax1.set_ylim(8e3, 4e9)

    vi_cells = [c for c in cells if by_cells[c]["vi_time"].endswith("s")]
    vi_time = [max(float(by_cells[c]["vi_time"][:-1]), 0.4) for c in vi_cells]
    ax2.plot(vi_cells, vi_time, color=SERIES["doubleq"], linewidth=2,
             marker="o", markersize=5)
    ax2.set_yscale("log")
    ax2.set_xlabel("cells needing color")
    ax2.set_ylabel("value-iteration time (s)")
    ax2.set_title("Value-iteration time grows with the state space", loc="left")
    tidy(ax2)
    ax2.annotate("98 s", (vi_cells[-1], vi_time[-1]), textcoords="offset points",
                 xytext=(-10, -2), ha="right", va="center", fontsize=8, color=INK)
    ax2.axvline(17, color=INK_2, linestyle=":", linewidth=1)
    ax2.text(17.4, 0.55, "VI skipped above 25M states\n(self-set cap in scaling_sweep.py);\n"
             "learning still reaches 100% at 18", fontsize=8, color=INK_2, va="bottom")
    ax2.set_xlim(4.5, 22.5)
    ax2.set_ylim(0.3, 300)

    fig.tight_layout()
    out = os.path.join(FIGURES, "fig1_scaling.png")
    fig.savefig(out, dpi=200); plt.close(fig)
    return out


# ---------- figure 2: learning curves ----------
def fig_learning_curves():
    rows = [r for r in load("learning_curves.csv") if r["page"] == "0"]
    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    for algo, color in SERIES.items():
        per_seed = defaultdict(dict)
        for r in rows:
            if r["algo"] == algo:
                per_seed[r["seed"]][int(r["episode"])] = float(r["gap"])
        eps = sorted(next(iter(per_seed.values())))
        # Every seed drawn: the spikes are the finding, and a mean would hide
        # which run produced them.
        for seed, series in per_seed.items():
            ax.plot(eps, [series[e] for e in eps], color=color, linewidth=1,
                    alpha=0.5)
        med = [np.median([per_seed[s][e] for s in per_seed]) for e in eps]
        ax.plot(eps, med, color=color, linewidth=2.2)
        ax.text(eps[-1] * 1.02, med[-1] + (2.5 if algo == "doubleq" else -2.5),
                LABEL[algo], color=INK, fontsize=8, va="center", ha="left")
    ax.axhline(15, color=INK_2, linestyle=":", linewidth=1)
    ax.text(1200, 16, "gap 15", fontsize=7.5, color=INK_2, va="bottom")
    ax.set_xlabel("training episodes")
    ax.set_ylabel("cost gap vs value-iteration optimum")
    ax.set_title("Gap vs training episodes\n"
                 "page 0, 3 seeds each, thick line = median", loc="left")
    ax.set_ylim(0, 60)
    ax.set_xlim(0, 37000)
    tidy(ax)
    handles = [plt.Line2D([], [], color=c, linewidth=2) for c in SERIES.values()]
    ax.legend(handles, [LABEL[a] for a in SERIES], frameon=False,
              loc="upper center", fontsize=8, labelcolor=INK, ncol=2)
    fig.tight_layout()
    out = os.path.join(FIGURES, "fig2_learning_curves.png")
    fig.savefig(out, dpi=200); plt.close(fig)
    return out


# ---------- figure 3: final gap, every seed shown ----------
def fig_final_gap():
    rows = load("protocol.csv")
    pages = sorted({int(r["page"]) for r in rows})
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    rng = np.random.default_rng(0)
    yticks, ylabels = [], []
    y = 0
    for page in pages:
        for algo in ("esarsa", "doubleq"):
            g = [float(r["gap"]) for r in rows
                 if int(r["page"]) == page and r["algo"] == algo]
            jitter = rng.uniform(-0.14, 0.14, len(g))
            ax.scatter(g, np.full(len(g), y) + jitter, s=26,
                       color=SERIES[algo], alpha=0.75, linewidth=0, zorder=3)
            ax.scatter([np.mean(g)], [y], s=90, marker="|",
                       color=INK, linewidth=1.8, zorder=4)
            yticks.append(y)
            cells = next(r["cells"] for r in rows if int(r["page"]) == page)
            ylabels.append(f"page {page} ({cells} cells)  {LABEL[algo]}")
            y -= 1
        y -= 0.4
    ax.set_yticks(yticks); ax.set_yticklabels(ylabels, fontsize=8)
    ax.set_xlabel("cost gap vs value-iteration optimum (10 seeds each)")
    ax.set_title("Final gap of every run\n"
                 "5 distinct pages, 10 seeds each. vertical bar = mean",
                 loc="left")
    # Parked in the empty upper-right: the outliers live along the bottom rows.
    ax.text(0.99, 0.62, "Expected SARSA: 0 of 50 runs above gap 15\n"
            "Double Q: 5 of 50, on 2 of the 5 pages",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
            color=INK_2)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    out = os.path.join(FIGURES, "fig3_final_gap.png")
    fig.savefig(out, dpi=200); plt.close(fig)
    return out


# ---------- figure 4: the tradeoff SPEC.md asks for ----------
def fig_tradeoff():
    # Page 0 only: the optimum star is page 0's, so pooling all five pages
    # would compare runs against a different page's optimum.
    rows = [r for r in load("protocol.csv") if r["page"] == "0"]
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    for algo, color in SERIES.items():
        p = [float(r["pickups"]) for r in rows if r["algo"] == algo]
        c = [float(r["color_changes"]) for r in rows if r["algo"] == algo]
        ax.scatter(p, c, s=30, color=color, alpha=0.7, linewidth=0,
                   label=LABEL[algo])
    # Measured by rolling the VI policy out 300 times, not assumed.
    opt_p, opt_c = vi_tradeoff()
    ax.scatter([opt_p], [opt_c], s=150, marker="*", color=INK, zorder=5)
    ax.annotate(f"value-iteration optimum\n({opt_p:.2f} pickups, {opt_c:.2f} changes)",
                (opt_p, opt_c), textcoords="offset points", xytext=(10, -4),
                fontsize=8, color=INK, va="center")
    ax.set_xlabel("off-ink travel steps (\"pickups\") per completed page")
    ax.set_ylabel("color changes per completed page")
    ax.set_title("Off-ink travel vs color changes\n"
                 "page 0, 10 seeds per algorithm", loc="left")
    tidy(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
    fig.tight_layout()
    out = os.path.join(FIGURES, "fig4_tradeoff.png")
    fig.savefig(out, dpi=200); plt.close(fig)
    return out


# ---------- figure 6: performance is flat; only the resources explode ----------
def fig_gap_vs_size():
    rows = load("protocol.csv")
    sizes = sorted({int(r["cells"]) for r in rows})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.6))

    for algo, color in SERIES.items():
        means, los, his = [], [], []
        for n in sizes:
            g = [float(r["gap"]) for r in rows
                 if int(r["cells"]) == n and r["algo"] == algo]
            means.append(np.mean(g)); los.append(np.min(g)); his.append(np.max(g))
        ax1.fill_between(sizes, los, his, color=color, alpha=0.15, linewidth=0)
        ax1.plot(sizes, means, color=color, linewidth=2, marker="o", markersize=5)
        ax1.text(sizes[-1] + 0.12, means[-1], LABEL[algo], color=INK, fontsize=8,
                 va="center", ha="left")
    ax1.set_xlabel("cells needing color")
    ax1.set_ylabel("cost gap vs optimum")
    ax1.set_title("Gap on the 5 protocol pages (10-14 cells)\n"
                  "10 seeds per point, band = min/max", loc="left")
    ax1.set_ylim(0, 40); ax1.set_xlim(9.5, 15.6)
    ax1.set_xticks(sizes)
    tidy(ax1)
    handles = [plt.Line2D([], [], color=c, linewidth=2) for c in SERIES.values()]
    ax1.legend(handles, [LABEL[a] for a in SERIES], frameon=False, fontsize=8,
               labelcolor=INK, loc="upper left")

    # Same x-axis idea, but the quantity that actually explodes.
    sc = load("scaling.csv")
    # Computed from the state count, not the rounded GB column: at 6 cells
    # that column reads 0.000, which a log axis cannot plot.
    by = {int(r["cells"]): int(r["states"]) * 5 * 4 / 1e9 for r in sc}
    cs = sorted(by)
    ax2.plot(cs, [by[c] * 2 for c in cs], color=INK, linewidth=2, marker="o",
             markersize=5)
    ax2.set_yscale("log")
    ax2.set_xlabel("cells needing color")
    ax2.set_ylabel("memory for Double Q's tables (GB)\n"
                   "states x 5 actions x 4 bytes, computed")
    ax2.set_title("...but the resources do: 4x per 2 cells", loc="left")
    # Make the base of the exponent explicit: one extra cell doubles the
    # requirement, so a reader does not have to infer it from the slope.
    for lo in (12, 16):
        hi = lo + 2
        ax2.annotate("", xy=(hi, by[hi]), xytext=(lo, by[lo]),
                     arrowprops=dict(arrowstyle="-", color=INK_2,
                                     linewidth=0.8, linestyle=":"))
        ax2.annotate(f"+2 cells\n= 4x memory", xy=(lo + 1, (by[lo] * by[hi]) ** 0.5),
                     textcoords="offset points", xytext=(6, -14), fontsize=7.5,
                     color=INK_2, ha="left")
    ax2.text(6.2, 3.0, "every extra cell\nDOUBLES this\n(2^N)", fontsize=8.5,
             color=INK, va="center", ha="left", fontweight="bold")
    ax2.axhline(17, color=SERIES["doubleq"], linestyle="--", linewidth=1.2)
    ax2.text(22.3, 17, "this machine\n17 GB", fontsize=8,
             color=SERIES["doubleq"], va="center", ha="right")
    ax2.axvline(21, color=INK_2, linestyle=":", linewidth=1)
    ax2.text(20.6, 0.002, "SPEC.md's 3-pair page\nneeds 28 GB", fontsize=8,
             color=INK_2, ha="right", va="bottom")
    ax2.set_xlim(4.5, 22.5)
    tidy(ax2)

    fig.tight_layout()
    out = os.path.join(FIGURES, "fig6_flat_vs_explosive.png")
    fig.savefig(out, dpi=200); plt.close(fig)
    return out


# ---------- figure 5: does the shaping constant bias the tradeoff? ----------
def fig_k_sweep():
    rows = load("k_sweep.csv")
    ks = sorted({float(r["k"]) for r in rows})
    opt_p, opt_c = vi_tradeoff()
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
    panels = [("gap", "cost gap vs optimum", None),
              ("pickups", "off-ink travel steps (\"pickups\")", opt_p),
              ("color_changes", "color changes per page", opt_c)]
    for ax, (field, ylab, ref) in zip(axes, panels):
        for algo, color in SERIES.items():
            means = []
            for k in ks:
                v = [float(r[field]) for r in rows
                     if float(r["k"]) == k and r["algo"] == algo]
                means.append(np.mean(v))
            ax.plot(ks, means, color=color, linewidth=2, marker="o",
                    markersize=5)
        if ref is not None:
            ax.axhline(ref, color=INK, linestyle="--", linewidth=1)
            ax.text(ks[0], ref, " optimum", fontsize=7.5, color=INK,
                    va="bottom", ha="left")
        ax.set_xscale("log")
        ax.set_xticks(ks); ax.set_xticklabels([f"{int(k)}" for k in ks])
        ax.minorticks_off()   # log minor labels collide with the k values
        ax.set_xlabel("shaping constant k")
        ax.set_ylabel(ylab)
        tidy(ax)
    axes[1].set_ylim(14.5, 19.5)
    axes[2].set_ylim(1.7, 2.6)
    axes[0].set_title("k changes how well it learns...", loc="left")
    axes[1].set_title("...but not how far it travels", loc="left")
    axes[2].set_title("...nor how often it switches pens", loc="left")
    handles = [plt.Line2D([], [], color=c, linewidth=2) for c in SERIES.values()]
    axes[0].legend(handles, [LABEL[a] for a in SERIES], frameon=False,
                   fontsize=8, labelcolor=INK, loc="upper center")
    fig.text(0.5, -0.02, "page 0, 3 seeds per point. Double Q's raised gap at "
             "k=15 and k=30 is its failure mode (see fig3), not a k effect.",
             ha="center", fontsize=7.5, color=INK_2)
    fig.tight_layout()
    out = os.path.join(FIGURES, "fig5_k_sweep.png")
    fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)
    return out


if __name__ == "__main__":
    os.makedirs(FIGURES, exist_ok=True)
    for f in (fig_scaling, fig_learning_curves, fig_final_gap,
              fig_tradeoff, fig_k_sweep, fig_gap_vs_size):
        print("wrote", os.path.relpath(f(), ROOT))
