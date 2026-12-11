"""How far can tabular methods go before the representation runs out?

Holds the page at 24x6 so the number of POSITIONS stays fixed at 144, and
varies only the number of cells needing color. The state count is then
144 * 2 * 2^N, so N is the sole variable and the growth is purely exponential.

Records, at a fixed training budget: achievable gap and completion, memory the
Q-tables need, and whether exact value iteration is still feasible. Writes
results/scaling.csv.
"""

import csv
import os
import time

import numpy as np

from agents import AGENTS
from env import BLANK, GREEN, RED, ColoringEnv, Page
from train import RESULTS_DIR, evaluate, run_episode

WIDTH, HEIGHT = 24, 6
CELL_COUNTS = [6, 8, 10, 12, 14, 16, 18, 20]
EPISODES, SEEDS, ALPHA, SHAPING_K, MAX_STEPS = 30_000, 2, 0.1, 30.0, 2000
# Above this, building the VI model needs more RAM than is reasonable.
VI_STATE_LIMIT = 25_000_000
# Refuse to allocate more than this for one agent's tables. Beyond it the run
# would swap rather than fail cleanly, so the requirement is recorded instead
# of attempted -- which is the result anyway.
AGENT_MEM_LIMIT_GB = 4.0


def sized_page(n_cells):
    """A 24x6 Cornell page carrying exactly `n_cells` cells needing color.

    Words are 3 characters, a red term in the cue column and a green definition
    in the notes column on the same row, filling rows top to bottom. The last
    word is truncated if `n_cells` is not a multiple of 3.
    """
    chars = np.full((HEIGHT, WIDTH), " ", dtype="<U1")
    targets = np.full((HEIGHT, WIDTH), BLANK, dtype=np.int8)
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    placed = 0
    slots = [(r, c, col) for r in range(1, HEIGHT)
             for c, col in ((2, RED), (11, GREEN))]
    for (row, start_col, color) in slots:
        if placed >= n_cells:
            break
        length = min(3, n_cells - placed)
        for j in range(length):
            chars[row, start_col + j] = letters[(placed + j) % 26]
            targets[row, start_col + j] = color
        placed += length
    assert int((targets != BLANK).sum()) == n_cells
    return Page(chars, targets, 8, [])


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = []
    print(f"{'cells':>5} {'states':>14} {'Q mem':>9} {'VI':>12} "
          f"{'algo':>8} {'gap':>9} {'done':>7} {'min':>6}")
    for n_cells in CELL_COUNTS:
        page = sized_page(n_cells)
        probe = ColoringEnv(page, seed=0, max_steps=MAX_STEPS)
        n_states = probe.n_states
        q_gb = n_states * 5 * 4 / 1e9

        vi_opt, vi_note = None, ""
        if n_states <= VI_STATE_LIMIT:
            from vi_baseline import rollout, value_iteration
            t0 = time.time()
            try:
                _, policy = value_iteration(probe, verbose=False)
                vi_opt = rollout(ColoringEnv(page, seed=11, max_steps=MAX_STEPS),
                                 policy, 300, seed=11)["cost_all"]
                vi_note = f"{time.time() - t0:.0f}s"
                del policy
            except MemoryError:
                vi_note = "OOM"
        else:
            vi_note = "skipped"      # model would not fit; that is the finding
        del probe

        for algo in sorted(AGENTS):
            # Double Q keeps two tables; Expected SARSA keeps one.
            need_gb = q_gb * (2 if algo == "doubleq" else 1)
            if need_gb > AGENT_MEM_LIMIT_GB:
                rows.append({"cells": n_cells, "states": n_states,
                             "q_table_gb": round(q_gb, 3),
                             "vi_optimum": round(vi_opt, 2) if vi_opt else "",
                             "vi_time": vi_note, "algo": algo,
                             "gap": float("nan"), "completion": float("nan"),
                             "minutes": float("nan")})
                print(f"{n_cells:5d} {n_states:14,} {q_gb:8.3f}G {vi_note:>12} "
                      f"{algo:>8}   SKIPPED - needs {need_gb:.1f} GB of tables",
                      flush=True)
                with open(os.path.join(RESULTS_DIR, "scaling.csv"), "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                    w.writeheader(); w.writerows(rows)
                continue
            gaps, dones, mins = [], [], []
            for seed in range(SEEDS):
                try:
                    env = ColoringEnv(page, seed=seed, max_steps=MAX_STEPS)
                    ev = ColoringEnv(page, seed=seed + 500, max_steps=MAX_STEPS)
                    agent = AGENTS[algo](env.n_states, alpha=ALPHA, seed=seed)
                    t0 = time.time()
                    for _ in range(EPISODES):
                        run_episode(env, agent, learn=True, shaping_k=SHAPING_K)
                    e = evaluate(ev, agent, 200)
                    mins.append((time.time() - t0) / 60)
                    dones.append(e["completion_rate"])
                    gaps.append(e["cost_all"] - vi_opt if vi_opt else float("nan"))
                    del agent, env, ev
                except MemoryError:
                    mins.append(float("nan")); dones.append(float("nan"))
                    gaps.append(float("nan"))
                    vi_note = vi_note or "OOM"
            row = {"cells": n_cells, "states": n_states,
                   "q_table_gb": round(q_gb, 3), "vi_optimum":
                       round(vi_opt, 2) if vi_opt else "", "vi_time": vi_note,
                   "algo": algo, "gap": round(float(np.mean(gaps)), 2),
                   "completion": round(float(np.mean(dones)), 4),
                   "minutes": round(float(np.mean(mins)), 2)}
            rows.append(row)
            print(f"{n_cells:5d} {n_states:14,} {q_gb:8.3f}G {vi_note:>12} "
                  f"{algo:>8} {row['gap']:9.2f} {row['completion']:7.1%} "
                  f"{row['minutes']:6.1f}", flush=True)
            with open(os.path.join(RESULTS_DIR, "scaling.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader(); w.writerows(rows)
    print(f"\nwrote {RESULTS_DIR}/scaling.csv")


if __name__ == "__main__":
    main()
