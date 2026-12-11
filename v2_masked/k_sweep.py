"""Does the shaping constant k bias the travel-vs-color-change tradeoff?

SPEC.md asks for that tradeoff as a result. Reward shaping pays `+k` per cell
colored, which during training makes "grab the nearest cell" loud relative to
the -6 of a pen change -- so a reader can reasonably ask whether the reported
tradeoff describes the algorithms or describes the choice of k.

Potential-based shaping provably cannot move the OPTIMUM (every route between
the same endpoints collects the same total bonus). This measures whether it
moves the LEARNED policy at a finite budget.

Writes results/k_sweep.csv. Resumable.
"""

import csv
import os
import time

import numpy as np

from agents import AGENTS
from env import ColoringEnv, make_page
from train import RESULTS_DIR, evaluate, run_episode
from vi_baseline import rollout, value_iteration

PAGE, SEEDS, EPISODES, ALPHA, MAX_STEPS = 0, 3, 20_000, 0.1, 2000
K_VALUES = (15.0, 30.0, 60.0, 120.0)
FIELDS = ["page", "k", "algo", "seed", "completion_rate", "cost_all", "gap",
          "steps", "pickups", "color_changes", "minutes"]


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "k_sweep.csv")
    rows = []
    if os.path.exists(path):
        with open(path, newline="") as fh:
            rows = list(csv.DictReader(fh))
        print(f"resuming: {len(rows)} runs recorded")
    done_keys = {(r["k"], r["algo"], r["seed"]) for r in rows}

    env0 = ColoringEnv(make_page(PAGE), seed=0, max_steps=MAX_STEPS)
    _, policy = value_iteration(env0, verbose=False)
    vi = rollout(ColoringEnv(make_page(PAGE), seed=11, max_steps=MAX_STEPS),
                 policy, 400, seed=11)
    # The optimum's own tradeoff point, for the figure.
    opt_pick, opt_chg = [], []
    ev0 = ColoringEnv(make_page(PAGE), seed=11, max_steps=MAX_STEPS)
    for _ in range(300):
        ev0.reset()
        while True:
            _, _, t, tr, info = ev0.step(int(policy[ev0.state_index(ev0.state())]))
            if t or tr:
                break
        if info["remaining"] == 0:
            opt_pick.append(info["pickups"]); opt_chg.append(info["color_changes"])
    print(f"page {PAGE}: {env0.n_color_cells} cells | VI cost {vi['cost_all']:.2f} "
          f"| optimum {np.mean(opt_pick):.2f} pickups, {np.mean(opt_chg):.2f} changes")
    del policy, env0

    t0 = time.time()
    for k in K_VALUES:
        for algo in sorted(AGENTS):
            for seed in range(SEEDS):
                if (str(k), algo, str(seed)) in done_keys:
                    continue
                env = ColoringEnv(make_page(PAGE), seed=seed, max_steps=MAX_STEPS)
                ev = ColoringEnv(make_page(PAGE), seed=seed + 500_000,
                                 max_steps=MAX_STEPS)
                agent = AGENTS[algo](env.n_states, alpha=ALPHA, seed=seed + 10_000)
                t1 = time.time()
                for _ in range(EPISODES):
                    run_episode(env, agent, learn=True, shaping_k=k)
                e = evaluate(ev, agent, 200)
                rows.append({
                    "page": PAGE, "k": k, "algo": algo, "seed": seed,
                    "completion_rate": round(e["completion_rate"], 4),
                    "cost_all": round(e["cost_all"], 3),
                    "gap": round(e["cost_all"] - vi["cost_all"], 3),
                    "steps": round(e["steps"], 2),
                    "pickups": round(e["pickups"], 2),
                    "color_changes": round(e["color_changes"], 2),
                    "minutes": round((time.time() - t1) / 60, 2)})
                print(f"k={k:5.0f} {algo:8s} seed {seed} | done "
                      f"{e['completion_rate']:5.1%} gap {rows[-1]['gap']:+8.2f} "
                      f"| pickups {e['pickups']:6.2f} changes {e['color_changes']:5.2f}"
                      f" | {(time.time() - t0) / 60:.0f} min elapsed", flush=True)
                del agent, env, ev
                with open(path, "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=FIELDS)
                    w.writeheader(); w.writerows(rows)
    print(f"\nwrote {path} ({len(rows)} runs)")


if __name__ == "__main__":
    main()
