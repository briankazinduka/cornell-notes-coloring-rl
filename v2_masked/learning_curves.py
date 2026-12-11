"""Learning curves: performance against the VI optimum as training proceeds.

results/protocol.csv records only each run's FINAL evaluation, which cannot
draw the figure most RL reports open with. This evaluates the frozen policy
every `EVAL_EVERY` episodes and records the whole trajectory.

Resumable and written incrementally, so an interrupted run loses nothing.
"""

import csv
import os
import time

import numpy as np

from agents import AGENTS
from env import ColoringEnv, make_page
from train import RESULTS_DIR, evaluate, run_episode
from vi_baseline import rollout, value_iteration

PAGES = (0, 1, 2, 3, 4)   # all five sizes: 14/13/12/11/10 cells
SEEDS = 3
EPISODES = 30_000
EVAL_EVERY = 1_000
N_EVAL = 100
ALPHA, SHAPING_K, MAX_STEPS = 0.1, 30.0, 2000

FIELDS = ["page", "algo", "seed", "episode", "completion_rate", "cost_all",
          "gap", "steps", "pickups", "color_changes", "train_completion"]


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "learning_curves.csv")

    rows = []
    if os.path.exists(path):
        with open(path, newline="") as fh:
            rows = list(csv.DictReader(fh))
        print(f"resuming: {len(rows)} checkpoints already recorded")
    # A run counts as finished only once its last checkpoint is present.
    finished = {(r["page"], r["algo"], r["seed"]) for r in rows
                if int(r["episode"]) >= EPISODES}

    optima = {}
    for page_id in PAGES:
        env = ColoringEnv(make_page(page_id), seed=0, max_steps=MAX_STEPS)
        _, policy = value_iteration(env, verbose=False)
        optima[page_id] = rollout(
            ColoringEnv(make_page(page_id), seed=11, max_steps=MAX_STEPS),
            policy, 400, seed=11)["cost_all"]
        print(f"page {page_id}: VI optimum {optima[page_id]:.2f}")
        del policy, env

    t_start = time.time()
    for page_id in PAGES:
        opt = optima[page_id]
        for algo in sorted(AGENTS):
            for seed in range(SEEDS):
                key = (str(page_id), algo, str(seed))
                if key in finished:
                    print(f"skip page {page_id} {algo} seed {seed} (done)")
                    continue
                # Drop any partial checkpoints for this run before redoing it.
                rows = [r for r in rows
                        if (r["page"], r["algo"], r["seed"]) != key]

                env = ColoringEnv(make_page(page_id), seed=seed,
                                  max_steps=MAX_STEPS)
                ev = ColoringEnv(make_page(page_id), seed=seed + 500_000,
                                 max_steps=MAX_STEPS)
                agent = AGENTS[algo](env.n_states, alpha=ALPHA, seed=seed + 10_000)

                recent_done = []
                for ep in range(1, EPISODES + 1):
                    info, _ = run_episode(env, agent, learn=True,
                                          shaping_k=SHAPING_K)
                    recent_done.append(info["remaining"] == 0)
                    if ep % EVAL_EVERY == 0:
                        e = evaluate(ev, agent, N_EVAL)
                        rows.append({
                            "page": page_id, "algo": algo, "seed": seed,
                            "episode": ep,
                            "completion_rate": round(e["completion_rate"], 4),
                            "cost_all": round(e["cost_all"], 3),
                            "gap": round(e["cost_all"] - opt, 3),
                            "steps": round(e["steps"], 2),
                            "pickups": round(e["pickups"], 2),
                            "color_changes": round(e["color_changes"], 2),
                            "train_completion": round(float(np.mean(recent_done)), 4),
                        })
                        recent_done = []
                        with open(path, "w", newline="") as fh:
                            w = csv.DictWriter(fh, fieldnames=FIELDS)
                            w.writeheader(); w.writerows(rows)
                print(f"page {page_id} {algo:8s} seed {seed} done "
                      f"({(time.time() - t_start) / 60:.0f} min elapsed)",
                      flush=True)
                del agent, env, ev

    print(f"\nwrote {path} ({len(rows)} checkpoints)")


if __name__ == "__main__":
    main()
