"""Training runs, seeding, and metric logging.

Pilot usage (answers the open "how many episodes?" question):

    python3 train.py --algo esarsa --page 2 --episodes 5000

Logs per-episode metrics, and every `--eval-every` episodes freezes the policy
and runs greedy evaluation episodes. The greedy curve is the one that matters:
it separates "still learning" from "learned, but epsilon is killing it".
"""

import argparse
import csv
import os

import numpy as np

from agents import AGENTS
from env import ColoringEnv, make_page


def _repo_path(name):
    """Resolve a shared output folder against the repo root, not the cwd.

    Each version lives in its own directory, but results and figures are shared,
    so a bare relative path would scatter them into v2_masked/, v3_macro/, ...
    """
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(os.path.dirname(here), name)


RESULTS_DIR = _repo_path("results")


def run_episode(env, agent, learn=True, greedy=False, shaping_k=0.0):
    """Run one episode. Returns the final info dict and the total TRUE reward.

    `shaping_k` turns on potential-based reward shaping (Ng, Harada & Russell
    1999) with

        Phi(s) = -shaping_k * (cells still needing color)

    and, since gamma is 1, a per-transition bonus of

        F = Phi(s') - Phi(s) = shaping_k * (cells colored on this step)

    so coloring a cell pays immediately instead of only at the end of a ~1000
    step episode. Because F telescopes to Phi(end) - Phi(start), every route
    from the same start to the same finish collects the same total bonus, so
    the shaping cannot change which route is best -- only how fast the agent
    finds it. There is no bonus to farm, by construction.

    Shaping is applied ONLY to what the agent learns from. `total_reward` and
    everything in `info` stay on the true reward function, so cost, the VI
    optimum, and the gap metric are all unaffected.
    """
    env.reset()
    s = env.state_index(env.state())
    legal = env.legal_actions()
    total_reward = 0.0

    while True:
        a = agent.greedy(s, legal) if greedy else agent.act(s, legal)
        remaining_before = bin(env.mask).count("1")
        _, r, terminated, truncated, info = env.step(a)
        s_next = env.state_index(env.state())
        legal_next = env.legal_actions()
        total_reward += r  # true reward, never shaped

        if learn:
            r_learn = r
            if shaping_k:
                # Phi(terminal) is 0 automatically: a finished page has nothing
                # remaining, so no special case is needed at termination.
                r_learn += shaping_k * (remaining_before - info["remaining"])
            # Only `terminated` is passed: a truncated episode still has a
            # future, so its target bootstraps normally.
            agent.update(s, a, r_learn, s_next, legal_next, terminated)

        if terminated or truncated:
            return info, total_reward
        s, legal = s_next, legal_next


def evaluate(env, agent, n_episodes):
    """Freeze the policy and run it. Slips stay on, so this is realised cost.

    Returns three numbers, and the difference between them matters:

    `cost_completed` is SPEC.md's metric -- cost averaged over completed pages
    only. It is SELECTION BIASED. A policy that fails its unlucky episodes
    reports only its lucky ones, so it can appear to beat the exact VI optimum:
    the optimal policy's cheapest 83% of episodes average 55.0 against its true
    58.6. Only compare this to the VI optimum when completion is ~100%.

    `cost_all` counts every episode, charging a truncated one the cost it
    actually ran up. It is comparable across policies at any completion rate.
    """
    costs, all_costs, completed = [], [], 0
    # SPEC.md wants pickups and color changes per completed page, and they are
    # also the diagnostic for shaping-induced myopia: an agent that beelines
    # between cells racks up pickups while keeping step count low.
    parts = {"steps": [], "pickups": [], "color_changes": [], "errors": []}
    for _ in range(n_episodes):
        info, _ = run_episode(env, agent, learn=False, greedy=True)
        all_costs.append(info["cost"])
        if info["remaining"] == 0:
            completed += 1
            costs.append(info["cost"])
            for key in parts:
                parts[key].append(info[key])
    out = {
        "cost_completed": float(np.mean(costs)) if costs else float("nan"),
        "cost_all": float(np.mean(all_costs)),
        "completion_rate": completed / n_episodes,
    }
    for key, vals in parts.items():
        out[key] = float(np.mean(vals)) if vals else float("nan")
    return out


def train(algo, page_id, seed, episodes, eval_every=500, n_eval=100,
          shaping_k=0.0, verbose=True):
    """One (algorithm, page, seed) run. Returns a dict of logged metrics."""
    page = make_page(page_id)
    # Three independent RNG streams so nothing is accidentally correlated:
    # environment slips, agent exploration, and evaluation-time slips.
    env = ColoringEnv(page, seed=seed)
    eval_env = ColoringEnv(page, seed=seed + 500_000)
    agent = AGENTS[algo](env.n_states, seed=seed + 10_000)

    log = {k: [] for k in ("steps", "cost", "pickups", "color_changes",
                           "errors", "completed", "reward")}
    eval_log = {"episode": [], "cost_completed": [], "cost_all": [],
                "completion_rate": []}

    for ep in range(episodes):
        info, total_reward = run_episode(env, agent, learn=True,
                                         shaping_k=shaping_k)
        log["steps"].append(info["steps"])
        log["cost"].append(info["cost"])
        log["pickups"].append(info["pickups"])
        log["color_changes"].append(info["color_changes"])
        log["errors"].append(info["errors"])
        log["completed"].append(int(info["remaining"] == 0))
        log["reward"].append(total_reward)

        if (ep + 1) % eval_every == 0:
            ev = evaluate(eval_env, agent, n_eval)
            eval_log["episode"].append(ep + 1)
            for k in ("cost_completed", "cost_all", "completion_rate"):
                eval_log[k].append(ev[k])
            if verbose:
                recent = slice(-eval_every, None)
                print(f"  ep {ep + 1:6d}  "
                      f"train: completed {np.mean(log['completed'][recent]):5.1%} "
                      f"errors {np.mean(log['errors'][recent]):5.2f}  |  "
                      f"greedy: completed {ev['completion_rate']:5.1%} "
                      f"cost(done) {ev['cost_completed']:7.1f} "
                      f"cost(all) {ev['cost_all']:7.1f}")

    return {"log": log, "eval": eval_log, "shaping_k": shaping_k,
            "algo": algo, "page_id": page_id, "seed": seed,
            "n_states": env.n_states, "n_color_cells": env.n_color_cells}


def run_protocol(pages=5, seeds=10, episodes=30_000, shaping_k=30.0, alpha=0.1,
                 max_steps=2000, n_eval=300, out=RESULTS_DIR):
    """The full evaluation from SPEC.md: 5 pages x 10 seeds x 2 algorithms.

    Value iteration runs once per page to supply the optimum the cost gap is
    measured against. Every run is written to results/protocol.csv so the
    numbers are reproducible rather than living in a scrollback buffer.
    """
    import time

    from vi_baseline import rollout, value_iteration

    os.makedirs(out, exist_ok=True)

    # Resume: anything already in the csv is kept and skipped. A long protocol
    # can be interrupted (a killed process group, a reboot) without losing the
    # runs that already finished.
    rows = []
    path = f"{out}/protocol.csv"
    if os.path.exists(path):
        with open(path, newline="") as fh:
            rows = list(csv.DictReader(fh))
        print(f"resuming: {len(rows)} runs already recorded in {path}")
    completed = {(str(r["page"]), r["algo"], str(r["seed"])) for r in rows}

    # One VI per page first. Each needs ~700 MB, so they are done and freed
    # one at a time before any training starts.
    optima = {}
    for page_id in range(pages):
        env = ColoringEnv(make_page(page_id), seed=0, max_steps=max_steps)
        t0 = time.time()
        _, policy = value_iteration(env, verbose=False)
        vi = rollout(ColoringEnv(make_page(page_id), seed=11, max_steps=max_steps),
                     policy, 400, seed=11)
        optima[page_id] = vi
        print(f"page {page_id}: {env.n_color_cells} cells, {env.n_states:,} states"
              f" | VI optimum {vi['cost_all']:.2f} ({time.time() - t0:.0f}s)")
        del policy, env

    total = pages * seeds * 2
    done = 0
    t_start = time.time()
    for page_id in range(pages):
        opt = optima[page_id]["cost_all"]
        for algo in sorted(AGENTS):
            for seed in range(seeds):
                if (str(page_id), algo, str(seed)) in completed:
                    done += 1
                    continue
                env = ColoringEnv(make_page(page_id), seed=seed, max_steps=max_steps)
                ev = ColoringEnv(make_page(page_id), seed=seed + 500_000,
                                 max_steps=max_steps)
                agent = AGENTS[algo](env.n_states, alpha=alpha, seed=seed + 10_000)

                train_errors = train_done = 0
                for _ in range(episodes):
                    info, _ = run_episode(env, agent, learn=True,
                                          shaping_k=shaping_k)
                    train_errors += info["errors"]
                    train_done += (info["remaining"] == 0)

                e = evaluate(ev, agent, n_eval)
                rows.append({
                    "page": page_id, "algo": algo, "seed": seed,
                    "cells": env.n_color_cells, "states": env.n_states,
                    "vi_optimum": round(opt, 3),
                    "completion_rate": round(e["completion_rate"], 4),
                    "cost_completed": round(e["cost_completed"], 3),
                    "cost_all": round(e["cost_all"], 3),
                    "gap": round(e["cost_all"] - opt, 3),
                    "steps": round(e["steps"], 2),
                    "pickups": round(e["pickups"], 2),
                    "color_changes": round(e["color_changes"], 2),
                    "errors": round(e["errors"], 4),
                    "train_errors_total": int(train_errors),
                    "train_completion": round(train_done / episodes, 4),
                })
                done += 1
                rate = (time.time() - t_start) / done
                print(f"[{done:3d}/{total}] page {page_id} {algo:8s} seed {seed} | "
                      f"done {e['completion_rate']:6.1%} gap {rows[-1]['gap']:+7.2f} "
                      f"| eta {(total - done) * rate / 60:.0f} min", flush=True)
                del agent, env, ev

                # Written after every run, so a crash never loses the whole job.
                with open(f"{out}/protocol.csv", "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)

    print(f"\nwrote {out}/protocol.csv ({len(rows)} runs, "
          f"{(time.time() - t_start) / 60:.0f} min)")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=sorted(AGENTS), default="esarsa")
    ap.add_argument("--page", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=30000)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--n-eval", type=int, default=100)
    ap.add_argument("--shaping-k", type=float, default=0.0,
                    help="potential-based shaping strength; 0 disables it")
    ap.add_argument("--save", action="store_true", help="write results/<...>.npz")
    ap.add_argument("--protocol", action="store_true",
                    help="run the full 5 pages x 10 seeds x 2 algorithms")
    ap.add_argument("--alpha", type=float, default=0.1)
    args = ap.parse_args()

    if args.protocol:
        run_protocol(episodes=args.episodes, shaping_k=args.shaping_k,
                     alpha=args.alpha)
        return

    print(f"{args.algo} | page {args.page} | seed {args.seed} | "
          f"{args.episodes} episodes")
    result = train(args.algo, args.page, args.seed, args.episodes,
                   eval_every=args.eval_every, n_eval=args.n_eval,
                   shaping_k=args.shaping_k)
    print(f"states: {result['n_states']:,}  "
          f"cells needing color: {result['n_color_cells']}")

    if args.save:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        path = f"{RESULTS_DIR}/{args.algo}_page{args.page}_seed{args.seed}.npz"
        np.savez(path, **{f"train_{k}": v for k, v in result["log"].items()},
                 **{f"eval_{k}": v for k, v in result["eval"].items()})
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
