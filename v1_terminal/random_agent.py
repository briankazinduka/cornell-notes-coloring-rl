"""V1 smoke test: build the pages, run a random agent, render the result.

This is the script that produced V1's defining result. Run it with:

    python3 random_agent.py

Expect almost every episode to end in a wrong-color reset and essentially no
page ever to be completed. That is the point: see ../README.md.
"""

import numpy as np

from env import ColoringEnv, N_ACTIONS, make_page
from render import animate_episode, caption_for, ensure_figures_dir, save_target_png

N_PAGES = 5
N_EPISODES = 300
N_SEEDS = 10   # SPEC.md asks for 10 seeds; this used to report just one
GIF_MAX_FRAMES = 120


def run_episode(env, rng):
    """One uniformly-random episode. Returns its frames and final info."""
    env.reset()
    frames = [{"mask": env.mask, "pos": env.pos, "held": env.held,
               "caption": caption_for(0, env.held, 0, env.info())}]
    while True:
        action = int(rng.integers(N_ACTIONS))
        _, reward, terminated, truncated, info = env.step(action)
        frames.append({"mask": env.mask, "pos": env.pos, "held": env.held,
                       "caption": caption_for(info["steps"], env.held, reward, info)})
        if terminated or truncated:
            return frames, info


def main():
    figures = ensure_figures_dir()
    pages = [make_page(page_id) for page_id in range(N_PAGES)]

    print("V1 pages")
    print("-" * 72)
    for page_id, page in enumerate(pages):
        env = ColoringEnv(page)
        pair_text = ", ".join(f"{t}/{d}" for t, d in page.pairs)
        print(f"page {page_id}: {env.width}x{env.height}  pairs: {pair_text}")
        print(f"         cells needing color: {env.n_color_cells:3d}"
              f"   states: {env.n_states:,}")
        save_target_png(f"{figures}/v1_page{page_id}_target.png", env,
                        title=f"V1 page {page_id} - target coloring")

    env = ColoringEnv(pages[0])
    best_frames, best_key = None, (-1, -1)
    per_seed_reset, per_seed_done, lengths, costs = [], [], [], []

    for seed in range(N_SEEDS):
        rng = np.random.default_rng(seed)
        resets = successes = 0
        for _ in range(N_EPISODES):
            frames, info = run_episode(env, rng)
            lengths.append(info["steps"])
            costs.append(info["cost"])
            if info["wrong_color"]:
                resets += 1
            elif info["remaining"] == 0:
                successes += 1
            colored = env.n_color_cells - info["remaining"]
            if (colored, len(frames)) > best_key:
                best_frames, best_key = frames, (colored, len(frames))
        per_seed_reset.append(resets)
        per_seed_done.append(successes)

    total = N_SEEDS * N_EPISODES
    print()
    print(f"random agent on page 0, {N_SEEDS} seeds x {N_EPISODES} episodes")
    print("-" * 72)
    print(f"mean episode length:  {np.mean(lengths):.1f} steps  (max {max(lengths)})")
    print(f"mean cost:            {np.mean(costs):.1f}")
    print(f"resets (wrong color): {sum(per_seed_reset)} / {total}"
          f"   per seed {np.mean(per_seed_reset):.1f} +/- {np.std(per_seed_reset, ddof=1):.1f}")
    print(f"pages completed:      {sum(per_seed_done)} / {total}"
          f"   per seed {np.mean(per_seed_done):.1f} +/- {np.std(per_seed_done, ddof=1):.1f}")

    frames = best_frames[:GIF_MAX_FRAMES]
    path = animate_episode(f"{figures}/v1_page0_random.gif", env, frames,
                           title="V1 page 0 - random agent (best of 300 episodes)")
    print(f"wrote {path}  ({len(frames)} frames)")


if __name__ == "__main__":
    main()
