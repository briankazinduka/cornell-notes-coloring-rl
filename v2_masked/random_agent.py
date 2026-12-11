"""Step-1 smoke test: build the V1 pages, run a random agent, render the output.

This script exists only to check that the environment and the renderer work end
to end before any learning code is written. Run it with:

    python3 random_agent.py
"""

import numpy as np

from env import ColoringEnv, make_page
from render import animate_episode, caption_for, ensure_figures_dir, save_target_png

N_PAGES = 5
N_EPISODES = 300
GIF_MAX_FRAMES = 120


def run_episode(env, rng):
    """Run one uniformly-random episode, returning its frames and final info."""
    env.reset()
    frames = [{
        "mask": env.mask, "pos": env.pos, "held": env.held,
        "damaged": dict(env.damaged),
        "caption": caption_for(0, env.held, 0, env.info()),
    }]

    while True:
        # Uniform over the LEGAL actions, the same menu the learning agents see.
        legal = env.legal_actions()
        action = int(legal[rng.integers(len(legal))])
        _, reward, terminated, truncated, info = env.step(action)
        frames.append({
            "mask": env.mask, "pos": env.pos, "held": env.held,
            "damaged": dict(env.damaged),
            "caption": caption_for(info["steps"], env.held, reward, info),
        })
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
        path = save_target_png(f"{figures}/v1_page{page_id}_target.png", env,
                               title=f"V1 page {page_id} - target coloring")
        print(f"         wrote {path}")

    # Random agent on page 0.
    env = ColoringEnv(pages[0])
    rng = np.random.default_rng(0)
    lengths, costs, errors, successes = [], [], [], 0
    # Keep the episode that colored the most cells (longest wins ties), so the
    # GIF actually shows coloring rather than a long wander over blank cells.
    best_frames, best_key = None, (-1, -1)

    for _ in range(N_EPISODES):
        frames, info = run_episode(env, rng)
        lengths.append(info["steps"])
        costs.append(info["cost"])
        errors.append(info["errors"])
        if info["remaining"] == 0:
            successes += 1
        colored = env.n_color_cells - info["remaining"]
        key = (colored, len(frames))
        if key > best_key:
            best_frames, best_key = frames, key

    print()
    print(f"random agent on page 0, {N_EPISODES} episodes")
    print("-" * 72)
    print(f"mean episode length: {np.mean(lengths):.1f} steps"
          f"   (max {max(lengths)})")
    print(f"mean cost:           {np.mean(costs):.1f}")
    print(f"mean spoiled cells:   {np.mean(errors):.2f} per episode")
    print(f"pages completed:      {successes} / {N_EPISODES}")

    frames = best_frames[:GIF_MAX_FRAMES]  # keep the GIF small
    path = animate_episode(f"{figures}/v1_page0_random.gif", env, frames,
                           title="V1 page 0 - random agent (best of 300 episodes)")
    print(f"wrote {path}  ({len(frames)} frames)")


if __name__ == "__main__":
    main()
