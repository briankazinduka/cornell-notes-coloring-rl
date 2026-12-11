"""Train a policy and watch it color a page.

    python3 watch.py                 # writes figures/v2_policy_page0.gif
    python3 watch.py --live          # opens a window instead
    python3 watch.py --page 2 --algo esarsa --live

Training is fast now that reward shaping collapsed episode lengths, so this
trains from scratch each time rather than loading a saved table.
"""

import argparse
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--page", type=int, default=0)
    ap.add_argument("--pairs", type=int, default=2)
    ap.add_argument("--algo", default="doubleq", choices=("doubleq", "esarsa"))
    # Defaults match the reported protocol (train.py --protocol): 30k episodes,
    # alpha 0.1. alpha 0.5 was the pre-shaping setting that later diverged.
    ap.add_argument("--episodes", type=int, default=30000)
    ap.add_argument("--shaping-k", type=float, default=30.0)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--fps", type=int, default=6)
    ap.add_argument("--live", action="store_true", help="open a window")
    ap.add_argument("--frame", type=int, default=None,
                    help="also save this frame as figures/v2_policy_frame.png")
    args = ap.parse_args()

    # Must be set before render is imported, so it picks the right backend.
    if args.live:
        os.environ["CORNELL_LIVE"] = "1"

    from agents import AGENTS
    from env import ColoringEnv, make_page
    from render import animate_episode, caption_for, ensure_figures_dir
    from train import run_episode

    page = make_page(args.page, n_pairs=args.pairs)
    env = ColoringEnv(page, seed=0, max_steps=args.max_steps)
    agent = AGENTS[args.algo](env.n_states, alpha=args.alpha, seed=1)
    print(f"{args.algo} on page {args.page}: {env.n_color_cells} cells, "
          f"{env.n_states:,} states, shaping_k={args.shaping_k}")

    print(f"training {args.episodes} episodes...")
    for i in range(args.episodes):
        run_episode(env, agent, learn=True, shaping_k=args.shaping_k)
        if (i + 1) % 5000 == 0:
            print(f"  {i + 1}")

    # One greedy episode, recorded frame by frame.
    show = ColoringEnv(page, seed=7, max_steps=args.max_steps)
    show.reset()
    frames = [{"mask": show.mask, "pos": show.pos, "held": show.held,
               "damaged": dict(show.damaged),
               "caption": caption_for(0, show.held, 0, show.info())}]
    while True:
        s = show.state_index(show.state())
        a = agent.greedy(s, show.legal_actions())
        _, r, term, trunc, info = show.step(a)
        frames.append({"mask": show.mask, "pos": show.pos, "held": show.held,
                       "damaged": dict(show.damaged),
                       "caption": caption_for(info["steps"], show.held, r, info)})
        if term or trunc:
            break
    print(f"episode: {info['steps']} steps, cost {info['cost']}, "
          f"pickups {info['pickups']}, changes {info['color_changes']}, "
          f"finished {info['remaining'] == 0}")

    title = f"{args.algo} - page {args.page} ({env.n_color_cells} cells)"
    if args.frame is not None:
        # A static frame for print, where a GIF cannot play.
        from render import save_page_png
        f = frames[min(args.frame, len(frames) - 1)]
        path = save_page_png(f"{ensure_figures_dir()}/v2_policy_frame.png", show,
                             f["mask"], pos=f["pos"], held=f["held"], title=title,
                             caption=f["caption"], damaged=f["damaged"])
        print(f"wrote {path}")
    if args.live:
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation
        from render import draw_page
        fig, ax = plt.subplots(figsize=(9, 3.2))
        anim = FuncAnimation(fig, lambda i: draw_page(
            ax, show, frames[i]["mask"], pos=frames[i]["pos"],
            held=frames[i]["held"], title=title,
            caption=frames[i]["caption"], damaged=frames[i]["damaged"]),
            frames=len(frames), interval=1000 // args.fps, repeat=True)
        plt.show()   # blocks until the window is closed
    else:
        path = animate_episode(f"{ensure_figures_dir()}/v2_policy_page{args.page}.gif",
                               show, frames, fps=args.fps, title=title)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
