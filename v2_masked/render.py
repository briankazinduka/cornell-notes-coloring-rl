"""Rendering for the Cornell-notes coloring gridworld: static PNGs and episode GIFs.

Everything is written into figures/.
"""

import os

import matplotlib
# File-only by default. Set CORNELL_LIVE=1 before importing to keep the native
# backend so a window can open instead.
if os.environ.get("CORNELL_LIVE") != "1":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle

from env import BLANK, RED, GREEN, COLOR_NAMES


def _repo_path(name):
    """Resolve a shared output folder against the repo root, not the cwd.

    Each version lives in its own directory, but results and figures are shared,
    so a bare relative path would scatter them into v2_masked/, v3_macro/, ...
    """
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(os.path.dirname(here), name)


FIGURES_DIR = _repo_path("figures")

# Ink colors for drawing. UNCOLORED is what a cell that still needs color looks
# like: the character is printed on the page but no one has colored it yet.
INK = {RED: "#c0392b", GREEN: "#1e8449"}
UNCOLORED = "#b0b0b0"
PAPER = "#fcfcf7"
GRID_INK = "#d9d9d9"   # survives GIF quantisation; #ececec did not
RULE = "#c8b8a0"


def ensure_figures_dir():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    return FIGURES_DIR


def draw_page(ax, env, mask, pos=None, held=None, title=None, caption=None,
              damaged=None):
    """Draw one page state onto `ax`.

    mask    -- the "still needs color" bitmask; pass 0 to show the finished page
    pos     -- agent position index, or None to hide the marker
    held    -- held color, only used for the title text
    damaged -- {position: color} for cells carrying the wrong ink
    """
    page = env.page
    ax.clear()
    ax.set_xlim(0, env.width)
    ax.set_ylim(env.height, 0)  # row 0 at the top, like a real page
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), env.width, env.height, facecolor=PAPER, zorder=0))

    # Cornell rules: the vertical cue/notes divider and a horizontal header line.
    ax.plot([page.divider_col, page.divider_col], [0, env.height],
            color=RULE, linewidth=1.2, zorder=1)
    ax.plot([0, env.width], [1, 1], color=RULE, linewidth=1.2, zorder=1)

    # Faint cell grid, so it is obvious this is a gridworld and not a text box.
    # #ececec was too close to the paper color to survive GIF palette
    # quantisation -- it vanished in animations while showing in PNGs. This is
    # dark enough to survive and still read as recessive.
    for r in range(env.height + 1):
        ax.plot([0, env.width], [r, r], color=GRID_INK, linewidth=0.5, zorder=0)
    for c in range(env.width + 1):
        ax.plot([c, c], [0, env.height], color=GRID_INK, linewidth=0.5, zorder=0)

    # The printed characters, each in whatever color it currently carries.
    for r in range(env.height):
        for c in range(env.width):
            ch = page.chars[r, c]
            if ch == " ":
                continue
            color = env.cell_color(r, c, mask)
            # A spoiled cell still needs its real color, so the mask says
            # "uncolored" -- but it visibly carries the wrong ink until fixed.
            if damaged:
                color = damaged.get(r * env.width + c, color)
            ax.text(c + 0.5, r + 0.5, ch,
                    ha="center", va="center",
                    family="monospace", fontsize=11, fontweight="bold",
                    color=UNCOLORED if color == BLANK else INK[color], zorder=2)

    # The agent: a box around the cell it is standing on.
    if pos is not None:
        r, c = env.pos_rc(pos)
        edge = INK[held] if held is not None else "#333333"
        ax.add_patch(Rectangle((c, r), 1, 1, fill=False,
                               edgecolor=edge, linewidth=2.0, zorder=3))

    if title:
        ax.set_title(title, fontsize=10, family="monospace")
    if caption:
        ax.text(0, env.height + 0.55, caption,
                ha="left", va="top", family="monospace", fontsize=8, color="#444444")


def save_page_png(path, env, mask, pos=None, held=None, title=None, caption=None,
                  damaged=None):
    """Write a single page state to a PNG."""
    fig, ax = plt.subplots(figsize=(9, 3.0))
    draw_page(ax, env, mask, pos=pos, held=held, title=title, caption=caption,
              damaged=damaged)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def save_target_png(path, env, title=None):
    """Write the answer key: every cell shown in its target color."""
    return save_page_png(path, env, mask=0, title=title)


def animate_episode(path, env, frames, fps=4, title=None):
    """Write an animated GIF of one episode.

    frames -- list of dicts with keys: mask, pos, held, caption
    """
    fig, ax = plt.subplots(figsize=(9, 3.2))

    def update(i):
        f = frames[i]
        draw_page(ax, env, f["mask"], pos=f["pos"], held=f["held"],
                  title=title, caption=f["caption"], damaged=f.get("damaged"))

    anim = FuncAnimation(fig, update, frames=len(frames), interval=1000 // fps)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return path


def caption_for(step, held, reward, info):
    """One line of status text for a GIF frame."""
    return (f"step {step:3d}  held={COLOR_NAMES[held]:<5s}  r={reward:+5d}  "
            f"cost={info['cost']:4d}  pickups={info['pickups']:3d}  "
            f"changes={info['color_changes']:2d}  errors={info['errors']:2d}  "
            f"left={info['remaining']:2d}")
