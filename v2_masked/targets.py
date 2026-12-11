"""Write the answer key of each evaluated page as a PNG.

    python3 targets.py      # figures/v2_page{0..4}_target.png

These are the five pages train.py --protocol evaluates (current word bank).
The older figures/v1_page*_target.png files show V1's word bank instead.
"""

from env import ColoringEnv, make_page
from render import ensure_figures_dir, save_target_png


def main():
    figures = ensure_figures_dir()
    for page_id in range(5):
        env = ColoringEnv(make_page(page_id), seed=0)
        words = ", ".join(f"{t}/{d}" for t, d in env.page.pairs)
        title = f"page {page_id} target ({env.n_color_cells} cells): {words}"
        path = save_target_png(f"{figures}/v2_page{page_id}_target.png", env,
                               title=title)
        print("wrote", path)


if __name__ == "__main__":
    main()
