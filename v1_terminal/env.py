"""V1 Cornell-notes coloring gridworld -- RECONSTRUCTED.

See ../README.md: this is the FIRST version of the environment, in which
coloring a cell with the wrong pen ends the episode immediately, exactly as
SPEC.md originally specified. It is kept because its failure is a result worth
reporting, not because it works.

RECONSTRUCTION NOTE. The project had no version control until 2026-11-26, and
this file was edited in place to become the V2 environment. What follows was
rebuilt from the recorded changes (see ../docs/PROGRESS_2026-11-12.md, which
documents the behaviour, and PROGRESS_2026-11-21.md section 1, which lists
every edit that turned V1 into V2). It reproduces V1's behaviour; it is not the
original bytes.

What makes this version unlearnable:
  - a single wrong-colored cell ends the episode and discards all progress;
  - the agent cannot see the target coloring, so the only way to discover that
    ACID is green is to walk into it holding red and die;
  - therefore almost the entire sample budget is spent rediscovering the answer
    key rather than learning an efficient route.
Measured: 296/300 random episodes ended in a wrong-color reset, 0/300 pages
were ever completed.

State is (position, held color, set of cells still needing color). The printed
characters are environment content: fixed before the episode, never part of
the state.
"""

import numpy as np

# Colors. BLANK is a target value only -- the agent never "holds" blank.
RED = 0
GREEN = 1
BLANK = -1

N_COLORS = 2
COLOR_NAMES = ["red", "green"]

# Actions.
UP = 0
DOWN = 1
LEFT = 2
RIGHT = 3
CHANGE_COLOR = 4
N_ACTIONS = 5
ACTION_NAMES = ["up", "down", "left", "right", "change color"]

# Row/column offset for each move action, indexed by the action number above.
MOVES = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}

# Rewards, from SPEC.md.
STEP_REWARD = -1
PICKUP_REWARD = -3
COLOR_CHANGE_REWARD = -5
WRONG_COLOR_REWARD = -100

# Word bank: 3-letter terms, 3- or 4-letter definitions, so a two-pair page
# needs at most 14 cells colored. The state space is
# n_cells * N_COLORS * 2**(cells needing color), so that exponent is the only
# number that really controls how big the tables get.
WORD_PAIRS = [
    ("DNA", "ACID"), ("RNA", "BASE"), ("ION", "SALT"), ("ATP", "FUEL"),
    ("GAS", "AIR"), ("FAT", "OIL"), ("MAP", "PLAN"), ("SUM", "ADD"),
    ("ARC", "BEND"), ("KEY", "CODE"),
]


class Page:
    """A printed page: the characters, their target colors, and the layout."""

    def __init__(self, chars, targets, divider_col, pairs):
        self.chars = chars              # 2-D array of single chars, ' ' = empty
        self.targets = targets          # 2-D array of RED / GREEN / BLANK
        self.divider_col = divider_col  # Cornell cue/notes divider, for rendering
        self.pairs = pairs              # [(term, definition), ...]
        self.height, self.width = chars.shape


def make_page(page_id, width=24, height=6, n_pairs=2):
    """Build one V1 page. Deterministic: same page_id always gives the same page.

    Cornell layout: key terms live in the narrow cue column on the left, their
    definitions in the wider notes column on the right, one row below the term.
    """
    chars = np.full((height, width), " ", dtype="<U1")
    targets = np.full((height, width), BLANK, dtype=np.int8)

    divider_col = 8      # vertical rule between the cue column and the notes
    term_col = 2         # left margin inside the cue column
    def_col = 11         # left margin inside the notes column

    # Pages take consecutive, non-overlapping slices of the word bank, so the
    # five V1 pages share no words.
    start = (n_pairs * page_id) % len(WORD_PAIRS)
    pairs = [WORD_PAIRS[(start + k) % len(WORD_PAIRS)] for k in range(n_pairs)]

    for i, (term, definition) in enumerate(pairs):
        # Pair i occupies rows (1 + 2i) and (2 + 2i), leaving row 0 as a margin.
        term_row = 1 + 2 * i
        def_row = term_row + 1
        for j, ch in enumerate(term):
            chars[term_row, term_col + j] = ch
            targets[term_row, term_col + j] = RED
        for j, ch in enumerate(definition):
            chars[def_row, def_col + j] = ch
            targets[def_row, def_col + j] = GREEN

    return Page(chars, targets, divider_col, pairs)


class ColoringEnv:
    """The V1 gridworld. Plain Python class, no Gymnasium.

    Reward rules, exactly as SPEC.md states them:
      - every action costs STEP_REWARD;
      - moving into a cell that still needs color while holding the matching
        color colors that cell;
      - moving into a cell that still needs color while holding the wrong color
        is WRONG_COLOR_REWARD and ENDS THE EPISODE;
      - moving into any other cell is a pickup;
      - moving off the grid leaves the position unchanged;
      - changing color costs COLOR_CHANGE_REWARD on top of the step.

    There is no legality mask and no pen slip. Both arrived in V2.
    """

    def __init__(self, page, max_steps=500, start_rc=(0, 0), start_color=RED):
        self.page = page
        self.height = page.height
        self.width = page.width
        self.n_cells = self.height * self.width
        self.max_steps = max_steps
        self.start_rc = start_rc
        self.start_color = start_color

        # Cells that need color, row-major. Bit i of the "remaining" mask stands
        # for color_cells[i]. Margins, spaces and blank-target cells are
        # deliberately absent: they never enter the state.
        rows, cols = np.nonzero(page.targets != BLANK)
        self.color_cells = list(zip(rows.tolist(), cols.tolist()))
        self.n_color_cells = len(self.color_cells)

        self.cell_bit = np.full((self.height, self.width), -1, dtype=np.int32)
        for bit, (r, c) in enumerate(self.color_cells):
            self.cell_bit[r, c] = bit

        self.full_mask = (1 << self.n_color_cells) - 1
        self.n_states = self.n_cells * N_COLORS * (1 << self.n_color_cells)
        self.reset()

    def pos_index(self, r, c):
        return r * self.width + c

    def pos_rc(self, pos):
        return divmod(pos, self.width)

    def state_index(self, state):
        pos, held, mask = state
        return (pos * N_COLORS + held) * (1 << self.n_color_cells) + mask

    def state(self):
        return (self.pos, self.held, self.mask)

    def cell_color(self, r, c, mask):
        """Current color of a cell, or BLANK if not colored yet.

        A cell that needs color shows its target exactly when its bit has been
        cleared, because any wrong color ends the episode.
        """
        bit = self.cell_bit[r, c]
        if bit < 0:
            return BLANK
        if (mask >> bit) & 1:
            return BLANK
        return int(self.page.targets[r, c])

    def reset(self):
        r, c = self.start_rc
        self.pos = self.pos_index(r, c)
        self.held = self.start_color
        self.mask = self.full_mask
        self.steps = 0
        self.pickups = 0
        self.color_changes = 0
        self.wrong_color = False
        self.done = False
        return self.state()

    @property
    def cost(self):
        """SPEC.md's grading cost: steps + 3 x pickups + 5 x color changes."""
        return self.steps + 3 * self.pickups + 5 * self.color_changes

    def info(self):
        return {
            "steps": self.steps,
            "pickups": self.pickups,
            "color_changes": self.color_changes,
            "wrong_color": self.wrong_color,
            "cost": self.cost,
            "remaining": bin(self.mask).count("1"),
        }

    def step(self, action):
        if self.done:
            raise RuntimeError("step() called after the episode ended; call reset()")

        self.steps += 1
        reward = STEP_REWARD
        terminated = False

        if action == CHANGE_COLOR:
            self.held = (self.held + 1) % N_COLORS
            self.color_changes += 1
            reward += COLOR_CHANGE_REWARD
        else:
            dr, dc = MOVES[action]
            r, c = self.pos_rc(self.pos)
            nr, nc = r + dr, c + dc

            if not (0 <= nr < self.height and 0 <= nc < self.width):
                pass  # off the grid: the agent stays put and just pays the step
            else:
                self.pos = self.pos_index(nr, nc)
                bit = self.cell_bit[nr, nc]
                needs_color = bit >= 0 and (self.mask >> bit) & 1

                if not needs_color:
                    self.pickups += 1
                    reward += PICKUP_REWARD
                elif self.page.targets[nr, nc] == self.held:
                    self.mask &= ~(1 << bit)
                else:
                    # THE DEFINING V1 RULE: one wrong cell ends everything.
                    self.wrong_color = True
                    reward = WRONG_COLOR_REWARD
                    terminated = True

        if self.mask == 0:
            terminated = True  # page finished

        truncated = (not terminated) and self.steps >= self.max_steps
        self.done = terminated or truncated
        return self.state(), reward, terminated, truncated, self.info()
