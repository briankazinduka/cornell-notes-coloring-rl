"""V1 Cornell-notes coloring gridworld.

See SPEC.md. V1 = two colors (red = key term, green = definition), a page about
24 wide by 6 tall, two term/definition pairs with the term and the definition on
different lines.

State is (position, held color, set of cells still needing color). The printed
characters are environment content: they are fixed before the episode starts and
are NOT part of the state.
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

# Pen slip. With this probability the action that actually happens is drawn
# uniformly from ALL actions, including the intended one and including actions
# the legality mask would have forbidden. Modelled on the four-rooms gridworld.
# This is what lets a careless pen change ruin a word: the agent meant to swap
# pens, its hand kept moving, and the wrong ink went down.
SLIP_PROB = 0.1

# Word bank for V1 pages: 3-letter terms, 3- or 4-letter definitions, so that a
# two-pair page needs at most 14 cells colored. The state space is
# n_cells * N_COLORS * 2**(cells needing color), so that exponent is the only
# number that really controls how big the tables get.
WORD_PAIRS = [
    # Ordered so that consecutive two-pair slices give pages with DIFFERENT
    # layouts. The previous bank was all 3+4 words, so pages 0, 1 and 4 came out
    # as the same MDP: different letters, identical target arrays -- and letters
    # are not part of the state. Lengths now vary, giving 14/13/12/11/10 cells.
    ("DNA", "ACID"), ("RNA", "BASE"),   # page 0 -> 14 cells
    ("ION", "SALT"), ("GAS", "AIR"),    # page 1 -> 13 cells
    ("FAT", "OIL"), ("SUM", "ADD"),     # page 2 -> 12 cells
    ("PH", "LOW"), ("KEY", "MAP"),      # page 3 -> 11 cells
    ("ML", "VOL"), ("AI", "BOT"),       # page 4 -> 10 cells
]


class Page:
    """A printed page: the characters, their target colors, and the layout."""

    def __init__(self, chars, targets, divider_col, pairs):
        self.chars = chars            # 2-D array of single characters, ' ' = empty
        self.targets = targets        # 2-D array of RED / GREEN / BLANK
        self.divider_col = divider_col  # Cornell cue/notes divider, for rendering
        self.pairs = pairs            # [(term, definition), ...], for printing
        self.height, self.width = chars.shape


def make_page(page_id, width=24, height=6, n_pairs=2):
    """Build one page. Deterministic: the same page_id always gives the same page.

    Cornell layout: key terms live in the narrow cue column on the left, their
    definitions in the wider notes column on the right, one row below the term.

    Pair i occupies rows 1+2i and 2+2i, so n_pairs pairs need 2*n_pairs+1 rows.
    The page grows if asked for more pairs than fit (this used to raise
    IndexError for n_pairs=3 on the default 6-row page). Two pairs still give
    exactly 6 rows, so existing V1/V2 pages are unchanged.
    """
    height = max(height, 2 * n_pairs + 1)
    longest = max(len(d) for _, d in WORD_PAIRS)
    if width < (width // 3) + 3 + longest:
        raise ValueError(f"width {width} too narrow: the notes column needs "
                         f"{(width // 3) + 3 + longest} columns")
    chars = np.full((height, width), " ", dtype="<U1")
    targets = np.full((height, width), BLANK, dtype=np.int8)

    # Layout scales with the page instead of being hardcoded. At the default
    # width of 24 these give 8 / 2 / 11, the values that were hardcoded before,
    # so existing pages are byte-identical.
    divider_col = width // 3   # vertical rule between cue column and notes
    term_col = 2               # left margin inside the cue column
    def_col = divider_col + 3  # left margin inside the notes column

    # Pages take consecutive, non-overlapping slices of the word bank, so the
    # five V1 pages share no words. Ten pairs at two per page covers page_id
    # 0-4 exactly; larger ids wrap around and start repeating pages.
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
    """The gridworld itself. Plain Python class, no Gymnasium.

    Reward rules (SPEC.md, with the V1 simplifications agreed with the user):
      - every action costs STEP_REWARD;
      - moving into a cell that still needs color while holding the matching
        color colors that cell (no surcharge);
      - moving into a cell that still needs color while holding the wrong color
        is WRONG_COLOR_REWARD and ends the episode;
      - moving into any other cell (blank target, or already colored) is a
        pickup: no coloring, PICKUP_REWARD surcharge;
      - moving off the grid leaves the position unchanged;
      - changing color costs COLOR_CHANGE_REWARD on top of the step.
    """

    def __init__(self, page, max_steps=500, start_rc=(0, 0), start_color=RED,
                 slip_prob=SLIP_PROB, seed=None):
        self.page = page
        self.slip_prob = slip_prob
        # The environment's own randomness (slips), kept separate from whatever
        # RNG an agent uses for exploration so runs stay reproducible.
        self.rng = np.random.default_rng(seed)
        self.height = page.height
        self.width = page.width
        self.n_cells = self.height * self.width
        self.max_steps = max_steps
        self.start_rc = start_rc
        self.start_color = start_color

        # The cells that need color, in row-major order. Bit i of the "remaining"
        # mask stands for color_cells[i]. Margins, spaces and blank-target cells
        # are deliberately absent: they never enter the state.
        rows, cols = np.nonzero(page.targets != BLANK)
        self.color_cells = list(zip(rows.tolist(), cols.tolist()))
        self.n_color_cells = len(self.color_cells)

        # Reverse lookup, -1 where a cell needs no color. Lets step() find a
        # cell's bit in one array read instead of searching the list.
        self.cell_bit = np.full((self.height, self.width), -1, dtype=np.int32)
        for bit, (r, c) in enumerate(self.color_cells):
            self.cell_bit[r, c] = bit

        # For every position and move action, precompute where that move lands:
        #   (new_pos, bit, target)
        # bit == -2 means the move leaves the grid (stay put, no pickup);
        # bit == -1 means an on-grid cell that never needs color;
        # bit >= 0 is that cell's index in the remaining-mask.
        # Precomputed because legal_actions() and step() run on every single
        # step, and numpy scalar indexing there dominated the training loop.
        self._moves = []
        for pos in range(self.n_cells):
            pr, pc = divmod(pos, self.width)
            row = []
            for a in (UP, DOWN, LEFT, RIGHT):
                dr, dc = MOVES[a]
                nr, nc = pr + dr, pc + dc
                if 0 <= nr < self.height and 0 <= nc < self.width:
                    row.append((nr * self.width + nc,
                                int(self.cell_bit[nr, nc]),
                                int(page.targets[nr, nc])))
                else:
                    row.append((pos, -2, BLANK))
            self._moves.append(row)

        self.full_mask = (1 << self.n_color_cells) - 1  # every cell still needs color
        self.n_states = self.n_cells * N_COLORS * (1 << self.n_color_cells)

        self.reset()

    # ---------- state helpers ----------

    def pos_index(self, r, c):
        """Flatten a (row, col) into a single position number."""
        return r * self.width + c

    def pos_rc(self, pos):
        """Inverse of pos_index."""
        return divmod(pos, self.width)

    def state_index(self, state):
        """Flatten a state into one integer, so tables can be dense numpy arrays."""
        pos, held, mask = state
        return (pos * N_COLORS + held) * (1 << self.n_color_cells) + mask

    def state(self):
        return (self.pos, self.held, self.mask)

    def cell_color(self, r, c, mask):
        """Current color of a cell under `mask`, or BLANK if it is not colored.

        A cell that needs color shows its target color exactly when its bit has
        been cleared, because any wrong color ends the episode.
        """
        bit = self.cell_bit[r, c]
        if bit < 0:
            return BLANK
        if (mask >> bit) & 1:
            return BLANK  # still needs color
        return int(self.page.targets[r, c])

    # ---------- episode ----------

    def reset(self):
        r, c = self.start_rc
        self.pos = self.pos_index(r, c)
        self.held = self.start_color
        self.mask = self.full_mask
        self.steps = 0
        self.pickups = 0
        self.color_changes = 0
        self.errors = 0
        # Cells currently carrying the wrong ink, as (row, col) -> color applied.
        # Rendering only: a spoiled cell still needs its correct color, so the
        # dynamics already capture it through the remaining-mask bit.
        self.damaged = {}
        self.done = False
        return self.state()

    @property
    def cost(self):
        """The grading cost from SPEC.md: steps + 3 x pickups + 5 x color changes."""
        return self.steps + 3 * self.pickups + 5 * self.color_changes

    def info(self):
        return {
            "steps": self.steps,
            "pickups": self.pickups,
            "color_changes": self.color_changes,
            "errors": self.errors,
            "cost": self.cost,
            "remaining": bin(self.mask).count("1"),
        }

    def legal_actions(self):
        """Actions the agent is allowed to CHOOSE from the current state.

        A move that would put the wrong ink on a cell is withheld: the agent can
        see the page, so it never ruins a word on purpose. Slips ignore this mask
        entirely (see `step`), which is the only way a cell gets spoiled.
        """
        mask, held = self.mask, self.held
        legal = []
        for a, (_, bit, target) in enumerate(self._moves[self.pos]):
            if bit >= 0 and (mask >> bit) & 1 and target != held:
                continue  # would spoil the cell, so it is not offered
            legal.append(a)  # off-grid moves stay legal: wasteful, not harmful
        legal.append(CHANGE_COLOR)  # always available
        return np.array(legal, dtype=np.int64)

    def step(self, action):
        if self.done:
            raise RuntimeError("step() called after the episode ended; call reset()")

        # The pen slips before anything else happens. The replacement is drawn
        # over every action, so it can produce a move the legality mask refused.
        if self.rng.random() < self.slip_prob:
            action = int(self.rng.integers(N_ACTIONS))

        self.steps += 1
        reward = STEP_REWARD

        if action == CHANGE_COLOR:
            # With two colors there is only one other color to switch to.
            self.held = (self.held + 1) % N_COLORS
            self.color_changes += 1
            reward += COLOR_CHANGE_REWARD
        else:
            new_pos, bit, target = self._moves[self.pos][action]

            if bit == -2:
                pass  # off the grid: the agent stays put and just pays the step
            else:
                self.pos = new_pos
                needs_color = bit >= 0 and (self.mask >> bit) & 1

                if not needs_color:
                    # Blank target or already colored: a pen lift, nothing drawn.
                    self.pickups += 1
                    reward += PICKUP_REWARD
                elif target == self.held:
                    self.mask &= ~(1 << bit)  # clear the bit: this cell is done
                    self.damaged.pop(new_pos, None)  # going over it fixes it
                else:
                    # Wrong ink. Non-terminal: the page is spoiled a little but
                    # the cell still needs its correct color, so its bit stays
                    # set and the agent can go back over it with the right pen.
                    self.errors += 1
                    self.damaged[new_pos] = self.held  # keyed by position
                    reward = WRONG_COLOR_REWARD  # replaces the step cost

        terminated = self.mask == 0  # page finished

        truncated = (not terminated) and self.steps >= self.max_steps
        self.done = terminated or truncated
        return self.state(), reward, terminated, truncated, self.info()
