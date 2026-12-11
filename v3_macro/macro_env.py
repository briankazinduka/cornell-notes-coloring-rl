"""V3: the same page, represented as words instead of cells.

A word is one contiguous run of same-colored characters -- one pen stroke. V2
spends exponential state on distinctions the task does not care about (half of
ACID colored, in 2^4 arrangements, when only left-to-right ones are reachable).
V3 drops them:

    V2 state: position (144) x held (2) x per-CELL mask (2^14) = 4,718,592
    V3 state: word site (5) x held (2) x per-WORD mask (2^4)   =       160

Actions become "go color word w" and "switch to color c", so one decision
replaces a dozen primitive moves. The episode is ~8 decisions long instead of
~1150 steps, which is what makes credit assignment easy here.

Deliberately NOT a different problem: travel is still charged per cell crossed,
pickups and color changes still cost what SPEC.md says, slips still happen, and
coloring a word with the wrong pen is still a legal-but-terrible action, so the
cliff survives. What goes away is only the bookkeeping of individual steps.

The interface matches `ColoringEnv`, so `agents.py` and `train.py` work against
it unchanged -- including reward shaping, which reads `env.mask`.
"""

import numpy as np

from env import (BLANK, COLOR_CHANGE_REWARD, N_COLORS, PICKUP_REWARD,
                 SLIP_PROB, STEP_REWARD, WRONG_COLOR_REWARD, make_page)


def find_words(page):
    """Split the page into pen strokes.

    A word is a horizontal run of adjacent cells sharing one target color.
    Returns a list of (row, first_col, last_col, color, length).
    """
    words = []
    for r in range(page.height):
        c = 0
        while c < page.width:
            color = page.targets[r, c]
            if color == BLANK:
                c += 1
                continue
            start = c
            # Extend while the color stays the same and the cells touch.
            while (c + 1 < page.width and page.targets[r, c + 1] == color):
                c += 1
            words.append((r, start, c, int(color), c - start + 1))
            c += 1
    return words


class MacroColoringEnv:
    """Word-level view of the coloring task.

    State is (where the pen is, color held, which words still need coloring).
    "Where the pen is" is 0 for the starting cell, or w+1 meaning "resting at
    the end of word w" -- the only places a stroke can begin or end.
    """

    def __init__(self, page, max_steps=200, start_rc=(0, 0), start_color=0,
                 slip_prob=SLIP_PROB, seed=None):
        self.page = page
        self.words = find_words(page)
        self.n_words = len(self.words)
        self.slip_prob = slip_prob
        self.rng = np.random.default_rng(seed)
        self.max_steps = max_steps
        self.start_rc = start_rc
        self.start_color = start_color

        # Actions: 0..n_words-1 color that word; the rest switch to that color.
        self.n_actions = self.n_words + N_COLORS
        self.n_sites = self.n_words + 1          # start cell, plus one per word
        self.full_mask = (1 << self.n_words) - 1
        self.n_states = self.n_sites * N_COLORS * (1 << self.n_words)
        self.n_color_cells = sum(w[4] for w in self.words)  # for reporting

        # Where a stroke starts and ends, as (row, col).
        self._site_pos = [start_rc]
        for (r, c0, c1, _, _) in self.words:
            self._site_pos.append((r, c1))       # pen rests at the word's end
        self._word_start = [(r, c0) for (r, c0, c1, _, _) in self.words]

        # Travel distance from every site to every word's first cell. The page
        # has no obstacles, so Manhattan distance is the true path length.
        self._dist = np.zeros((self.n_sites, self.n_words), dtype=np.int32)
        for i, (ra, ca) in enumerate(self._site_pos):
            for j, (rb, cb) in enumerate(self._word_start):
                self._dist[i, j] = abs(ra - rb) + abs(ca - cb)

        self.reset()

    # ---------- state helpers (same names as ColoringEnv) ----------

    def state(self):
        return (self.site, self.held, self.mask)

    def state_index(self, state):
        site, held, mask = state
        return (site * N_COLORS + held) * (1 << self.n_words) + mask

    @property
    def cost(self):
        return self.steps + 3 * self.pickups + 5 * self.color_changes

    def info(self):
        return {
            "steps": self.steps,
            "pickups": self.pickups,
            "color_changes": self.color_changes,
            "errors": self.errors,
            "cost": self.cost,
            "remaining": bin(self.mask).count("1"),   # words, not cells
            "decisions": self.decisions,
        }

    def reset(self):
        self.site = 0
        self.held = self.start_color
        self.mask = self.full_mask
        self.steps = 0          # primitive steps, so cost stays comparable
        self.pickups = 0
        self.color_changes = 0
        self.errors = 0
        self.decisions = 0      # macro actions taken
        self.damaged = {}
        self.done = False
        return self.state()

    # ---------- action legality ----------

    def legal_actions(self):
        """What the agent may CHOOSE. Slips ignore this (see `step`).

        Withheld: words already done, words needing a pen we are not holding,
        and switching to the color already in hand.
        """
        legal = []
        for w in range(self.n_words):
            if not (self.mask >> w) & 1:
                continue                      # already colored
            if self.words[w][3] != self.held:
                continue                      # would ruin the word on purpose
            legal.append(w)
        for c in range(N_COLORS):
            if c != self.held:
                legal.append(self.n_words + c)
        return np.array(legal, dtype=np.int64)

    # ---------- transition ----------

    def step(self, action):
        if self.done:
            raise RuntimeError("step() called after the episode ended; call reset()")

        # The slip happens first and is drawn over EVERY action, including ones
        # the legality mask refused -- reaching for the wrong pen, or starting
        # the wrong line. This is the only way a word gets spoiled.
        if self.rng.random() < self.slip_prob:
            action = int(self.rng.integers(self.n_actions))

        self.decisions += 1
        reward = 0.0

        if action >= self.n_words:
            target_color = action - self.n_words
            self.steps += 1
            reward += STEP_REWARD
            if target_color != self.held:
                self.held = target_color
                self.color_changes += 1
                reward += COLOR_CHANGE_REWARD
            # Switching to the pen already held costs the step and nothing else.
        else:
            w = action
            row, c0, c1, color, length = self.words[w]
            d = int(self._dist[self.site, w])

            if not (self.mask >> w) & 1:
                # Word already done: the agent walks there and lifts off again,
                # so every cell entered is a pickup.
                self.steps += d
                self.pickups += d
                reward += d * (STEP_REWARD + PICKUP_REWARD)
                self.site = w + 1
            else:
                # Travelling takes d moves; the last one enters the word's first
                # cell, so d-1 of them are pickups over blank page.
                travel = max(d - 1, 0)
                self.steps += travel + length
                self.pickups += travel
                reward += travel * (STEP_REWARD + PICKUP_REWARD)

                if color == self.held:
                    reward += length * STEP_REWARD
                    self.mask &= ~(1 << w)
                    self.damaged.pop(w, None)
                else:
                    # Wrong pen dragged across the whole word: every cell is
                    # spoiled, and the word still needs its real color.
                    self.errors += length
                    self.damaged[w] = self.held
                    reward += length * WRONG_COLOR_REWARD
                self.site = w + 1

        terminated = self.mask == 0
        truncated = (not terminated) and self.decisions >= self.max_steps
        self.done = terminated or truncated
        return self.state(), reward, terminated, truncated, self.info()


# ---------- exact baseline (160 states, so this is trivial) ----------

def build_model(env):
    """(next_state, reward) for every (executed action, state) pair."""
    n, A = env.n_states, env.n_actions
    next_state = np.zeros((A, n), dtype=np.int64)
    reward = np.zeros((A, n), dtype=np.float32)
    probe = MacroColoringEnv(env.page, max_steps=env.max_steps,
                             start_rc=env.start_rc, start_color=env.start_color,
                             slip_prob=0.0)          # slips handled analytically
    W = 1 << env.n_words
    for s in range(n):
        mask = s % W
        held = (s // W) % N_COLORS
        site = s // (W * N_COLORS)
        for a in range(A):
            probe.reset()
            probe.site, probe.held, probe.mask = site, held, mask
            st, r, _, _, _ = probe.step(a)
            next_state[a, s] = probe.state_index(st)
            reward[a, s] = r
    return next_state, reward


def value_iteration(env, gamma=1.0, theta=1e-6, max_sweeps=5000):
    """Exact optimum for the macro MDP."""
    next_state, reward = build_model(env)
    A = env.n_actions
    other = env.slip_prob / A
    same = (1.0 - env.slip_prob) + other

    W = 1 << env.n_words
    terminal = (np.arange(env.n_states) % W) == 0
    V = np.zeros(env.n_states, dtype=np.float64)

    total_r = reward.sum(axis=0)
    exp_reward = np.stack([other * total_r + (same - other) * reward[a]
                           for a in range(A)])

    for _ in range(max_sweeps):
        VN = V[next_state]
        VN[:, terminal] = 0.0
        pooled = VN.sum(axis=0)
        Q = exp_reward + gamma * (other * pooled + (same - other) * VN)
        V_new = Q.max(axis=0)
        V_new[terminal] = 0.0
        if np.abs(V_new - V).max() < theta:
            V = V_new
            break
        V = V_new

    VN = V[next_state]
    VN[:, terminal] = 0.0
    Q = exp_reward + gamma * (other * VN.sum(axis=0) + (same - other) * VN)
    return V, Q.argmax(axis=0).astype(np.int8)


if __name__ == "__main__":
    for page_id in range(3):
        page = make_page(page_id)
        env = MacroColoringEnv(page, seed=0)
        print(f"page {page_id}: {env.n_words} words "
              f"({', '.join(''.join(page.chars[r, c0:c1 + 1]) for r, c0, c1, _, _ in env.words)})"
              f"  {env.n_color_cells} cells")
        print(f"   states {env.n_states:,}   actions {env.n_actions}")
        V, policy = value_iteration(env)
        start = env.state_index((0, env.start_color, env.full_mask))
        print(f"   optimal value at start: {V[start]:.2f}")
