"""Tabular agents: Expected SARSA and Double Q-learning.

Expected SARSA   -- Sutton & Barto section 6.6
Double Q-learning -- Sutton & Barto section 6.7

Both work over a MASKED action set: `env.legal_actions()` withholds moves that
would put the wrong ink on a cell, so the agent never spoils a word on purpose.
Every method here therefore takes the legal actions for the state it is given.

Q is indexed by the action the agent CHOSE, not by whatever the pen slip
actually executed. The slip belongs to the environment's transition dynamics,
so the value of choosing "change color" already includes the chance that the
hand keeps moving instead.
"""

import numpy as np

from env import N_ACTIONS

ALPHA = 0.1      # step size
EPSILON = 0.1    # exploration rate, constant (no annealing)
GAMMA = 1.0      # undiscounted: episodic task, and the graded cost is a plain sum


def greedy_action(q_row, legal, rng):
    """Highest-valued legal action for one state, ties broken at random.

    Random tie-breaking matters here because Q starts at all zeros, so early on
    every action ties and a fixed argmax would always pick the same one.
    """
    values = q_row[legal]
    top = values.max()
    best = np.flatnonzero(values == top)
    if len(best) == 1:          # the usual case once values separate
        return int(legal[best[0]])
    return int(legal[best[rng.integers(len(best))]])


def epsilon_greedy_probs(q_row, legal, epsilon):
    """Probability of each LEGAL action under the epsilon-greedy policy."""
    n = len(legal)
    probs = np.full(n, epsilon / n)
    values = q_row[legal]
    best = np.flatnonzero(values == values.max())
    probs[best] += (1.0 - epsilon) / len(best)  # ties split the greedy share
    return probs


class ExpectedSarsaAgent:
    """On-policy TD control. The target averages over the policy at s'."""

    def __init__(self, n_states, alpha=ALPHA, epsilon=EPSILON, gamma=GAMMA, seed=0):
        # float32 halves the memory: a 14-cell page is 4.7M states, so float64
        # would cost 189 MB for this one table.
        self.Q = np.zeros((n_states, N_ACTIONS), dtype=np.float32)
        self.alpha = alpha
        self.epsilon = epsilon
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)

    def act(self, s, legal):
        """Epsilon-greedy over the legal actions."""
        if self.rng.random() < self.epsilon:
            return int(legal[self.rng.integers(len(legal))])
        return greedy_action(self.Q[s], legal, self.rng)

    def greedy(self, s, legal):
        """No exploration. Used for frozen-policy evaluation."""
        return greedy_action(self.Q[s], legal, self.rng)

    def update(self, s, a, r, s_next, legal_next, terminated):
        """Q[s,a] += alpha * (r + gamma * E_pi[Q[s',.]] - Q[s,a]).

        `terminated` is the page being finished. Truncation by the step limit is
        deliberately NOT passed here: a truncated episode still has a future, so
        its target bootstraps as normal.
        """
        target = r
        if not terminated:
            probs = epsilon_greedy_probs(self.Q[s_next], legal_next, self.epsilon)
            expected = float(np.dot(probs, self.Q[s_next][legal_next]))
            target += self.gamma * expected
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])


class DoubleQAgent:
    """Off-policy TD control with two tables, to cancel maximization bias.

    One table picks the best next action, the other supplies its value, so the
    same noisy estimate is never used for both jobs.
    """

    def __init__(self, n_states, alpha=ALPHA, epsilon=EPSILON, gamma=GAMMA, seed=0):
        self.Q1 = np.zeros((n_states, N_ACTIONS), dtype=np.float32)
        self.Q2 = np.zeros((n_states, N_ACTIONS), dtype=np.float32)
        self.alpha = alpha
        self.epsilon = epsilon
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)

    def act(self, s, legal):
        if self.rng.random() < self.epsilon:
            return int(legal[self.rng.integers(len(legal))])
        return greedy_action(self.Q1[s] + self.Q2[s], legal, self.rng)

    def greedy(self, s, legal):
        # Behaviour uses the sum of both tables, as in Sutton & Barto 6.7.
        return greedy_action(self.Q1[s] + self.Q2[s], legal, self.rng)

    def update(self, s, a, r, s_next, legal_next, terminated):
        # Coin flip decides which table gets updated this step.
        if self.rng.random() < 0.5:
            Qa, Qb = self.Q1, self.Q2
        else:
            Qa, Qb = self.Q2, self.Q1

        target = r
        if not terminated:
            # Qa chooses the next action, Qb values it.
            a_star = greedy_action(Qa[s_next], legal_next, self.rng)
            target += self.gamma * Qb[s_next, a_star]
        Qa[s, a] += self.alpha * (target - Qa[s, a])


AGENTS = {"esarsa": ExpectedSarsaAgent, "doubleq": DoubleQAgent}
