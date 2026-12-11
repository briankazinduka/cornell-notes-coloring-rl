"""Exact value iteration for V1 pages.

Gives the optimum that SPEC.md's cost-gap metric is measured against, and the
ground truth for deciding whether a learned policy is good or broken.

The whole model is built vectorised over states: for each of the 5 actions that
can actually EXECUTE, one array holds the next state and one holds the reward,
for every state at once. A pen slip means the executed action is not always the
chosen one, so Q(s, a) averages those arrays with the slip weights.

Only feasible for V1 by design (SPEC.md). A 14-cell page is 4.7M states.
"""

import numpy as np

from env import (BLANK, CHANGE_COLOR, COLOR_CHANGE_REWARD, MOVES, N_ACTIONS,
                 N_COLORS, PICKUP_REWARD, STEP_REWARD, WRONG_COLOR_REWARD,
                 ColoringEnv, make_page)


def slip_weights(slip_prob):
    """P(executed action | chosen action), as (same, other).

    The slip redraws uniformly over ALL actions including the intended one, so
    the intended action keeps a share of the slip probability too.
    """
    other = slip_prob / N_ACTIONS
    same = (1.0 - slip_prob) + other
    return same, other


def build_model(env):
    """Return (next_state, reward) arrays, one pair per EXECUTED action.

    Each is shape (N_ACTIONS, n_states). Everything is computed for all states
    simultaneously; there is no per-state Python loop.
    """
    n = env.n_states
    bits = env.n_color_cells
    M = 1 << bits  # number of distinct remaining-masks

    s = np.arange(n, dtype=np.int64)
    mask = s % M
    ph = s // M
    held = (ph % N_COLORS).astype(np.int64)
    pos = ph // N_COLORS
    row, col = pos // env.width, pos % env.width

    next_state = np.zeros((N_ACTIONS, n), dtype=np.int64)
    reward = np.zeros((N_ACTIONS, n), dtype=np.float32)

    for a in range(N_ACTIONS):
        if a == CHANGE_COLOR:
            new_held = (held + 1) % N_COLORS
            next_state[a] = (pos * N_COLORS + new_held) * M + mask
            reward[a] = STEP_REWARD + COLOR_CHANGE_REWARD
            continue

        dr, dc = MOVES[a]
        nr, nc = row + dr, col + dc
        on_grid = (nr >= 0) & (nr < env.height) & (nc >= 0) & (nc < env.width)
        # Clip before indexing so off-grid rows/cols stay in range; their
        # results are discarded by `on_grid` below.
        cr, cc = np.clip(nr, 0, env.height - 1), np.clip(nc, 0, env.width - 1)

        bit = env.cell_bit[cr, cc].astype(np.int64)
        target = env.page.targets[cr, cc].astype(np.int64)
        is_color_cell = bit >= 0
        safe_bit = np.maximum(bit, 0)  # -1 would be an invalid shift
        still_needs = is_color_cell & (((mask >> safe_bit) & 1) == 1)

        correct = still_needs & (target == held)
        spoils = still_needs & (target != held)
        pickup = on_grid & ~still_needs  # blank target, or already coloured

        new_pos = np.where(on_grid, cr * env.width + cc, pos)
        # Colouring correctly clears that cell's bit; a spoiled cell keeps its
        # bit, because it still needs the right colour applied over the top.
        new_mask = np.where(on_grid & correct, mask & ~(1 << safe_bit), mask)

        r = np.full(n, float(STEP_REWARD), dtype=np.float32)
        r[pickup] = STEP_REWARD + PICKUP_REWARD
        r[on_grid & spoils] = WRONG_COLOR_REWARD  # replaces the step cost

        next_state[a] = (new_pos * N_COLORS + held) * M + new_mask
        reward[a] = r

    return next_state, reward


def value_iteration(env, gamma=1.0, theta=1e-4, max_sweeps=10_000, verbose=True):
    """Exact VI. Returns (V, greedy_policy)."""
    next_state, reward = build_model(env)
    same, other = slip_weights(env.slip_prob)

    n = env.n_states
    M = 1 << env.n_color_cells
    terminal = (np.arange(n, dtype=np.int64) % M) == 0  # nothing left to colour

    V = np.zeros(n, dtype=np.float32)
    # Expected immediate reward and expected next-state value are both averages
    # over which action actually executes, so precompute the reward part once.
    exp_reward = np.empty((N_ACTIONS, n), dtype=np.float32)
    total = reward.sum(axis=0)
    for a in range(N_ACTIONS):
        exp_reward[a] = other * total + (same - other) * reward[a]

    for sweep in range(max_sweeps):
        # Bootstrapped value of each executed action, shared by all choices.
        VN = V[next_state]                      # (N_ACTIONS, n)
        VN[:, terminal] = 0.0                   # no value beyond a finished page
        pooled = VN.sum(axis=0)
        Q = exp_reward + gamma * (other * pooled + (same - other) * VN)
        V_new = Q.max(axis=0)
        V_new[terminal] = 0.0

        delta = float(np.abs(V_new - V).max())
        V = V_new
        if verbose and (sweep % 25 == 0 or delta < theta):
            print(f"  sweep {sweep:4d}  delta {delta:.6f}")
        if delta < theta:
            break

    VN = V[next_state]
    VN[:, terminal] = 0.0
    pooled = VN.sum(axis=0)
    Q = exp_reward + gamma * (other * pooled + (same - other) * VN)
    policy = Q.argmax(axis=0).astype(np.int8)
    return V, policy


def rollout(env, policy, n_episodes=200, epsilon=0.0, seed=0):
    """Run a fixed policy and measure what SPEC.md actually grades.

    epsilon > 0 makes this the epsilon-greedy reset floor: how often even the
    optimal policy spoils a cell purely because of exploration and slips.
    """
    rng = np.random.default_rng(seed)
    costs, all_costs, errors, completed = [], [], [], 0
    for _ in range(n_episodes):
        env.reset()
        while True:
            s = env.state_index(env.state())
            if epsilon > 0 and rng.random() < epsilon:
                a = int(rng.choice(env.legal_actions()))
            else:
                a = int(policy[s])
            _, _, terminated, truncated, info = env.step(a)
            if terminated or truncated:
                break
        errors.append(info["errors"])
        all_costs.append(info["cost"])
        if info["remaining"] == 0:
            completed += 1
            costs.append(info["cost"])
    return {
        "mean_cost": float(np.mean(costs)) if costs else float("nan"),
        # Unbiased companion: every episode counted, truncated ones at the cost
        # they ran up. This is what a learned policy must be compared against
        # unless its completion rate is ~100%.
        "cost_all": float(np.mean(all_costs)),
        "mean_errors": float(np.mean(errors)),
        "completion_rate": completed / n_episodes,
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--page", type=int, default=2)
    ap.add_argument("--pairs", type=int, default=2)
    ap.add_argument("--episodes", type=int, default=200)
    args = ap.parse_args()

    page = make_page(args.page, n_pairs=args.pairs)
    env = ColoringEnv(page, seed=0)
    print(f"page {args.page} ({args.pairs} pairs): {env.n_color_cells} cells, "
          f"{env.n_states:,} states")

    V, policy = value_iteration(env)
    start = env.state_index((env.pos_index(*env.start_rc), env.start_color,
                             env.full_mask))
    print(f"optimal value at start: {V[start]:.2f}")

    greedy = rollout(env, policy, args.episodes, epsilon=0.0, seed=1)
    print(f"VI policy          : cost {greedy['mean_cost']:.1f}  "
          f"errors {greedy['mean_errors']:.2f}  "
          f"completed {greedy['completion_rate']:.0%}")

    floor = rollout(env, policy, args.episodes, epsilon=0.1, seed=2)
    print(f"VI policy @ eps=0.1: cost {floor['mean_cost']:.1f}  "
          f"errors {floor['mean_errors']:.2f}  "
          f"completed {floor['completion_rate']:.0%}")
    print("  (that error count is the exploration floor: even the optimal "
          "policy spoils cells this often)")


if __name__ == "__main__":
    main()
