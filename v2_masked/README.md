# V2 -- masking, slips, non-terminal mistakes, reward shaping

**The submitted version.** Every reported number comes from this directory.

## What changed from V1, and why

| Change | Reason |
|---|---|
| **Action masking** (`env.legal_actions`) | The agent can see the page, so it never ruins a word on purpose. Turns the task from "memorize the answer key" into "find the cheap route" |
| **Pen slips**, p=0.1 over all actions | Masking removed every mistake, which also removed the stochasticity Double Q-learning exists to handle. Slips restore accidents: the agent meant to swap pens, its hand kept moving |
| **Mistakes are non-terminal** | A spoiled cell keeps its "needs color" bit and can be gone over with the right pen -- what actually happens when you color something wrong |
| **Potential-based reward shaping** | In an early alpha=0.5 pilot (page 2, Double Q): 4% greedy completion after 15k episodes without it, 98% after 5k with k=30 |

Slips are drawn over **all** actions, including ones masking refused -- that is
the only way a cell gets spoiled, and it is what keeps a cliff in the problem.

## Reward shaping, and why it does not change the answer

`Phi(s) = -k * (cells still needing color)`, so with gamma=1 each colored cell
pays `+k` immediately rather than at the end of a ~1000-step episode. Because
the bonus telescopes to `Phi(end) - Phi(start)`, every route between the same
endpoints collects the same total, so the optimal policy is provably unchanged
(Ng, Harada & Russell 1999). `Phi(terminal)` is 0 automatically.

It is applied **only to what the agent learns from**. Reported cost, the VI
optimum and the gap are all computed on the true reward function.

## Settings

`alpha=0.1`, `epsilon=0.1` constant, `gamma=1`, `shaping_k=30`, `max_steps=2000`.

Two of these are load-bearing in non-obvious ways:

- **`max_steps` is part of the problem, not a speed knob.** At a 300-step cap,
  random play finishes a 12-cell page 0.0% of the time, so there is no terminal
  signal to learn from and nothing can be learned at all.
- **`alpha=0.1`, not 0.5.** At 0.5 the gap *grows* with more training
  (+112 -> +482 -> +627) because values never settle; at 0.1 it is stable
  across 80k episodes.

## Files

| File | |
|---|---|
| `env.py` | The environment |
| `agents.py` | Expected SARSA and Double Q-learning over the masked action set |
| `vi_baseline.py` | Exact value iteration, vectorised, with the slip model |
| `train.py` | Training, unbiased evaluation, shaping, `--protocol` |
| `scaling_sweep.py` | Where the representation stops working |
| `learning_curves.py` | Performance vs training episodes |
| `watch.py` | Train a policy and watch it color (GIF or live window) |
| `render.py`, `random_agent.py` | Rendering, random baseline |
| `k_sweep.py` | Does the shaping constant k move the travel/color-change tradeoff? |
| `make_figures.py` | Rebuilds every report figure from `../results/*.csv` |
| `targets.py` | Writes the answer-key PNG of each evaluated page |

## One evaluation caveat that matters

SPEC.md grades "cost per completed page". That statistic is **selection biased**
below 100% completion: a policy that fails its unlucky episodes reports only the
lucky ones. Measured -- the optimal policy's own cheapest 83% of episodes average
55.0 against its true 58.6, so a worse policy can post a *negative* gap.
`evaluate()` therefore reports completion rate, the SPEC statistic, and an
unbiased all-episode cost; the gap should only be read when completion is ~100%.
