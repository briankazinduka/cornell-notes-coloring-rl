# Cornell-Notes Coloring Gridworld — code

Code for the CS 5180 (Northeastern, Fall 2026) final project *Tabular
Reinforcement Learning for Cornell Note Color-Coding*: Expected SARSA and
Double Q-learning on a custom gridworld, measured against an exact
value-iteration optimum.

Requirements: Python 3, `numpy`, `matplotlib`. Nothing else (no Gymnasium, no
deep-learning libraries).

## Layout

| Folder | What it is |
|---|---|
| `v2_masked/` | **The version every reported result comes from.** Environment, agents, value iteration, training and figure scripts |
| `v1_terminal/` | The original formulation (a wrong color ends the episode). Random-agent baseline only |
| `v3_macro/` | Word-level representation (160 states instead of 4.7M). Built, not used for reported results |
| `results/` | CSVs written by the experiment scripts; every figure is rebuilt from these |

Each folder has its own README. Scripts write figures to a `figures/` folder
at the repository root (created on first run).

## Reproducing the paper

Run from inside `v2_masked/`:

```bash
python3 vi_baseline.py --page 0     # exact optimum for one page (~16 s)
python3 train.py --protocol         # 5 pages x 10 seeds x 2 algorithms (~31 min) -> results/protocol.csv
python3 learning_curves.py          # gap vs training episodes                    -> results/learning_curves.csv
python3 scaling_sweep.py            # 6 to 20 cells needing color                  -> results/scaling.csv
python3 k_sweep.py                  # shaping constant k in {15, 30, 60, 120}      -> results/k_sweep.csv
python3 make_figures.py             # rebuild all report figures from results/*.csv (seconds)
python3 targets.py                  # answer-key PNG of each evaluated page
python3 watch.py --page 0 --algo esarsa --frame 16   # train one policy, write a GIF and a still frame
```

`train.py --protocol` and `learning_curves.py` resume from their CSVs, so an
interrupted run does not repeat finished work. To regenerate the figures alone,
only `make_figures.py` is needed: the CSVs are included.

V1 baseline: `cd v1_terminal && python3 random_agent.py`.

## Where the paper's pieces live

| Paper | Code |
|---|---|
| MDP, masking, pen slips, rewards, graded cost | `v2_masked/env.py` (`ColoringEnv.step`, `legal_actions`, `cost`) |
| Expected SARSA and Double Q-learning updates | `v2_masked/agents.py` |
| Potential-based reward shaping | `v2_masked/train.py: run_episode` |
| Evaluation (completion rate, all-episode cost) | `v2_masked/train.py: evaluate` |
| Value-iteration baseline | `v2_masked/vi_baseline.py` |
| Scaling table and memory caps | `v2_masked/scaling_sweep.py` |

Code comments refer to "SPEC.md", the original environment specification; the
paper's Project Description section summarizes it and every deviation from it.

## LLM assistance

This code was written with LLM assistance (Claude Code), as disclosed in the
paper.
