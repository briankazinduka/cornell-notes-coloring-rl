# V3 -- word-level representation

Built, not yet the subject of reported experiments. The post-submission
direction.

## The idea

A word is one pen stroke. V2 spends exponential state on distinctions the task
does not care about -- half of `ACID` colored, in 2^4 arrangements, when only
left-to-right ones are reachable. V3 drops them:

    V2: position (144) x held (2) x per-CELL mask (2^14) = 4,718,592 states
    V3: word site (5) x held (2) x per-WORD mask (2^4)   =       160 states

Actions become "go color word w" and "switch to color c", so an episode is about
8 decisions instead of ~1150 steps.

Not a different problem: travel is still charged per cell crossed, pickups and
color changes cost what SPEC.md says, slips still happen, and coloring a word
with the wrong pen is still a legal-but-terrible action.

    python3 macro_env.py     # enumerate pages and solve them exactly

## Open issue before any V3 number is reported

**The noise model is not comparable to V2's.** `p=0.1` per *decision* is not
`p=0.1` per *primitive step*: in V3 one slip drags the wrong pen across an entire
word, costing `-100 x length`. Measured on page 0:

    slip_prob 0.00  ->  V(start) = -84.00    (matches V2's route cost)
    slip_prob 0.02  ->  V(start) = -94.01
    slip_prob 0.10  ->  V(start) = -138.29   (V2 at the same rate: -88.07)

The abstraction itself is faithful -- at zero slip the optimal route costs the
same as V2's. Either lower the macro slip rate to about 0.02, or compare each
version only against its own VI optimum.
