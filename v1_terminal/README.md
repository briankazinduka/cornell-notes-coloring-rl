# V1 -- wrong color ends the episode

The first environment, implementing SPEC.md literally: coloring a cell with the
wrong pen is `-100` and terminates the episode immediately.

## Result: unlearnable

    python3 random_agent.py

    mean episode length:  54.4 steps
    resets (wrong color): 296 / 300
    pages completed:      0 / 300

**Why.** The target coloring is not in the state, so the only way to learn that
`ACID` is green is to walk into it holding red -- which ends the episode and
discards every cell colored so far. Nearly the whole sample budget goes to
rediscovering the answer key rather than learning an efficient route, and no
episode survives long enough to finish a page.

This is what motivated V2's action masking: let the agent see the page, so it
never ruins a word on purpose, and spend the budget on routing instead.

## Reconstruction note

The project had no version control until 2026-11-26, and this file was edited
in place to become V2. The code here was rebuilt from the recorded changes and
**reproduces the original behaviour exactly** -- 54.4 mean steps, cost 210.9,
296/300 resets, 0/300 completions, on the same seed. It is faithful in
behaviour, but it is not the original bytes.
