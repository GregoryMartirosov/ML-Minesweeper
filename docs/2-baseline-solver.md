# Step 2: the rule-based baseline solver

`minesweeper/solver.py` is a hand-written solver with no learning. It plays
through the exact same environment as the future ML agents, seeing only the
observation grid, so its score is the bar the ML models have to beat.

Run it: `python evaluate.py` (1,000 fixed-seed games per level, about
2 minutes). `python evaluate.py --guess random` runs the simpler version.

## How it decides a move

1. **First click: the centre.** The game guarantees it's safe, and the centre
   has the most room to open a big area.
2. **Logic.** Every revealed number is a fact like "exactly 2 of these 3
   hidden cells are mines". The solver uses two rules on those facts:
   * **Rule 1, single number.** If the number is already satisfied by known
     mines, its other hidden neighbours are safe. If the number equals its
     count of hidden neighbours, they're all mines.
   * **Rule 2, subset.** If one fact's cells sit entirely inside another's,
     subtract them: the leftover cells hold the difference in mines. This
     catches patterns like 1-2-1 on an edge that rule 1 can't see.
   Finding a mine can unlock a new safe cell, so it repeats until nothing
   new is learned.
3. **Stuck: guess the safest cell.** If the rules prove nothing, it works
   out each hidden cell's chance of being a mine and clicks the lowest.
   * It lists every mine layout that fits all the visible numbers *and* the
     total mine count, treats each layout as equally likely, and counts how
     often each cell holds a mine. That count is the probability.
   * Cells touching a number ("frontier") are listed exactly, by a
     backtracking search that abandons a branch as soon as a number is
     broken. Independent frontier groups are searched separately.
   * Cells touching no number ("interior") are interchangeable, so instead
     of listing them it just counts the ways to spread the leftover mines
     over them: "n choose m".
   * Counting sometimes finds a cell at exactly 0% or 100%. That is a proof
     the two rules missed, so the solver treats it as logic, not a guess.
   * Very large groups would take too long to list, so they get a rough
     estimate. When that happens, a 0% is treated as a guess, not a proof.

Mines are remembered internally instead of flagged, because the env has no
flag action.

## Results (1,000 games per level, seeds 0-999)

| Level | Random guessing | Probability guessing | Won without any guess | Guesses per game |
|---|---|---|---|---|
| Beginner (9x9, 10 mines) | 92.3% | **96.5%** | 90.0% | 0.12 |
| Intermediate (16x16, 40) | 74.1% | **86.5%** | 68.7% | 0.50 |
| Expert (30x16, 99) | 17.8% | **49.0%** | 16.1% | 2.81 |

(The last two columns are for probability guessing.) The random agent wins
0% at every level. The solver never loses on a move it proved safe: every
loss is a forced guess. That's checked by an assertion in `evaluate.py` and
by a test that compares each proven move against the hidden mine layout.

## Key design decisions

* Before any ML, I built a strong rule-based baseline so I'd know what
  'good' looks like: 96.5% on beginner, 86.5% intermediate, 49% expert.
* I framed each revealed number as a constraint: N mines among these
  cells. Two rules, single-constraint and subset, solve most of the board.
* When logic runs out, the solver computes exact mine probabilities by
  enumerating every consistent layout, weighted by the global mine count,
  and clicks the safest cell. That alone took expert from 18% to 49%,
  which shows how much of Minesweeper is decision-making under uncertainty.
* I kept the random-guess version too, so I have a weak and a strong
  baseline to place the ML results between.
* Every level is scored on the same 1,000 seeded boards, so later models
  get an apples-to-apples comparison.
