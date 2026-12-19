"""
Step 2: a rule-based Minesweeper solver. No learning.

This is the "hand-written expert" baseline. It plays through the same
Gymnasium environment as every later ML agent, using only what a human
can see (the observation), so its win rate is a fair bar to beat.

How it picks a move, in order:
  1. First move: click the centre (the env guarantees it is safe).
  2. Deduce: find cells that are *certainly* safe using two logic rules
     (see `deduce`). Click one of those.
  3. Stuck: if logic proves nothing, work out each hidden cell's chance
     of being a mine (see `mine_probabilities`) and click the safest one.
     Each guess is counted, so we can see how much of the solver's losses
     come from forced guesses. (`guess="random"` gives the older, simpler
     version that clicks any hidden cell at random, for comparison.)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .engine import HIDDEN

Cell = tuple[int, int]


@dataclass(frozen=True)
class Constraint:
    """
    "Exactly `mines` of these hidden `cells` are mines."

    Every revealed number gives one of these. Example: a 2 touching three
    hidden cells A, B, C (and no known mines) gives ({A, B, C}, 2).
    """

    cells: frozenset[Cell]
    mines: int


def _neighbors(r: int, c: int, rows: int, cols: int):
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if (dr or dc) and 0 <= r + dr < rows and 0 <= c + dc < cols:
                yield r + dr, c + dc


def _constraints(board: np.ndarray, known_mines: set[Cell]) -> set[Constraint]:
    """Turn every revealed number that touches hidden cells into a Constraint."""
    rows, cols = board.shape
    out = set()
    for r, c in zip(*np.nonzero(board > 0)):
        unknown, flagged = [], 0
        for n in _neighbors(r, c, rows, cols):
            if board[n] != HIDDEN:
                continue
            if n in known_mines:
                flagged += 1
            else:
                unknown.append(n)
        if unknown:
            out.add(Constraint(frozenset(unknown), int(board[r, c]) - flagged))
    return out


def deduce(board: np.ndarray, known_mines: set[Cell] | None = None
           ) -> tuple[set[Cell], set[Cell]]:
    """
    Find hidden cells that are certainly safe and certainly mines.

    Rule 1 (single number):
        mines == 0           -> every cell in it is safe
        mines == len(cells)  -> every cell in it is a mine
    Rule 2 (subset): if constraint A's cells are all inside B's cells, the
        leftover cells (B minus A) hold exactly B.mines - A.mines mines,
        which is a new, smaller constraint. Apply rule 1 to it.

    Finding a mine can unlock new safe cells, so we repeat until nothing
    new is learned (a "fixed point").

    Returns (safe_cells, mine_cells). `known_mines` is updated in place.
    """
    mines = known_mines if known_mines is not None else set()
    safe: set[Cell] = set()

    while True:
        found_new = False
        constraints = _constraints(board, mines)

        # Rule 2: derive extra constraints from overlapping pairs. We only
        # compare constraints that share a cell, via an index cell -> list.
        by_cell: dict[Cell, list[Constraint]] = {}
        for con in constraints:
            for cell in con.cells:
                by_cell.setdefault(cell, []).append(con)
        derived = set()
        for group in by_cell.values():
            for a in group:
                for b in group:
                    if a is not b and a.cells < b.cells:
                        derived.add(Constraint(b.cells - a.cells, b.mines - a.mines))

        # Rule 1 on both the direct and the derived constraints.
        for con in constraints | derived:
            if con.mines == 0:
                new = con.cells - safe
                if new:
                    safe |= new
                    found_new = True
            elif con.mines == len(con.cells):
                new = con.cells - mines
                if new:
                    mines |= new
                    found_new = True

        if not found_new:
            return safe, mines


def _components(constraints: set[Constraint]) -> list[list[Constraint]]:
    """Split constraints into independent groups that share no cells."""
    groups: list[tuple[set[Cell], list[Constraint]]] = []
    for con in constraints:
        cells, cons = set(con.cells), [con]
        keep = []
        for g_cells, g_cons in groups:
            if g_cells & cells:
                cells |= g_cells
                cons += g_cons
            else:
                keep.append((g_cells, g_cons))
        groups = keep + [(cells, cons)]
    return [cons for _, cons in groups]


def _enumerate(cons: list[Constraint], limit: int):
    """
    List every way to place mines on one group's cells that satisfies all
    its numbers (backtracking search). Returns, for each total mine count
    k, (number of solutions, {cell: solutions where cell is a mine}).
    Returns None if the search would take more than `limit` steps.
    """
    # Visit cells in an order where neighbours are close, so a broken
    # constraint is noticed early and that branch is abandoned.
    cells: list[Cell] = []
    for con in cons:
        cells += [c for c in sorted(con.cells) if c not in cells]
    index = {c: i for i, c in enumerate(cells)}
    cons_of = [[] for _ in cells]
    for j, con in enumerate(cons):
        for c in con.cells:
            cons_of[index[c]].append(j)
    need = [con.mines for con in cons]          # mines still to place
    left = [len(con.cells) for con in cons]     # cells still unassigned
    assign = [0] * len(cells)
    result: dict[int, list] = {}
    steps = 0

    def search(i: int, k: int) -> bool:
        nonlocal steps
        steps += 1
        if steps > limit:
            return False
        if i == len(cells):
            entry = result.setdefault(k, [0, [0] * len(cells)])
            entry[0] += 1
            for n, v in enumerate(assign):
                entry[1][n] += v
            return True
        for v in (0, 1):
            ok = True
            for j in cons_of[i]:
                need[j] -= v
                left[j] -= 1
                if need[j] < 0 or need[j] > left[j]:
                    ok = False
            if ok:
                assign[i] = v
                if not search(i + 1, k + v):
                    return False
            for j in cons_of[i]:
                need[j] += v
                left[j] += 1
        return True

    if not search(0, 0):
        return None
    return {k: (n, dict(zip(cells, per))) for k, (n, per) in result.items()}


def mine_probabilities(board: np.ndarray, known_mines: set[Cell],
                       total_mines: int, limit: int = 100_000
                       ) -> tuple[dict[Cell, float], bool]:
    """
    Chance that each hidden, not-known-mine cell is a mine.

    Idea: list every mine layout that agrees with all the visible numbers
    and the total mine count, treat each layout as equally likely, and
    count how often each cell holds a mine.

    The board splits into:
      * "frontier" cells touching a number: enumerated exactly, one
        independent group at a time (`_enumerate`).
      * "interior" cells touching no number: interchangeable, so we just
        count the ways to put the leftover mines among them, C(n, m).
    Groups too big to enumerate fall back to a rough local estimate.

    Returns (probabilities, exact). `exact` is False if any rough estimate
    was used: then a 0% or 100% is only a best guess, not a proof.
    """
    hidden = [(int(r), int(c)) for r, c in zip(*np.nonzero(board == HIDDEN))
              if (r, c) not in known_mines]
    constraints = _constraints(board, known_mines)
    frontier = set().union(*(con.cells for con in constraints)) if constraints else set()
    interior = [c for c in hidden if c not in frontier]
    mines_left = total_mines - len(known_mines)

    exact, rough = [], []
    for group in _components(constraints):
        table = _enumerate(group, limit)
        (rough if table is None else exact).append((group, table))

    probs: dict[Cell, float] = {}
    rough_cells: set[Cell] = set()
    for group, _ in rough:
        for con in group:
            for c in con.cells:
                probs[c] = max(probs.get(c, 0.0), con.mines / len(con.cells))
                rough_cells.add(c)
    # Rough groups' mines are taken from the pool at their expected count.
    for c in rough_cells:
        mines_left -= probs[c]
    mines_left = max(0, round(mines_left))

    # dist[i] = {k: number of layouts of all exact groups except i with k mines}
    def combine(tables):
        dist = {0: 1}
        for t in tables:
            new: dict[int, int] = {}
            for a, na in dist.items():
                for b, (nb, _) in t.items():
                    new[a + b] = new.get(a + b, 0) + na * nb
            dist = new
        return dist

    n_int = len(interior)
    tables = [t for _, t in exact]
    total_weight = 0
    interior_mines = 0  # weighted sum of mines placed in the interior
    for i, table in enumerate(tables):
        others = combine(tables[:i] + tables[i + 1:])
        cell_w: dict[Cell, int] = {}
        weight_i = 0
        for k, (n, per) in table.items():
            w = sum(no * math.comb(n_int, mines_left - k - ko)
                    for ko, no in others.items() if 0 <= mines_left - k - ko <= n_int)
            weight_i += n * w
            for c, m in per.items():
                cell_w[c] = cell_w.get(c, 0) + m * w
        for c, m in cell_w.items():
            probs[c] = m / weight_i if weight_i else 0.5

    everything = combine(tables)
    for k, n in everything.items():
        m = mines_left - k
        if 0 <= m <= n_int:
            w = n * math.comb(n_int, m)
            total_weight += w
            interior_mines += w * m
    p_int = (interior_mines / total_weight / n_int) if n_int and total_weight else 1.0
    for c in interior:
        probs[c] = p_int
    return probs, not rough


@dataclass
class RuleBasedSolver:
    """
    Plays one game at a time through the Gymnasium env.

        solver.reset()
        action = solver.act(obs)   # integer, same as env.action_space

    It keeps a queue of proven-safe cells and the set of known mines
    between moves, so it only re-runs the logic when the queue is empty.
    """

    total_mines: int = 10           # shown on the game's mine counter
    guess: str = "probability"      # or "random"
    seed: int | None = None
    rng: np.random.Generator = field(init=False)

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self.reset()

    def reset(self) -> None:
        self.known_mines: set[Cell] = set()
        self.safe_queue: list[Cell] = []
        self.guesses = 0          # random guesses made this game
        self.last_move_was_guess = False

    def act(self, board: np.ndarray) -> int:
        rows, cols = board.shape
        self.last_move_was_guess = False

        # 1. First move: nothing is open yet, click the centre.
        if np.all(board == HIDDEN):
            return (rows // 2) * cols + cols // 2

        # 2. Use proven-safe cells first (skip any a cascade already opened).
        self.safe_queue = [c for c in self.safe_queue if board[c] == HIDDEN]
        if not self.safe_queue:
            safe, _ = deduce(board, self.known_mines)
            self.safe_queue = sorted(safe)
        if self.safe_queue:
            r, c = self.safe_queue.pop()
            return r * cols + c

        # 3. Stuck: guess.
        self.guesses += 1
        self.last_move_was_guess = True
        if self.guess == "random":
            options = [(int(r), int(c)) for r, c in zip(*np.nonzero(board == HIDDEN))
                       if (r, c) not in self.known_mines]
            r, c = options[self.rng.integers(len(options))]
            return r * cols + c

        probs, exact = mine_probabilities(board, self.known_mines, self.total_mines)
        # When the count is exact it can prove more than the two rules:
        # probability 1 is a certain mine, 0 a certain safe cell (not a guess).
        if exact:
            self.known_mines |= {c for c, p in probs.items() if p >= 1 - 1e-12}
        best = min(p for c, p in probs.items() if c not in self.known_mines)
        if exact and best <= 1e-12:
            self.guesses -= 1
            self.last_move_was_guess = False
        choices = sorted(c for c, p in probs.items()
                         if p - best <= 1e-9 and c not in self.known_mines)
        r, c = choices[self.rng.integers(len(choices))]
        return r * cols + c
