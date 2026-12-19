"""
Pure Minesweeper game logic. No machine learning here.

Keeping the rules separate from the ML interface (env.py) means:
  * the rules can be tested on their own, and
  * a human player, a rule-based solver, or a neural network can all
    drive the exact same game.

Board coordinates are (row, col), with (0, 0) at the top-left.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

# Value shown for a cell the player has not revealed yet.
HIDDEN = -1


@dataclass(frozen=True)
class Difficulty:
    """Board size and mine count for one difficulty level."""

    rows: int
    cols: int
    mines: int


# The three classic Windows Minesweeper presets.
BEGINNER = Difficulty(rows=9, cols=9, mines=10)
INTERMEDIATE = Difficulty(rows=16, cols=16, mines=40)
EXPERT = Difficulty(rows=16, cols=30, mines=99)  # 16 rows x 30 columns

PRESETS = {"beginner": BEGINNER, "intermediate": INTERMEDIATE, "expert": EXPERT}


class RevealResult(Enum):
    """What happened when the player clicked a cell."""

    SAFE = "safe"                # revealed at least one new safe cell
    ALREADY_REVEALED = "noop"    # clicked a cell that was already open
    MINE = "mine"                # hit a mine: game lost
    WON = "won"                  # every safe cell is now open: game won


class MinesweeperGame:
    """
    One game of Minesweeper.

    Mines are not placed until the first click, so the first click is
    always safe (see `_place_mines`).
    """

    def __init__(
        self,
        rows: int,
        cols: int,
        mines: int,
        rng: np.random.Generator | None = None,
        safe_neighborhood: bool = True,
    ):
        """
        Args:
            rows, cols: board size.
            mines: number of mines.
            rng: random number generator, so games can be reproduced.
            safe_neighborhood: if True, the first click AND its 8 neighbours
                are mine-free, so the first click always opens an area.
                If False, only the clicked cell itself is guaranteed safe.
        """
        # Make sure there is room for the protected first-click area.
        protected = 9 if safe_neighborhood else 1
        if mines >= rows * cols - protected + 1:
            raise ValueError(
                f"Too many mines ({mines}) for a {rows}x{cols} board."
            )

        self.rows = rows
        self.cols = cols
        self.num_mines = mines
        self.rng = rng if rng is not None else np.random.default_rng()
        self.safe_neighborhood = safe_neighborhood
        self.reset()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Start a fresh game. Mines are placed on the first click."""
        shape = (self.rows, self.cols)
        self.mines = np.zeros(shape, dtype=bool)       # True where a mine is
        self.counts = np.zeros(shape, dtype=np.int8)   # adjacent-mine numbers
        self.revealed = np.zeros(shape, dtype=bool)    # True once opened
        self.mines_placed = False
        self.game_over = False
        self.won = False

    def _neighbors(self, r: int, c: int):
        """Yield the (up to 8) in-bounds cells around (r, c)."""
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols:
                    yield nr, nc

    def _place_mines(self, first_r: int, first_c: int) -> None:
        """
        Randomly scatter mines, keeping the first-clicked cell (and, by
        default, its neighbours) free. This is the "safe first click" rule.
        """
        forbidden = {(first_r, first_c)}
        if self.safe_neighborhood:
            forbidden.update(self._neighbors(first_r, first_c))

        # Every cell index that is allowed to hold a mine.
        candidates = [
            r * self.cols + c
            for r in range(self.rows)
            for c in range(self.cols)
            if (r, c) not in forbidden
        ]
        chosen = self.rng.choice(candidates, size=self.num_mines, replace=False)
        self.mines.flat[chosen] = True

        # Precompute the number shown on every cell: count of mines in the
        # 3x3 block around it. Padding the grid lets us sum 9 shifted copies.
        padded = np.pad(self.mines.astype(np.int8), 1)
        total = sum(
            padded[1 + dr : 1 + dr + self.rows, 1 + dc : 1 + dc + self.cols]
            for dr in (-1, 0, 1)
            for dc in (-1, 0, 1)
        )
        self.counts = (total - self.mines).astype(np.int8)
        self.mines_placed = True

    # ------------------------------------------------------------------
    # Playing
    # ------------------------------------------------------------------
    def reveal(self, r: int, c: int) -> tuple[RevealResult, int]:
        """
        Click cell (r, c).

        Returns:
            (result, newly_revealed) where newly_revealed is how many cells
            this click opened (more than 1 when a zero cascades).
        """
        if self.game_over:
            raise RuntimeError("Game is over. Call reset() to play again.")
        if not (0 <= r < self.rows and 0 <= c < self.cols):
            raise IndexError(f"Cell ({r}, {c}) is off the board.")

        if not self.mines_placed:
            self._place_mines(r, c)

        if self.revealed[r, c]:
            return RevealResult.ALREADY_REVEALED, 0

        if self.mines[r, c]:
            self.revealed[r, c] = True
            self.game_over = True
            return RevealResult.MINE, 0

        opened = self._flood_reveal(r, c)

        if self.safe_cells_remaining() == 0:
            self.game_over = True
            self.won = True
            return RevealResult.WON, opened
        return RevealResult.SAFE, opened

    def _flood_reveal(self, r: int, c: int) -> int:
        """
        Open (r, c). If it shows 0 (no adjacent mines), all its neighbours
        are safe too, so open them, and keep spreading through connected
        zeros. Uses an explicit stack instead of recursion so large empty
        areas on expert boards cannot hit Python's recursion limit.
        """
        stack = [(r, c)]
        opened = 0
        while stack:
            cr, cc = stack.pop()
            if self.revealed[cr, cc]:
                continue
            self.revealed[cr, cc] = True
            opened += 1
            if self.counts[cr, cc] == 0:
                for nr, nc in self._neighbors(cr, cc):
                    if not self.revealed[nr, nc] and not self.mines[nr, nc]:
                        stack.append((nr, nc))
        return opened

    # ------------------------------------------------------------------
    # Views of the board
    # ------------------------------------------------------------------
    def safe_cells_remaining(self) -> int:
        """How many non-mine cells are still hidden."""
        return int(np.sum(~self.revealed & ~self.mines))

    def visible_board(self) -> np.ndarray:
        """
        What the player is allowed to see: HIDDEN (-1) for unopened cells,
        0-8 for opened cells. Mine locations are never leaked here, which
        is what keeps the ML agent honest.
        """
        board = np.full((self.rows, self.cols), HIDDEN, dtype=np.int8)
        board[self.revealed] = self.counts[self.revealed]
        return board

    def render_text(self, show_mines: bool = False) -> str:
        """
        A plain-text picture of the board.

            .  hidden cell        *  mine (shown at game end or if asked)
            _  opened, 0 nearby   1-8  opened, that many mines nearby
        """
        reveal_mines = show_mines or self.game_over
        header = "    " + " ".join(f"{c % 10}" for c in range(self.cols))
        lines = [header, "   " + "-" * (2 * self.cols)]
        for r in range(self.rows):
            row_chars = []
            for c in range(self.cols):
                if reveal_mines and self.mines[r, c]:
                    row_chars.append("*")
                elif not self.revealed[r, c]:
                    row_chars.append(".")
                elif self.counts[r, c] == 0:
                    row_chars.append("_")
                else:
                    row_chars.append(str(self.counts[r, c]))
            lines.append(f"{r:2d} | " + " ".join(row_chars))
        return "\n".join(lines)
