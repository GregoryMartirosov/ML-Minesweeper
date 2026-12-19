import numpy as np
import pytest

from minesweeper import (BEGINNER, EXPERT, HIDDEN, INTERMEDIATE,
                         MinesweeperGame, RevealResult)


@pytest.mark.parametrize("d", [BEGINNER, INTERMEDIATE, EXPERT])
def test_first_click_is_safe_and_mine_count_correct(d):
    for seed in range(50):
        g = MinesweeperGame(d.rows, d.cols, d.mines, rng=np.random.default_rng(seed))
        r, c = seed % d.rows, (seed * 7) % d.cols
        result, opened = g.reveal(r, c)
        assert result in (RevealResult.SAFE, RevealResult.WON)
        assert opened >= 1
        assert g.mines.sum() == d.mines
        # Safe neighbourhood: first click shows 0, so it opens an area.
        assert g.counts[r, c] == 0


def test_counts_match_neighbouring_mines():
    g = MinesweeperGame(16, 30, 99, rng=np.random.default_rng(1))
    g.reveal(0, 0)
    for r in range(g.rows):
        for c in range(g.cols):
            expected = sum(g.mines[nr, nc] for nr, nc in g._neighbors(r, c))
            assert g.counts[r, c] == expected


def test_visible_board_never_leaks_mines():
    g = MinesweeperGame(9, 9, 10, rng=np.random.default_rng(2))
    g.reveal(4, 4)
    board = g.visible_board()
    assert (board[~g.revealed] == HIDDEN).all()
    assert (board[g.revealed] >= 0).all()


def test_flood_fill_opens_zero_region_and_its_border():
    g = MinesweeperGame(9, 9, 10, rng=np.random.default_rng(3))
    g.reveal(4, 4)
    for r in range(g.rows):
        for c in range(g.cols):
            if g.revealed[r, c] and g.counts[r, c] == 0:
                for nr, nc in g._neighbors(r, c):
                    assert g.revealed[nr, nc]


def test_hitting_a_mine_loses():
    g = MinesweeperGame(9, 9, 10, rng=np.random.default_rng(4))
    g.reveal(0, 0)
    r, c = map(int, np.argwhere(g.mines)[0])
    result, _ = g.reveal(r, c)
    assert result is RevealResult.MINE and g.game_over and not g.won


def test_revealing_all_safe_cells_wins():
    g = MinesweeperGame(9, 9, 10, rng=np.random.default_rng(5))
    g.reveal(0, 0)
    result = None
    for r, c in np.argwhere(~g.mines):
        if not g.revealed[r, c]:
            result, _ = g.reveal(int(r), int(c))
    assert result is RevealResult.WON and g.won


def test_already_revealed_is_noop():
    g = MinesweeperGame(9, 9, 10, rng=np.random.default_rng(6))
    g.reveal(4, 4)
    assert g.reveal(4, 4) == (RevealResult.ALREADY_REVEALED, 0)


def test_too_many_mines_rejected():
    with pytest.raises(ValueError):
        MinesweeperGame(3, 3, 1)
