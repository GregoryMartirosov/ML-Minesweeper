import numpy as np

from minesweeper import MinesweeperEnv
from minesweeper.engine import HIDDEN
from minesweeper.solver import RuleBasedSolver, deduce, mine_probabilities

H = HIDDEN


def test_rule1_number_equals_hidden_cells_means_mines():
    # The 1 in the corner touches exactly one hidden cell: it must be a mine.
    board = np.array([[1, H],
                      [1, 1]])
    safe, mines = deduce(board)
    assert mines == {(0, 1)} and safe == set()


def test_rule1_satisfied_number_means_safe():
    # (0,1) is a mine (forced by the left 1s); the top-right 1 is then
    # satisfied, so its other hidden neighbour (0,2) is safe.
    board = np.array([[1, H, H],
                      [1, 1, 1]])
    safe, mines = deduce(board)
    assert (0, 1) in mines and (0, 2) in safe


def test_rule2_subset():
    # Classic 1-2-1 pattern along an edge. Rule 1 alone proves nothing here.
    # The left 1 says: one mine in {A, B}. The 2 says: two mines in
    # {A, B, C}. Subtracting, C must be a mine. By symmetry A is a mine,
    # which makes B safe.
    board = np.array([[H, H, H],
                      [1, 2, 1]])
    safe, mines = deduce(board)
    assert mines == {(0, 0), (0, 2)} and safe == {(0, 1)}


def test_deduced_moves_are_never_mines():
    # Play many games, and whenever the solver makes a logical (non-guess)
    # move, check against the true mine layout that the cell is safe.
    env = MinesweeperEnv("intermediate")
    solver = RuleBasedSolver(total_mines=40, seed=0)
    for seed in range(30):
        obs, _ = env.reset(seed=seed)
        solver.reset()
        done = False
        while not done:
            action = solver.act(obs)
            r, c = divmod(action, env.cols)
            if env.game.mines_placed and not solver.last_move_was_guess:
                assert not env.game.mines[r, c]
            for m in solver.known_mines:
                assert env.game.mines[m]
            obs, _, term, trunc, _ = env.step(action)
            done = term or trunc


def test_solver_beats_random_on_beginner():
    env = MinesweeperEnv("beginner")
    solver = RuleBasedSolver(total_mines=10, seed=0)
    wins = 0
    for seed in range(100):
        obs, _ = env.reset(seed=seed)
        solver.reset()
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(solver.act(obs))
            done = term or trunc
        wins += info["won"]
    assert wins > 50  # random agent wins 0



def test_probabilities_simple_50_50():
    # The 1 touches two hidden cells and the game has 1 mine in total, so
    # each of those is 50% and the cell touching no number is 0%.
    probs, exact = mine_probabilities(np.array([[H, 1, H, H]]), set(), total_mines=1)
    assert exact and probs == {(0, 0): 0.5, (0, 2): 0.5, (0, 3): 0.0}


def test_probabilities_use_mine_count():
    # Same 1 touching two cells, plus 7 cells touching no number.
    # With 3 mines in total, 1 is next to the 1 and the other 2 are among
    # the 7 far cells: 50% each near the 1, 2/7 each far away.
    board = np.array([[H, 1] + [H] * 8])
    probs, exact = mine_probabilities(board, set(), total_mines=3)
    assert abs(probs[(0, 0)] - 0.5) < 1e-9
    assert all(abs(probs[(0, c)] - 2 / 7) < 1e-9 for c in range(3, 10))
