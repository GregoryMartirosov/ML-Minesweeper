import numpy as np
import pytest

torch = pytest.importorskip("torch")

from minesweeper import MinesweeperEnv
from minesweeper.cnn import (N_CHANNELS, CNNAgent, MineNet, encode, make_dataset,
                             pick_safest, play_teacher_game)
from minesweeper.engine import HIDDEN


def test_encode_one_hot():
    board = np.array([[-1, 0], [3, 8]], dtype=np.int8)
    x = encode(board, total_mines=1)
    assert x.shape == (N_CHANNELS, 2, 2)
    # Every on-board cell is exactly one of: hidden, or showing 0..8.
    assert np.all(x[1:11].sum(axis=0) == 1)
    assert x[1, 0, 0] == 1 and x[2 + 3, 1, 0] == 1 and x[2 + 8, 1, 1] == 1
    assert np.allclose(x[11], 1 / 1)  # 1 mine over 1 hidden cell


def test_encode_batch_matches_single():
    boards, _ = make_dataset("beginner", games=3, seed=0)
    batch = encode(boards, 10)
    for i in range(len(boards)):
        assert np.array_equal(batch[i], encode(boards[i], 10))


def test_network_works_on_every_board_size():
    model = MineNet(width=8, depth=2)
    for rows, cols in [(9, 9), (16, 16), (16, 30)]:
        out = model(torch.zeros(2, N_CHANNELS, rows, cols))
        assert out.shape == (2, rows, cols)


def test_teacher_labels_match_the_board():
    rng = np.random.default_rng(0)
    for board, mines in play_teacher_game("intermediate", rng):
        assert not np.any(mines & (board != HIDDEN))  # no open cell is a mine
        assert mines.sum() == 40


def test_agent_only_clicks_hidden_cells():
    board = np.full((3, 3), HIDDEN, dtype=np.int8)
    board[0, 0] = 1
    probs = np.ones((3, 3))
    probs[0, 0] = 0.0          # open cell with the lowest score must be skipped
    probs[2, 2] = 0.1
    assert pick_safest(board, probs) == 8


def test_agent_plays_a_full_game():
    env = MinesweeperEnv("beginner")
    agent = CNNAgent(MineNet(width=8, depth=2).eval(), total_mines=10)
    obs, info = env.reset(seed=0)
    done = False
    while not done:
        action = agent.act(obs)
        assert info["action_mask"][action]
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated


def test_training_saves_loadable_snapshots(tmp_path):
    from minesweeper.cnn import load_model
    from train_cnn import Snapshots
    snaps = Snapshots(str(tmp_path), batch_size=64)
    model = MineNet(width=8, depth=2)
    for _ in range(25):
        snaps.after_step(model, round_no=1)
        snaps.step += 1
    assert snaps.saved == [0, 10, 20]
    loaded = load_model(str(tmp_path / "step_00010.pt"))
    assert loaded(torch.zeros(1, N_CHANNELS, 9, 9)).shape == (1, 9, 9)
