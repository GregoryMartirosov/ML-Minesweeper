import numpy as np
import pytest

torch = pytest.importorskip("torch")

from minesweeper.dqn import (DQNAgent, DQNLearner, QNet, ReplayBuffer, augment,
                             best_hidden, choose_actions, play_greedy)
from minesweeper.engine import HIDDEN


def test_best_hidden_never_picks_an_open_cell():
    boards = np.array([[[0, -1], [1, -1]]], dtype=np.int8)
    q = np.array([[[9.0, 1.0], [9.0, 2.0]]])  # open cells score highest
    assert best_hidden(boards, q)[0] == 3       # the best *hidden* cell


def test_exploring_actions_are_hidden_cells():
    rng = np.random.default_rng(0)
    model = QNet(width=8, depth=2)
    boards = np.full((20, 9, 9), HIDDEN, dtype=np.int8)
    boards[:, :4] = 0
    for eps in (0.0, 1.0):
        acts = choose_actions(model, boards, 10, eps, rng)
        assert np.all(boards.reshape(20, -1)[np.arange(20), acts] == HIDDEN)


def test_replay_buffer_wraps_around():
    buf = ReplayBuffer(3, 2, 2)
    board = np.zeros((2, 2), dtype=np.int8)
    for i in range(5):
        buf.add(board, i, float(i), board, 0.0)
    assert len(buf) == 3
    assert sorted(buf.rewards) == [2.0, 3.0, 4.0]  # oldest two overwritten


def test_augment_moves_the_click_with_the_board():
    rng = np.random.default_rng(1)
    boards = np.full((50, 4, 6), HIDDEN, dtype=np.int8)
    actions = rng.integers(0, 24, 50)
    boards.reshape(50, -1)[np.arange(50), actions] = 7   # mark the clicked cell
    for _ in range(10):
        b, a, nb = augment(boards, actions, boards.copy(), 6, rng)
        assert np.all(b.reshape(50, -1)[np.arange(50), a] == 7)
        assert np.array_equal(b, nb)


def test_learner_moves_q_towards_reward():
    """Clicking cell 0 always gives +1: its Q-value should rise towards 1."""
    torch.manual_seed(0)
    model = QNet(width=8, depth=2)
    buf = ReplayBuffer(64, 3, 3)
    board = np.full((3, 3), HIDDEN, dtype=np.int8)
    for _ in range(64):
        buf.add(board, 0, 1.0, board, 1.0)     # game over: no future term
    learner = DQNLearner(model, 1, 3, lr=1e-2, seed=0)
    agent = DQNAgent(model, 1)
    agent.act(board)
    before = agent.last_q[0, 0]
    for _ in range(100):
        learner.train_step(buf, batch_size=16)
    agent.act(board)
    assert abs(agent.last_q[0, 0] - 1.0) < abs(before - 1.0)
    assert abs(agent.last_q[0, 0] - 1.0) < 0.2


def test_play_greedy_finishes_every_game():
    won = play_greedy(QNet(width=8, depth=2), "beginner", range(5))
    assert won.shape == (5,) and won.dtype == bool


def test_averaged_weights_follow_the_network_slowly():
    torch.manual_seed(0)
    model = QNet(width=8, depth=2)
    learner = DQNLearner(model, total_mines=1, cols=3, lr=1e-2, average_decay=0.9)
    start = learner.average.net[0].weight.clone()
    buf = ReplayBuffer(10, 3, 3)
    buf.add(np.full((3, 3), HIDDEN, dtype=np.int8), 0, 1.0,
            np.zeros((3, 3), dtype=np.int8), 1.0)
    learner.train_step(buf, batch_size=4)
    live, avg = model.net[0].weight, learner.average.net[0].weight
    assert not torch.equal(live, start)
    assert torch.allclose(avg, 0.9 * start + 0.1 * live)


def test_training_saves_loadable_snapshots(tmp_path):
    from minesweeper.dqn import load_model
    from train_rl import Trainer
    trainer = Trainer(games=10, n_envs=2, warmup=10**6, check_every=10**6,
                      out=str(tmp_path / "rl.pt"), snapshots=str(tmp_path / "snaps"))
    trainer.snapshots_due = [0, 5]
    while trainer.games_done < 6:
        trainer.iteration()
    files = sorted((tmp_path / "snaps").glob("*.pt"))
    assert [f.name for f in files] == ["games_000000.pt", "games_000005.pt"]
    assert play_greedy(load_model(str(files[1])), "beginner", range(2)).shape == (2,)
