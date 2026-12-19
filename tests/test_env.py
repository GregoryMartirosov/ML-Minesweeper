import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env

import minesweeper  # noqa: F401  (registers Minesweeper-v0)
from minesweeper import MinesweeperEnv


def test_passes_gymnasium_checker():
    for level in ("beginner", "intermediate", "expert"):
        check_env(MinesweeperEnv(level), skip_render_check=True)


def test_gym_make():
    env = gym.make("Minesweeper-v0", difficulty="expert")
    obs, _ = env.reset(seed=0)
    assert obs.shape == (16, 30)


def test_same_seed_same_game():
    def play(seed):
        env = MinesweeperEnv("intermediate")
        env.reset(seed=seed)
        obs, *_ = env.step(0)
        return obs
    assert np.array_equal(play(7), play(7))


def test_random_masked_agent_episodes_end():
    env = MinesweeperEnv("beginner")
    rng = np.random.default_rng(0)
    wins = 0
    for ep in range(200):
        obs, info = env.reset(seed=ep)
        done = False
        while not done:
            action = rng.choice(np.flatnonzero(info["action_mask"]))
            obs, reward, term, trunc, info = env.step(action)
            done = term or trunc
        wins += info["won"]
    assert wins < 200  # random play should lose most games


def test_rewards():
    env = MinesweeperEnv("beginner")
    _, info = env.reset(seed=0)
    _, reward, *_ , info = env.step(40)
    assert reward == env.rewards.progress  # first click is never a "guess"
    revealed = np.flatnonzero(~info["action_mask"])
    _, reward, term, _, _ = env.step(int(revealed[0]))
    assert reward == env.rewards.no_progress and not term
