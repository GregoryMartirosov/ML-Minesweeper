"""
Gymnasium wrapper around the Minesweeper engine.

Gymnasium (the maintained successor to OpenAI Gym) is the standard
interface most RL libraries expect. Every environment has:

    obs, info = env.reset(seed=...)
    obs, reward, terminated, truncated, info = env.step(action)

so any agent written against that interface (our own, or a library one
like Stable-Baselines3) can play our game without changes.
"""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .engine import HIDDEN, PRESETS, Difficulty, MinesweeperGame, RevealResult


@dataclass(frozen=True)
class Rewards:
    """
    Reward for each kind of outcome. These are starting values and are
    meant to be tuned once we train agents.
    """

    win: float = 1.0         # opened every safe cell
    lose: float = -1.0       # hit a mine
    progress: float = 0.3    # safe click that opened new cells
    guess: float = -0.3      # safe click with no revealed neighbour (luck)
    no_progress: float = -0.3  # clicked an already-open cell (wasted move)


class MinesweeperEnv(gym.Env):
    """
    Observation: (rows, cols) int8 grid. -1 = hidden, 0-8 = revealed number.
    Action:      one integer in [0, rows*cols): cell index = row*cols + col.
    Episode end: terminated on a win or a loss; truncated after max_steps.

    `info["action_mask"]` marks which cells are still hidden (useful
    clicks), so agents can skip pointless actions later.
    """

    metadata = {"render_modes": ["ansi", "human"]}

    def __init__(
        self,
        difficulty: str | Difficulty = "beginner",
        rewards: Rewards = Rewards(),
        max_steps: int | None = None,
        safe_neighborhood: bool = True,
        render_mode: str | None = None,
    ):
        super().__init__()
        if isinstance(difficulty, str):
            difficulty = PRESETS[difficulty]
        self.difficulty = difficulty
        self.rows, self.cols = difficulty.rows, difficulty.cols
        self.rewards = rewards
        # A game needs at most one click per safe cell, so this cap only
        # matters if an agent keeps clicking already-open cells.
        self.max_steps = max_steps or self.rows * self.cols
        self.safe_neighborhood = safe_neighborhood
        self.render_mode = render_mode

        self.action_space = spaces.Discrete(self.rows * self.cols)
        self.observation_space = spaces.Box(
            low=HIDDEN, high=8, shape=(self.rows, self.cols), dtype=np.int8
        )
        self.game: MinesweeperGame | None = None

    # ------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        # Seeds Gymnasium's self.np_random so games are reproducible.
        super().reset(seed=seed)
        self.game = MinesweeperGame(
            self.difficulty.rows,
            self.difficulty.cols,
            self.difficulty.mines,
            rng=self.np_random,
            safe_neighborhood=self.safe_neighborhood,
        )
        self.steps = 0
        return self.game.visible_board(), self._info(None)

    def step(self, action: int):
        if self.game is None:
            raise RuntimeError("Call reset() before step().")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action}.")
        if self.game.game_over:
            raise RuntimeError("Episode is over. Call reset().")

        r, c = divmod(int(action), self.cols)
        # Was this a blind guess? (no opened neighbour to reason from;
        # the very first click is always a guess, so it is not penalised)
        is_guess = self.game.mines_placed and not any(
            self.game.revealed[nr, nc] for nr, nc in self.game._neighbors(r, c)
        )

        result, _opened = self.game.reveal(r, c)
        self.steps += 1

        if result is RevealResult.WON:
            reward = self.rewards.win
        elif result is RevealResult.MINE:
            reward = self.rewards.lose
        elif result is RevealResult.ALREADY_REVEALED:
            reward = self.rewards.no_progress
        elif is_guess:
            reward = self.rewards.guess
        else:
            reward = self.rewards.progress

        terminated = self.game.game_over
        truncated = not terminated and self.steps >= self.max_steps

        if self.render_mode == "human":
            print(self.render(), end="\n\n")
        return self.game.visible_board(), reward, terminated, truncated, self._info(result)

    # ------------------------------------------------------------------
    def _info(self, result: RevealResult | None) -> dict:
        return {
            "action_mask": (~self.game.revealed).flatten(),
            "result": result.value if result else None,
            "won": self.game.won,
            "safe_cells_remaining": self.game.safe_cells_remaining(),
            "steps": self.steps,
        }

    def render(self) -> str:
        return self.game.render_text()
