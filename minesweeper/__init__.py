"""ML Minesweeper: game engine and Gymnasium environment."""

import gymnasium as gym

from .engine import (BEGINNER, EXPERT, HIDDEN, INTERMEDIATE, PRESETS,
                     Difficulty, MinesweeperGame, RevealResult)
from .env import MinesweeperEnv, Rewards

# Lets users write gym.make("Minesweeper-v0", difficulty="expert").
gym.register(id="Minesweeper-v0", entry_point="minesweeper.env:MinesweeperEnv")
