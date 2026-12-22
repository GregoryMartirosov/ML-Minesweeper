"""
Step 3: a convolutional neural network (CNN) that learns which hidden cells
are mines, purely from labelled examples. No Minesweeper rules are coded in.

The pieces, in the order the data flows:

  1. `make_dataset`  plays practice games with a "teacher" who can see the
     mines, and saves snapshots of the board along the way. Each snapshot
     comes with the answer key: where the mines really are.
  2. `encode`        turns a board (the same grid the env gives every agent)
     into stacked 0/1 layers ("channels") that a CNN can read.
  3. `MineNet`       the network. Looks at the board and outputs, for every
     cell, the probability that it is a mine.
  4. `CNNAgent`      plays the game: ask the network, click the hidden cell
     with the lowest mine probability. That is the whole policy.

Training itself lives in `train_cnn.py`.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .engine import HIDDEN, PRESETS, MinesweeperGame

# Channels fed to the network, one 0/1 layer each per cell:
#   0      on the board (1 everywhere; the zero-padding around the edge is 0,
#          so the network can tell "edge of board" from "hidden cell")
#   1      hidden
#   2-10   revealed and showing 0, 1, ..., 8
#   11     mine density: mines / hidden cells, the same value on every cell.
#          This is the only global fact a human uses (the mine counter).
N_CHANNELS = 12


# ----------------------------------------------------------------------
# 1. Input encoding
# ----------------------------------------------------------------------
def encode(boards: np.ndarray, total_mines: int) -> np.ndarray:
    """
    Boards (-1 hidden, 0-8 open) -> float32 network input.

    Takes one board (rows, cols) -> (channels, rows, cols), or a stack of
    boards (n, rows, cols) -> (n, channels, rows, cols).
    """
    single = boards.ndim == 2
    b = boards[None] if single else boards
    n, rows, cols = b.shape
    x = np.zeros((n, N_CHANNELS, rows, cols), dtype=np.float32)
    x[:, 0] = 1.0
    hidden = b == HIDDEN
    x[:, 1] = hidden
    for k in range(9):
        x[:, 2 + k] = b == k
    n_hidden = np.maximum(hidden.sum(axis=(1, 2)), 1)
    x[:, 11] = (total_mines / n_hidden)[:, None, None]
    return x[0] if single else x


# ----------------------------------------------------------------------
# 2. The network
# ----------------------------------------------------------------------
class MineNet(nn.Module):
    """
    A fully convolutional network: only 3x3 convolutions, no dense layers.

    * Each 3x3 layer lets a cell look one step further out, so with 8 layers
      every prediction can use a 17x17 window around the cell. Minesweeper
      logic is local, so this is plenty.
    * There are no layers that depend on the board size, so the *same*
      weights work on 9x9, 16x16 and 16x30 boards. That's useful for the
      curriculum later: train small, keep going on bigger boards.
    * The output is one number (a "logit") per cell. Sigmoid turns it into a
      probability between 0 and 1.
    """

    def __init__(self, width: int = 64, depth: int = 8):
        super().__init__()
        layers = [nn.Conv2d(N_CHANNELS, width, 3, padding=1), nn.ReLU()]
        for _ in range(depth - 1):
            layers += [nn.Conv2d(width, width, 3, padding=1), nn.ReLU()]
        layers.append(nn.Conv2d(width, 1, 1))  # 1x1 conv: 64 features -> 1 logit
        self.net = nn.Sequential(*layers)
        self.config = {"width": width, "depth": depth}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, channels, rows, cols) -> mine logits (batch, rows, cols)."""
        return self.net(x).squeeze(1)


def save_model(model: MineNet, path: str, extra: dict | None = None) -> None:
    torch.save({"config": model.config, "state_dict": model.state_dict(),
                **(extra or {})}, path)


def load_model(path: str) -> MineNet:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = MineNet(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def predict(model: MineNet, boards: list[np.ndarray], total_mines: int) -> np.ndarray:
    """Mine probability for every cell of every board (all the same size)."""
    x = torch.from_numpy(encode(np.stack(boards), total_mines))
    return torch.sigmoid(model(x).float()).numpy()


# ----------------------------------------------------------------------
# 3. The agent
# ----------------------------------------------------------------------
class CNNAgent:
    """
    Same interface as RuleBasedSolver: `agent.reset()`, `agent.act(obs)`.
    The policy is one line: click the hidden cell the network thinks is
    least likely to be a mine.
    """

    def __init__(self, model: MineNet, total_mines: int):
        self.model = model
        self.total_mines = total_mines
        self.last_probs: np.ndarray | None = None

    def reset(self) -> None:
        self.last_probs = None

    def act(self, board: np.ndarray) -> int:
        probs = predict(self.model, [board], self.total_mines)[0]
        self.last_probs = probs
        return pick_safest(board, probs)


def pick_safest(board: np.ndarray, probs: np.ndarray) -> int:
    """Index of the hidden cell with the lowest predicted mine probability."""
    masked = np.where(board == HIDDEN, probs, np.inf)  # never click open cells
    return int(np.argmin(masked))


# ----------------------------------------------------------------------
# 4. Training data
# ----------------------------------------------------------------------
def play_teacher_game(level: str, rng: np.random.Generator, every: int = 1):
    """
    Play one game with a teacher who can see the mines, and return snapshots
    (board, mine_map) taken before each click.

    The teacher only ever clicks safe cells, so games run to the end and we
    get boards from every stage: early, middle and nearly solved. To look like
    a real player, it usually clicks a safe cell next to the open area (where
    the information is), and occasionally a random safe cell anywhere.

    The teacher is only used to *create* boards. The labels come from the
    real mine positions, not from the teacher's choices, so the network learns
    "where are the mines", not "copy this player".
    """
    d = PRESETS[level]
    game = MinesweeperGame(d.rows, d.cols, d.mines, rng=rng)
    first = (int(rng.integers(d.rows)), int(rng.integers(d.cols)))
    game.reveal(*first)
    snapshots = []
    step = 0
    while not game.game_over:
        board = game.visible_board()
        if step % every == 0:
            snapshots.append((board, game.mines.copy()))
        step += 1
        safe_hidden = ~game.revealed & ~game.mines
        # Hidden cells touching an opened cell (the "frontier").
        padded = np.pad(game.revealed, 1)
        near_open = np.zeros_like(game.revealed)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                near_open |= padded[1 + dr:1 + dr + d.rows, 1 + dc:1 + dc + d.cols]
        frontier_safe = safe_hidden & near_open
        pool = frontier_safe if frontier_safe.any() and rng.random() > 0.1 else safe_hidden
        cells = np.flatnonzero(pool)
        r, c = divmod(int(rng.choice(cells)), d.cols)
        game.reveal(r, c)
    return snapshots


def make_dataset(level: str, games: int, seed: int, every: int = 1):
    """
    Snapshots from `games` teacher games on one level, as two arrays:
        boards (n, rows, cols) int8   what the player sees (encode() later)
        mines  (n, rows, cols) bool   where the mines really are: the labels
    Boards are stored raw and encoded one batch at a time during training,
    which keeps memory small enough for a laptop.
    """
    rng = np.random.default_rng(seed)
    boards, mines = [], []
    for _ in range(games):
        for board, mine_map in play_teacher_game(level, rng, every):
            boards.append(board)
            mines.append(mine_map)
    return np.stack(boards), np.stack(mines)


def play_own_games(model: MineNet, level: str, games: int, seed: int, every: int = 1):
    """
    Let the network play `games` games itself and keep snapshots of the boards
    it reached, labelled with the true mines (same format as make_dataset).

    Why: the teacher's games don't look exactly like the network's games. The
    network makes its own choices, reaches its own kinds of boards, and those
    are where its mistakes happen. Adding them to the training data and
    training again fixes exactly the situations it gets wrong. (This idea is
    called DAgger, "dataset aggregation".)
    """
    from .env import MinesweeperEnv

    envs = [MinesweeperEnv(level) for _ in range(games)]
    obs = [env.reset(seed=seed + i)[0] for i, env in enumerate(envs)]
    active, step = list(range(games)), 0
    boards, mines = [], []
    while active:
        probs = predict(model, [obs[i] for i in active], envs[0].difficulty.mines)
        still = []
        for i, p in zip(active, probs):
            game = envs[i].game
            if step % every == 0 and game.mines_placed:
                boards.append(obs[i])
                mines.append(game.mines.copy())
            obs[i], _, terminated, truncated, _ = envs[i].step(pick_safest(obs[i], p))
            if not (terminated or truncated):
                still.append(i)
        active, step = still, step + 1
    return np.stack(boards), np.stack(mines)
