"""
Step 4: reinforcement learning with a Deep Q-Network (DQN).

The CNN in step 3 learned from a teacher who could see the mines. This agent
gets no teacher and no answer key. It only sees the board, clicks, and gets
the env's reward (+1 win, -1 mine, +0.3 safe progress, -0.3 blind guess).
Everything it knows, it learns from those rewards by trial and error.

The pieces, in the order the data flows:

  1. `QNet`          the network. Same shape as the step-3 CNN (MineNet), but
                     its output means something different: for every cell, a
                     "Q-value" = how much reward the agent expects if it
                     clicks there now.
  2. `choose_actions` epsilon-greedy: usually click the highest-Q hidden cell,
                     but with probability epsilon click a random hidden cell,
                     so the agent keeps exploring.
  3. `ReplayBuffer`  memory of past clicks (board, click, reward, next board).
                     Training samples random batches from it, so the network
                     doesn't just learn from its last few, very similar moves.
  4. `DQNLearner`    one training step: nudge Q(board, click) towards
                     reward + gamma * (best Q on the next board).
  5. `DQNAgent`      plays the game with the trained network (no exploring).

The training loop lives in `train_rl.py`, and the live view in `watch_rl.py`.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F

from .cnn import MineNet, encode, load_model, save_model
from .engine import HIDDEN

__all__ = ["QNet", "ReplayBuffer", "DQNLearner", "DQNAgent", "choose_actions",
           "q_values", "load_model", "save_model"]

# The network shape is exactly the step-3 CNN: 8 layers of 3x3 convolutions,
# one output per cell, works on any board size. Only the meaning of the
# output (and the way it is trained) changes, which makes the comparison fair.
QNet = MineNet


@torch.no_grad()
def q_values(model: MineNet, boards: list[np.ndarray] | np.ndarray,
             total_mines: int) -> np.ndarray:
    """Q-value for every cell of every board (all the same size)."""
    x = torch.from_numpy(encode(np.asarray(boards), total_mines))
    return model(x).float().numpy()


def best_hidden(boards: np.ndarray, q: np.ndarray) -> np.ndarray:
    """For each board, the flat index of the hidden cell with the highest Q."""
    masked = np.where(boards == HIDDEN, q, -np.inf)  # never click open cells
    return masked.reshape(len(boards), -1).argmax(axis=1)


def choose_actions(model: MineNet, boards: np.ndarray, total_mines: int,
                   epsilon: float, rng: np.random.Generator) -> np.ndarray:
    """
    Epsilon-greedy over hidden cells, for a batch of boards.

    Exploration matters: early on the network's Q-values are random noise, so
    "always click the best-looking cell" would keep repeating the same bad
    habits. Clicking randomly some of the time lets the agent stumble on what
    works. Epsilon starts at 1 (all random) and shrinks during training.
    """
    actions = best_hidden(boards, q_values(model, boards, total_mines))
    for i in np.flatnonzero(rng.random(len(boards)) < epsilon):
        actions[i] = rng.choice(np.flatnonzero(boards[i].ravel() == HIDDEN))
    return actions


# ----------------------------------------------------------------------
# Replay buffer
# ----------------------------------------------------------------------
class ReplayBuffer:
    """
    A fixed-size ring of past transitions (board, action, reward, next board,
    done). When it is full, the oldest are overwritten.

    Boards are stored raw as int8 (81 bytes for beginner), so 100k
    transitions take a few MB.
    """

    def __init__(self, capacity: int, rows: int, cols: int):
        self.capacity = capacity
        self.boards = np.zeros((capacity, rows, cols), dtype=np.int8)
        self.next_boards = np.zeros((capacity, rows, cols), dtype=np.int8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def add(self, board, action, reward, next_board, done) -> None:
        i = self.pos
        self.boards[i], self.next_boards[i] = board, next_board
        self.actions[i], self.rewards[i], self.dones[i] = action, reward, done
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator):
        idx = rng.integers(0, self.size, batch_size)
        return (self.boards[idx], self.actions[idx], self.rewards[idx],
                self.next_boards[idx], self.dones[idx])

    def __len__(self) -> int:
        return self.size


def augment(boards, actions, next_boards, cols, rng):
    """
    Random mirror flips, the same trick as in step 3: a mirrored board is
    just as valid, as long as the clicked cell is mirrored the same way.
    One flip choice per batch keeps it simple and fast.
    """
    rows = boards.shape[1]
    r, c = np.divmod(actions, cols)
    if rng.random() < 0.5:                        # upside-down
        boards, next_boards, r = boards[:, ::-1], next_boards[:, ::-1], rows - 1 - r
    if rng.random() < 0.5:                        # left-right
        boards, next_boards, c = boards[:, :, ::-1], next_boards[:, :, ::-1], cols - 1 - c
    return (np.ascontiguousarray(boards), r * cols + c,
            np.ascontiguousarray(next_boards))


# ----------------------------------------------------------------------
# Learning
# ----------------------------------------------------------------------
class DQNLearner:
    """
    The DQN update (Mnih et al., 2015, the Atari paper), with a few
    stabilisers:

    * Target network: a frozen copy of the network, refreshed every
      `target_every` steps, provides the "best Q on the next board" part of
      the target. Without it the network chases its own moving predictions
      and training can blow up.
    * Averaged weights (optional): `average` is a slow-moving average of the
      network's weights over roughly the last 1 / (1 - average_decay) steps.
      The live network wobbles from step to step; averaging cancels much of
      that noise, so the averaged copy is the one we test and save.
    * Huber loss + gradient clipping: a few surprising rewards can't produce
      huge updates.

    The target for a click is the Bellman equation:

        Q(board, click)  <-  reward + gamma * max Q_target(next board, any hidden cell)

    and just `reward` if the game ended. gamma (the discount) says how much
    future clicks matter. In Minesweeper each click is close to its own
    decision, so a small gamma (we use 0.1) makes learning much faster: the
    agent mostly asks "will *this* click be safe and useful?"
    """

    def __init__(self, model: MineNet, total_mines: int, cols: int,
                 lr: float = 3e-4, gamma: float = 0.1, target_every: int = 500,
                 seed: int = 0, average_decay: float = 0.0):
        self.model = model
        self.average_decay = average_decay
        # With no averaging, the "average" simply is the live network.
        self.average = copy.deepcopy(model).eval() if average_decay else model
        self.target = copy.deepcopy(model).eval()
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.total_mines = total_mines
        self.cols = cols
        self.gamma = gamma
        self.target_every = target_every
        self.steps = 0
        self.rng = np.random.default_rng(seed)

    def train_step(self, buffer: ReplayBuffer, batch_size: int = 128) -> float:
        boards, actions, rewards, next_boards, dones = buffer.sample(batch_size, self.rng)
        boards, actions, next_boards = augment(boards, actions, next_boards,
                                               self.cols, self.rng)

        x = torch.from_numpy(encode(boards, self.total_mines))
        q = self.model(x).flatten(1)                                 # (batch, cells)
        q_taken = q.gather(1, torch.from_numpy(actions)[:, None]).squeeze(1)

        with torch.no_grad():
            nx = torch.from_numpy(encode(next_boards, self.total_mines))
            next_q = self.target(nx).flatten(1)
            hidden = nx[:, 1].flatten(1).bool()
            next_q = next_q.masked_fill(~hidden, -1e9).max(dim=1).values
            done = torch.from_numpy(dones)
            # A finished game (or a board with nothing hidden) has no future.
            next_q = torch.where(hidden.any(1), next_q, torch.zeros_like(next_q))
            target = torch.from_numpy(rewards) + self.gamma * (1 - done) * next_q

        loss = F.smooth_l1_loss(q_taken, target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
        self.optimizer.step()

        if self.average_decay:
            with torch.no_grad():
                for avg, new in zip(self.average.parameters(), self.model.parameters()):
                    avg.lerp_(new, 1 - self.average_decay)

        self.steps += 1
        if self.steps % self.target_every == 0:
            self.target.load_state_dict(self.model.state_dict())
        return loss.item()


# ----------------------------------------------------------------------
# Playing
# ----------------------------------------------------------------------
class DQNAgent:
    """
    Same interface as RuleBasedSolver and CNNAgent: `reset()`, `act(obs)`.
    The policy: click the hidden cell with the highest Q-value. No exploring.
    """

    def __init__(self, model: MineNet, total_mines: int):
        self.model = model
        self.total_mines = total_mines
        self.last_q: np.ndarray | None = None

    def reset(self) -> None:
        self.last_q = None

    def act(self, board: np.ndarray) -> int:
        q = q_values(self.model, board[None], self.total_mines)
        self.last_q = q[0]
        return int(best_hidden(board[None], q)[0])


def play_greedy(model: MineNet, level: str, seeds) -> np.ndarray:
    """
    Play one game per seed with the greedy policy (no exploring), all games
    side by side so the network scores every board in one batch per move.
    Returns a bool array: won or not, per seed.
    """
    from .env import MinesweeperEnv

    seeds = list(seeds)
    envs = [MinesweeperEnv(level) for _ in seeds]
    obs = [env.reset(seed=s)[0] for s, env in zip(seeds, envs)]
    won = np.zeros(len(seeds), dtype=bool)
    active = list(range(len(seeds)))
    mines = envs[0].difficulty.mines if envs else 0
    while active:
        boards = np.stack([obs[i] for i in active])
        actions = best_hidden(boards, q_values(model, boards, mines))
        still = []
        for i, a in zip(active, actions):
            obs[i], _, terminated, truncated, info = envs[i].step(int(a))
            if terminated or truncated:
                won[i] = info["won"]
            else:
                still.append(i)
        active = still
    return won
