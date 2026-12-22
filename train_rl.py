"""
Step 4: train the reinforcement learning (DQN) agent. No teacher, only rewards.

    python train_rl.py             # full run on beginner (see --games), laptop CPU
    python train_rl.py --quick     # tiny run (~1 min) to check everything works
    python train_rl.py --level intermediate --init models/rl_beginner.pt
                                   # curriculum: start from the easier level's network
    python watch_rl.py             # the same training, in a window you can watch

What happens, over and over:
  1. 32 games are played side by side. In each, the agent picks a click
     (epsilon-greedy: mostly its best guess, sometimes random to explore).
  2. Every click is stored in the replay buffer as
     (board, click, reward, next board, game over?).
  3. One training step: sample 128 random clicks from the buffer and nudge
     the network's Q-values towards  reward + gamma * best next Q.
  4. Every few thousand games, the agent plays 300 held-out boards with no
     exploring. That win rate is the learning curve, and the best version
     is saved to models/rl_<level>.pt.

Training boards use seeds from 1,000,000 up and the held-out check uses
seeds from 2,000,000 up, so neither overlaps with the evaluation boards
(seeds 0-999) used by evaluate.py.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time

import numpy as np
import torch

from minesweeper import MinesweeperEnv
from minesweeper.env import Rewards
from minesweeper.dqn import (DQNLearner, QNet, ReplayBuffer, choose_actions,
                             load_model, play_greedy, save_model)

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN_SEEDS = 1_000_000

# The env's default rewards give -0.3 for a safe click with no open
# neighbour (a "blind guess"). For a learner that matters: a safe blind
# guess then scores worse than a risky click next to the open area, so the
# agent learns to prefer a 40% frontier cell over a 12% cell elsewhere.
# Rewarding every safe click the same (+0.3) removes that bias, and won
# more games in our tests (see docs/4-reinforcement-learning.md).
RL_REWARDS = Rewards(guess=0.3)
CHECK_SEEDS = 2_000_000

# With --snapshots, copies of the network are saved after this many games, for
# training_replay.py --agent rl. Closer together early on, when it changes fastest.
SNAPSHOT_GAMES = [0, 250, 500, 1_000, 2_000, 3_000, 4_000, 6_000, 8_000, 10_000,
                  12_000, 14_000, 16_000, 20_000, 24_000, 28_000, 32_000, 40_000,
                  48_000, 56_000, 64_000, 72_000, 80_000]


class Trainer:
    """
    The whole training loop, one `iteration()` at a time, so the same code
    runs headless (train_rl.py) or behind the live window (watch_rl.py).
    """

    def __init__(self, level="beginner", games=80_000, n_envs=32, batch_size=128,
                 lr=3e-4, gamma=0.1, eps_start=1.0, eps_end=0.01, eps_fraction=0.3,
                 buffer_size=100_000, warmup=2_000, check_every=2_000,
                 check_games=300, seed=0, init=None, out=None, rewards=None,
                 average_decay=0.0, snapshots=None):
        self.level, self.games, self.batch_size, self.lr = level, games, batch_size, lr
        self.eps_start, self.eps_end = eps_start, eps_end
        self.eps_games = max(1, int(games * eps_fraction))
        self.warmup, self.check_every, self.check_games = warmup, check_every, check_games
        self.out = out or os.path.join(HERE, "models", f"rl_{level}.pt")
        self.log_path = os.path.splitext(self.out)[0] + "_log.json"

        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.model = load_model(init).train() if init else QNet()
        self.envs = [MinesweeperEnv(level, rewards=rewards or RL_REWARDS)
                     for _ in range(n_envs)]
        d = self.envs[0].difficulty
        self.mines = d.mines
        self.buffer = ReplayBuffer(buffer_size, d.rows, d.cols)
        self.learner = DQNLearner(self.model, d.mines, d.cols, lr=lr, gamma=gamma,
                                  seed=seed, average_decay=average_decay)
        self.snapshots = snapshots
        self.snapshots_due = list(SNAPSHOT_GAMES) if snapshots else []
        self.next_seed = TRAIN_SEEDS
        self.obs = [self._reset(env) for env in self.envs]

        # Progress, read by the live window (under `lock`).
        self.lock = threading.Lock()
        self.games_done = 0
        self.recent = []          # won? for each finished training game
        self.curve = []           # (games played, held-out win rate)
        self.best = -1.0
        self.losses = []
        self.started = time.time()

    def _reset(self, env):
        obs, _ = env.reset(seed=self.next_seed)
        self.next_seed += 1
        return obs

    @property
    def epsilon(self) -> float:
        frac = min(1.0, self.games_done / self.eps_games)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    @property
    def finished(self) -> bool:
        return self.games_done >= self.games

    def iteration(self) -> None:
        """One click in every game, then one training step."""
        self.save_due_snapshots()
        boards = np.stack(self.obs)
        self.model.eval()
        actions = choose_actions(self.model, boards, self.mines, self.epsilon, self.rng)
        self.model.train()
        for i, (env, a) in enumerate(zip(self.envs, actions)):
            next_obs, reward, terminated, truncated, info = env.step(int(a))
            self.buffer.add(boards[i], a, reward, next_obs, float(terminated))
            if terminated or truncated:
                self.recent.append(bool(info["won"]))
                self.games_done += 1
                if self.games_done % self.check_every == 0:
                    self.check()
                next_obs = self._reset(env)
            self.obs[i] = next_obs

        if len(self.buffer) >= self.warmup:
            # Learning rate: full speed while exploring, then a smooth
            # (cosine) slowdown to 1/10, so late updates fine-tune instead
            # of jumping around.
            late = max(0.0, (self.games_done - self.eps_games)
                       / max(1, self.games - self.eps_games))
            for g in self.learner.optimizer.param_groups:
                g["lr"] = self.lr * (0.1 + 0.45 * (1 + np.cos(np.pi * min(1.0, late))))
            with self.lock:
                self.losses.append(self.learner.train_step(self.buffer, self.batch_size))

    def check(self) -> float:
        """Win rate with no exploring, on held-out boards. Saves the best model."""
        self.model.eval()
        tested = self.learner.average
        seeds = range(CHECK_SEEDS, CHECK_SEEDS + self.check_games)
        rate = float(play_greedy(tested, self.level, seeds).mean())
        self.model.train()
        with self.lock:
            self.curve.append((self.games_done, rate))
        if rate > self.best:
            self.best = rate
            save_model(tested, self.out, {"level": self.level,
                                              "games": self.games_done})
        self.save_log()
        return rate

    def save_log(self) -> None:
        with open(self.log_path, "w") as f:
            json.dump({"level": self.level, "curve": self.curve,
                       "best": self.best}, f)

    def save_due_snapshots(self) -> None:
        """Save a half-precision copy (about 0.5 MB) at each SNAPSHOT_GAMES mark."""
        while self.snapshots_due and self.games_done >= self.snapshots_due[0]:
            mark = self.snapshots_due.pop(0)
            os.makedirs(self.snapshots, exist_ok=True)
            state = {k: v.half() for k, v in self.learner.average.state_dict().items()}
            torch.save({"config": self.model.config, "state_dict": state,
                        "games": mark, "epsilon": self.epsilon},
                       os.path.join(self.snapshots, f"games_{mark:06d}.pt"))

    def snapshot(self) -> QNet:
        """A frozen copy of the current network, safe to use from another thread."""
        with self.lock:
            copy = QNet(**self.model.config)
            copy.load_state_dict(self.model.state_dict())
        return copy.eval()

    def status(self) -> str:
        last = self.recent[-500:]
        win = np.mean(last) if last else 0.0
        loss = np.mean(self.losses[-200:]) if self.losses else float("nan")
        return (f"games {self.games_done:>7,}  epsilon {self.epsilon:.2f}  "
                f"training win rate {win:6.1%}  loss {loss:.4f}  "
                f"{time.time() - self.started:5.0f}s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="beginner",
                        choices=["beginner", "intermediate", "expert"])
    parser.add_argument("--games", type=int, default=80_000)
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--guess-reward", type=float, default=RL_REWARDS.guess,
                        help="reward for a safe blind guess (the env's default is -0.3)")
    parser.add_argument("--eps-start", type=float,
                        help="chance of a random click at the start (default 1, or "
                             "0.05 with --init: that network already plays sensibly)")
    parser.add_argument("--eps-end", type=float, default=0.01)
    parser.add_argument("--eps-fraction", type=float,
                        help="share of training spent exploring (default 0.3, or 0.1 with --init)")
    parser.add_argument("--bf16", action="store_true",
                        help="16-bit maths: much faster on CPUs with bfloat16 support")
    parser.add_argument("--average-decay", type=float, default=0.0,
                        help="test and save a running average of the weights, e.g. 0.999")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--init", help="start from this saved network")
    parser.add_argument("--out", help="where to save (default models/rl_<level>.pt)")
    parser.add_argument("--snapshots", help="folder to save copies of the network in "
                        "along the way, for training_replay.py --agent rl")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    kw = dict(level=args.level, games=args.games, gamma=args.gamma, lr=args.lr,
              init=args.init, out=args.out, average_decay=args.average_decay,
              snapshots=args.snapshots,
              eps_end=args.eps_end)
    kw["eps_start"] = args.eps_start if args.eps_start is not None else (0.05 if args.init else 1.0)
    kw["eps_fraction"] = (args.eps_fraction if args.eps_fraction is not None
                          else (0.1 if args.init else 0.3))
    kw["rewards"] = Rewards(guess=args.guess_reward)
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.quick:
        kw.update(games=1_000, warmup=500, check_every=500, check_games=50)
    t = Trainer(**kw)
    print(f"Training DQN on {args.level} for {t.games:,} games\n")
    last_print = 0
    while not t.finished:
        # cache_enabled=False: otherwise autocast could reuse stale 16-bit weights.
        with torch.autocast("cpu", torch.bfloat16, enabled=args.bf16, cache_enabled=False):
            t.iteration()
        if t.games_done - last_print >= 500:
            last_print = t.games_done
            line = t.status()
            if t.curve and t.curve[-1][0] == t.games_done - t.games_done % t.check_every:
                line += f"   held-out win rate {t.curve[-1][1]:.1%}"
            print(line, flush=True)
    t.save_due_snapshots()   # the finished network
    print(f"\nBest held-out win rate {t.best:.1%}, saved to {t.out}")


if __name__ == "__main__":
    main()
