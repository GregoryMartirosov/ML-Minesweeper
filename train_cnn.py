"""
Step 3: train the CNN to predict which hidden cells are mines.

    python train_cnn.py               # full run, about 15-20 min on a laptop CPU
    python train_cnn.py --quick       # tiny run (~1 min) to check everything works

It also saves snapshots of the network along the way (models/snapshots/),
which training_replay.py plays back to show the network learning.

What happens:
  1. Make training data: practice games played by a teacher who can see the
     mines (see `play_teacher_game` in minesweeper/cnn.py). Every board
     snapshot is labelled with where the mines really are.
  2. Train: show the network batches of boards, compare its mine
     probabilities with the true mines (binary cross-entropy, on hidden cells
     only), and nudge the weights to reduce the error (Adam optimizer).
  3. After each epoch, check on held-out boards it never trained on, and keep
     the best version in models/cnn.pt.

The training boards use seeds from 1,000,000 up, so they never overlap with
the evaluation boards (seeds 0-999).
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from minesweeper.cnn import (MineNet, encode, load_model, make_dataset,
                             play_own_games, save_model)
from minesweeper.engine import PRESETS

# Paths are relative to this file, so the scripts work from any folder.
HERE = os.path.dirname(os.path.abspath(__file__))

LEVELS = ["beginner", "intermediate", "expert"]


def batches(data, batch_size, rng):
    """Shuffled (level, indices) batches. Each batch holds one board size."""
    out = []
    for level, (boards, _) in data.items():
        idx = rng.permutation(len(boards))
        out += [(level, idx[i:i + batch_size]) for i in range(0, len(idx), batch_size)]
    rng.shuffle(out)
    return out


def flip(boards, mines, rng):
    """
    Data augmentation: a board mirrored left-right or upside-down is just as
    valid a Minesweeper board, with the mines mirrored the same way. Random
    flips give the network 4x as many different-looking examples for free.
    """
    if rng.random() < 0.5:
        boards, mines = boards[:, ::-1], mines[:, ::-1]
    if rng.random() < 0.5:
        boards, mines = boards[:, :, ::-1], mines[:, :, ::-1]
    return np.ascontiguousarray(boards), np.ascontiguousarray(mines)


def loss_on(model, boards, mines, level):
    """
    Binary cross-entropy between predicted and true mines, averaged over the
    hidden cells only. Open cells are obviously not mines, so grading them
    would only teach the network something trivial.
    """
    x = torch.from_numpy(encode(boards, PRESETS[level].mines))
    y = torch.from_numpy(mines.astype(np.float32))
    hidden = x[:, 1]
    logits = model(x)
    per_cell = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return (per_cell * hidden).sum() / hidden.sum(), logits, hidden


@torch.no_grad()
def validate(model, data):
    """
    Loss on held-out boards the network never trains on. If training loss
    keeps falling but this rises, the network is memorising its training
    boards instead of learning general patterns ("overfitting").
    """
    model.eval()
    report = {}
    for level, (boards, mines) in data.items():
        total = 0.0
        for i in range(0, len(boards), 256):
            loss, _, _ = loss_on(model, boards[i:i + 256], mines[i:i + 256], level)
            total += loss.item() * len(boards[i:i + 256])
        report[level] = total / len(boards)
    model.train()
    return report


class Snapshots:
    """
    Saves a copy of the network at chosen moments during training, so
    training_replay.py can show it improving: the untrained network first,
    then many snapshots early on (when it changes fastest), fewer later.
    Stored at half precision (about 0.5 MB each) to keep the download small.
    """

    EARLY = [0, 10, 20, 35, 50, 75, 100, 150, 200, 300, 400, 550, 700, 900,
             1200, 1600, 2000, 2600]

    def __init__(self, folder, batch_size, every_late=800):
        self.folder, self.batch_size, self.every_late = folder, batch_size, every_late
        self.step, self.saved = 0, []
        if folder:
            os.makedirs(folder, exist_ok=True)

    def after_step(self, model, round_no, force=False):
        s = self.step
        due = s in self.EARLY or (s > self.EARLY[-1] and s % self.every_late == 0)
        if self.folder and (due or force) and s not in self.saved:
            self.saved.append(s)
            state = {k: v.half() for k, v in model.state_dict().items()}
            torch.save({"config": model.config, "state_dict": state, "step": s,
                        "boards_seen": s * self.batch_size, "round": round_no},
                       os.path.join(self.folder, f"step_{s:05d}.pt"))


def train_epochs(model, train, val, epochs, lr, args, rng, best=float("inf"),
                 snaps=None, round_no=1):
    """The training loop. Saves the version with the lowest validation loss."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    # Lower the learning rate smoothly to near zero by the last epoch:
    # big steps early to learn fast, small steps late to settle in.
    steps = epochs * len(batches(train, args.batch, rng))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for epoch in range(1, epochs + 1):
        t0, total, n = time.time(), 0.0, 0
        for level, idx in batches(train, args.batch, rng):
            boards, mines = flip(*(a[idx] for a in train[level]), rng)
            loss, _, _ = loss_on(model, boards, mines, level)
            opt.zero_grad()      # clear last batch's gradients
            loss.backward()      # work out how each weight affected the error
            opt.step()           # nudge every weight to reduce the error
            sched.step()
            total, n = total + loss.item(), n + 1
            if snaps:
                snaps.step += 1
                snaps.after_step(model, round_no)
        report = validate(model, val)
        val_loss = np.mean(list(report.values()))
        line = "  ".join(f"{lv[:5]} {r:.3f}" for lv, r in report.items())
        print(f"  epoch {epoch}  train loss {total / n:.3f}  "
              f"validation loss: {line}  ({time.time() - t0:.0f}s)")
        if val_loss < best:
            best = val_loss
            save_model(model, args.out, {"val": report})
    if snaps:
        snaps.after_step(model, round_no, force=True)  # end of each round
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="tiny run to test the pipeline")
    parser.add_argument("--epochs", type=int, default=4, help="round 1 epochs")
    parser.add_argument("--epochs2", type=int, default=3, help="round 2 epochs")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", default=os.path.join(HERE, "models", "cnn.pt"))
    parser.add_argument("--snapshots", default=os.path.join(HERE, "models", "snapshots"),
                        help="folder for the replay snapshots ('' to skip)")
    args = parser.parse_args()

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    # Games of practice per level. Bigger boards give more snapshots per game.
    games = {"beginner": 6000, "intermediate": 1600, "expert": 500}
    if args.quick:
        games = {k: max(v // 30, 5) for k, v in games.items()}
        args.epochs = args.epochs2 = 1

    print("Making training data (teacher games)...")
    t0 = time.time()
    train, val = {}, {}
    for i, level in enumerate(LEVELS):
        # every=6: keep every 6th snapshot, so the data isn't 6 near-copies
        # of each board. Seeds far from 0-999 so no evaluation board leaks in.
        train[level] = make_dataset(level, games[level], seed=1_000_000 + i, every=6)
        val[level] = make_dataset(level, max(games[level] // 10, 3), seed=2_000_000 + i, every=3)
        print(f"  {level:<13} {len(train[level][0]):>7} training boards, "
              f"{len(val[level][0]):>6} validation boards")
    print(f"  ({time.time() - t0:.0f}s)\n")

    model = MineNet()
    print(f"Network: {sum(p.numel() for p in model.parameters()):,} weights\n")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    # Round 1: learn from the teacher's boards.
    print("Round 1: training on teacher boards")
    snaps = Snapshots(args.snapshots, args.batch)
    snaps.after_step(model, 1)  # the untrained network
    train_epochs(model, train, val, args.epochs, args.lr, args, rng,
                 snaps=snaps, round_no=1)

    # Round 2: let the network play, add the boards IT reached, keep training.
    print("\nRound 2: the network plays its own games; adding those boards")
    model = load_model(args.out)  # continue from the best round-1 version
    model.train()
    t0 = time.time()
    for i, level in enumerate(LEVELS):
        own = play_own_games(model, level, games[level] // 2,
                             seed=3_000_000 + 10_000 * i, every=3)
        train[level] = tuple(np.concatenate([a, b]) for a, b in zip(train[level], own))
        print(f"  {level:<13} +{len(own[0]):>6} boards from its own games")
    print(f"  ({time.time() - t0:.0f}s)")
    train_epochs(model, train, val, args.epochs2, args.lr / 3, args, rng,
                 best=float("inf"), snaps=snaps, round_no=2)

    if args.snapshots:
        print(f"Saved {len(snaps.saved)} snapshots for the replay in {args.snapshots}/")
    print(f"\nSaved the best model to {args.out}")


if __name__ == "__main__":
    main()
