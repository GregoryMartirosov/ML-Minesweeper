"""
Watch the reinforcement learning agent learn, live.

    python watch_rl.py                    # train on beginner and watch
    python watch_rl.py --games 15000      # shorter run (stops around 70-80%)
    python watch_rl.py --delay 0.03       # faster moves on the showcase board

Training (exactly the loop in train_rl.py) runs in the background. Meanwhile
the window keeps playing showcase games with the newest version of the
network: before each game it grabs a copy of the network as it is *right
now*, then plays a fresh board with no exploring. So you see:

    * the first games: clicks that look random, then a mine almost at once
    * a few thousand games in: it opens areas and clears the easy parts
    * later: whole boards solved, and the win-rate chart climbing towards
      the rule-based solver and the step-3 CNN

The chart shows two lines:
    light blue  win rate of the training games (last 500), which include
                random exploring clicks, so it starts lower
    dark blue   win rate on 300 held-out boards with no exploring, measured
                every 2,000 games: the real learning curve

Keys: Space pause/resume the showcase (training keeps going),
      + / - faster/slower, Esc quit.

The best network is saved to models/rl_<level>_live.pt as training goes,
so watching never overwrites the fully trained models/rl_<level>.pt.
"""

import argparse
import os
import threading
import tkinter as tk

import numpy as np
import torch

from gui_demo import BG, CELL, GUESS_COLOUR, LEVELS, LOGIC_COLOUR, MinesweeperDemo
from minesweeper import MinesweeperEnv
from minesweeper.dqn import DQNAgent
from train_rl import Trainer

# Reference win rates from steps 2 and 3 (1000 evaluation boards).
SOLVER = {"beginner": 0.965, "intermediate": 0.865, "expert": 0.49}
CNN = {"beginner": 0.959, "intermediate": 0.826, "expert": 0.338}
SHOWCASE_SEEDS = 3_000_000
HERE = os.path.dirname(os.path.abspath(__file__))
CHART_H = 170


class Player:
    """Wraps DQNAgent with the attributes the board drawing code reads."""

    def __init__(self, model, total_mines):
        self.agent = DQNAgent(model, total_mines)
        self.known_mines = set()   # the agent keeps no list of proven mines
        self.last_move_was_guess = False
        self.guesses = 0

    def reset(self):
        self.agent.reset()

    def act(self, obs):
        return self.agent.act(obs)


class LiveTraining(MinesweeperDemo):
    def __init__(self, root, trainer: Trainer, delay: float):
        self.trainer = trainer
        self.chart = None
        self.light = []                  # (games, training win rate) samples
        self.shown = self.shown_wins = 0
        self.next_showcase = SHOWCASE_SEEDS
        super().__init__(root, trainer.level, SHOWCASE_SEEDS, delay, model=True)
        root.title("ML Minesweeper: watch reinforcement learning, live")
        for key in ("n", "r", "1", "2", "3", "h"):
            root.unbind(key)

        self.chart = tk.Canvas(root, width=max(460, int(self.canvas["width"]) + 20),
                               height=CHART_H, bg="#ffffff", highlightthickness=0)
        self.chart.pack(padx=8, pady=(0, 8))
        self.train_label = tk.Label(root, font=("Consolas", 10), bg=BG, anchor="w")
        self.train_label.pack(fill="x", padx=10, pady=(0, 8))
        self.poll()

    # ---------- showcase games ----------

    def new_game(self, level, seed):
        """A fresh board, played by a copy of the network as it is right now."""
        if self.job:
            self.root.after_cancel(self.job)
        self.level, self.seed = level, seed
        self.env = MinesweeperEnv(level)
        self.solver = Player(self.trainer.snapshot(), self.env.difficulty.mines)
        self.trained_games = self.trainer.games_done
        self.obs, _ = self.env.reset(seed=seed)
        self.solver.reset()
        self.moves, self.last, self.done, self.won = 0, None, False, False
        self.canvas.config(width=self.env.cols * CELL, height=self.env.rows * CELL)
        self.title_label.config(
            text=f"Showcase game {self.shown + 1}  |  agent after "
                 f"{self.trained_games:,} training games")
        self.set_status("New board. The first click is always safe.")
        self.draw()
        self.schedule(self.think, 400)

    def think(self):
        if self.paused or self.done:
            return
        action = self.solver.act(self.obs)
        r, c = divmod(action, self.env.cols)
        q = float(self.solver.agent.last_q[r, c])
        sure = q > 0   # it expects this click to pay off
        self.draw(target=(r, c), colour=LOGIC_COLOUR if sure else GUESS_COLOUR)
        self.set_status(f"Clicking row {r}, col {c}.  Q = {q:+.2f}  "
                        f"({'expects a safe, useful click' if sure else 'not confident'})",
                        LOGIC_COLOUR if sure else GUESS_COLOUR)
        self.schedule(lambda: self.click(action), self.delay_ms)

    def click(self, action):
        r, c = divmod(action, self.env.cols)
        self.obs, _, terminated, truncated, info = self.env.step(action)
        self.moves += 1
        self.last = (r, c, False)
        self.done = terminated or truncated
        self.won = bool(info["won"])
        self.draw()
        if not self.done:
            return self.schedule(self.think, 1)
        self.shown += 1
        self.shown_wins += self.won
        if self.won:
            self.set_status(f"SOLVED in {self.moves} moves!", LOGIC_COLOUR)
        else:
            self.set_status(f"Boom. Hit a mine on move {self.moves}. "
                            f"Next board with a newer network...", "#d00000")
        self.next_showcase += 1
        self.schedule(lambda: self.new_game(self.level, self.next_showcase),
                      1500 if self.won else 900)

    def toggle_pause(self):
        super().toggle_pause()
        if not self.paused:
            self.stats.config(text="")

    # ---------- training progress ----------

    def poll(self):
        t = self.trainer
        with t.lock:
            recent = t.recent[-500:]
            if recent and (not self.light or t.games_done - self.light[-1][0] >= 250):
                self.light.append((t.games_done, float(np.mean(recent))))
        state = "FINISHED" if t.finished else "training"
        self.train_label.config(
            text=f"{state}: {t.status()}\nshowcase games won: "
                 f"{self.shown_wins} / {self.shown}")
        self.draw_chart()
        self.root.after(500, self.poll)

    def draw_chart(self):
        cv, t = self.chart, self.trainer
        if cv is None:
            return
        cv.delete("all")
        w, h = int(cv["width"]), CHART_H
        left, right, top, bottom = 44, 12, 24, h - 22
        cv.create_text(left, 11, anchor="w", font=("Segoe UI", 9, "bold"),
                       text=f"Win rate on {t.level} while training")
        x_of = lambda g: left + (w - left - right) * g / t.games
        y_of = lambda v: bottom - v * (bottom - top)
        for frac in (0, 0.5, 1):
            cv.create_line(left, y_of(frac), w - right, y_of(frac), fill="#e4e4e4")
            cv.create_text(left - 6, y_of(frac), anchor="e", font=("Segoe UI", 8),
                           text=f"{frac:.0%}")
        cv.create_text(left, h - 9, anchor="w", font=("Segoe UI", 8), text="0")
        cv.create_text(w - right, h - 9, anchor="e", font=("Segoe UI", 8),
                       text=f"{t.games:,} games")

        for value, name, dy in ((SOLVER[t.level], "rule-based solver", -7),
                                (CNN[t.level], "CNN (step 3)", 8)):
            cv.create_line(left, y_of(value), w - right, y_of(value),
                           fill="#999999", dash=(4, 3))
            cv.create_text(left + 4, y_of(value) + dy, anchor="w",
                           font=("Segoe UI", 8), fill="#666666", text=name)

        if len(self.light) > 1:
            cv.create_line(*[v for g, r in self.light for v in (x_of(g), y_of(r))],
                           fill="#9ec5fe", width=2)
        with t.lock:
            curve = list(t.curve)
        pts = [(x_of(g), y_of(r)) for g, r in curve]
        if len(pts) > 1:
            cv.create_line(*[v for p in pts for v in p], fill="#1f6feb", width=2)
        for x, y in pts:
            cv.create_oval(x - 3, y - 3, x + 3, y + 3, fill="#1f6feb", outline="")
        if pts:
            x, y = pts[-1]
            cv.create_text(x - 6, y - 10, anchor="e", font=("Segoe UI", 9, "bold"),
                           fill="#1f6feb", text=f"{curve[-1][1]:.0%}")
        cv.create_line(x_of(t.games_done), top, x_of(t.games_done), bottom,
                       fill="#ff8c00")


def train_forever(trainer: Trainer, stop: threading.Event):
    while not trainer.finished and not stop.is_set():
        trainer.iteration()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("level", nargs="?", default="beginner", choices=LEVELS)
    parser.add_argument("--games", type=int, default=30_000,
                        help="training games (30,000: about 20-30 min on a laptop CPU; "
                             "train_rl.py's full run is 80,000)")
    parser.add_argument("--delay", type=float, default=0.12,
                        help="seconds between showcase moves")
    parser.add_argument("--out", help="where to save (default models/rl_<level>_live.pt)")
    args = parser.parse_args()

    try:  # sharp text on high-DPI Windows screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    # Leave a core free so the window stays smooth while training runs.
    torch.set_num_threads(max(1, (torch.get_num_threads() or 2) - 1))
    out = args.out or os.path.join(HERE, "models", f"rl_{args.level}_live.pt")
    trainer = Trainer(level=args.level, games=args.games, out=out)
    stop = threading.Event()
    threading.Thread(target=train_forever, args=(trainer, stop), daemon=True).start()

    root = tk.Tk()
    root.configure(bg=BG)
    LiveTraining(root, trainer, args.delay)
    root.mainloop()
    stop.set()


if __name__ == "__main__":
    main()
