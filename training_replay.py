"""
Watch an agent learn: a replay of its training, made for video.

    python training_replay.py beginner --seed 10    # solved on attempt 12
    python training_replay.py expert --seed 0 --delay 0.03   # near misses, solved on attempt 22
    python training_replay.py --delay 0.02          # faster moves
    python training_replay.py --agent rl            # the reinforcement learning agent

During training (train_cnn.py) we saved snapshots of the network: untrained,
then after 10 batches of practice boards, 20, 35, ... up to the finished
model. This plays them back, in order, on ONE board:

    Attempt 1:  the untrained network plays the board. It clicks almost at
                random and hits a mine.
    Attempt 2:  the board resets, and the next snapshot (a bit more trained)
                tries the same board.
    ...         and so on, until a snapshot solves it.

The chart under the board shows each snapshot's win rate on 200 test boards
(from score_snapshots.py; 100 for expert), so you can see the overall skill climbing, not
just this one board.

With --agent rl, the copies come from RL training on beginner (train_rl.py).
Between two attempts the agent really played hundreds or thousands of practice
games and learned from the rewards. The attempts themselves are check-ins on
one fixed board: it doesn't learn from them. For learning as it happens, see
watch_rl.py.

Keys: Space pause/resume, + / - faster/slower, H show/hide the network's
mine chances (CNN only), Esc quit.
"""

import argparse
import glob
import json
import os
import tkinter as tk

from gui_demo import BG, LEVELS, LOGIC_COLOUR, MinesweeperDemo
from minesweeper.cnn import load_model

# Paths are relative to this file, so the scripts work from any folder.
HERE = os.path.dirname(os.path.abspath(__file__))

# The rule-based solver's win rates (step 2), drawn as a reference line.
SOLVER = {"beginner": 0.965, "intermediate": 0.865, "expert": 0.49}
CHART_H = 130


class TrainingReplay(MinesweeperDemo):
    PATTERN = "step_*.pt"
    MISSING = ("The repo ships with them in models/snapshots/; "
               "run train_cnn.py to make new ones.")
    TITLE = "ML Minesweeper: watch the neural network learn"

    def __init__(self, root, level, seed, delay, folder, start):
        self.files = sorted(glob.glob(os.path.join(folder, self.PATTERN)))
        if not self.files:
            raise SystemExit(f"No snapshots found in {os.path.abspath(folder)}\n"
                             + self.MISSING)
        self.replay_level = level
        scores_path = os.path.join(folder, "scores.json")
        self.scores = (json.load(open(scores_path)) if os.path.exists(scores_path)
                       else {})
        self.attempt = max(0, min(start - 1, len(self.files) - 1))
        self.chart = None
        self.finished = False
        super().__init__(root, level, seed, delay,
                         **self.model_args(level, self.load(self.attempt)))
        root.title(self.TITLE)
        self.title_label.config(width=46)   # so the window keeps one size in a recording
        # Fixed board: the inherited N / R / 1-2-3 keys would break the story.
        for key in ("n", "r", "1", "2", "3"):
            root.unbind(key)

        self.chart = tk.Canvas(root, bg="#ffffff", highlightthickness=1,
                               highlightbackground="#808080",
                               width=max(360, self.env.cols * 32), height=CHART_H)
        self.chart.pack(padx=8, pady=(0, 10))
        self.draw_chart()
        self.show_attempt_title()

    # ---------- snapshots ----------

    def model_args(self, level, model):
        return {"model": model}

    def load(self, i):
        self.model = load_model(self.files[i])
        self.info = self.score_row(i)
        return self.model

    def score_row(self, i):
        import torch
        name = os.path.basename(self.files[i])
        if name in self.scores:
            return self.scores[name]
        ckpt = torch.load(self.files[i], map_location="cpu", weights_only=False)
        return {"boards_seen": ckpt["boards_seen"]}

    def progress(self):
        seen = self.info["boards_seen"]
        return "untrained" if seen == 0 else f"trained on {seen:,} boards"

    def show_attempt_title(self):
        self.title_label.config(
            text=f"Attempt {self.attempt + 1} of {len(self.files)}   |   {self.progress()}")

    def new_game(self, level, seed):
        super().new_game(level, seed)
        if self.chart is not None:
            self.show_attempt_title()
            self.draw_chart()
            self.set_status("New attempt: same board, a more-trained network.")

    def next_attempt(self):
        self.attempt += 1
        self.load(self.attempt)
        self.new_game(self.level, self.seed)

    # ---------- game end ----------

    def click(self, action):
        super().click(action)
        if not self.done:
            return
        if self.won:
            self.finished = True
            self.set_status(f"SOLVED on attempt {self.attempt + 1}, "
                            f"{self.progress()}!", LOGIC_COLOUR)
        elif self.attempt + 1 < len(self.files):
            self.set_status(f"Attempt {self.attempt + 1}: hit a mine after "
                            f"{self.moves} moves. Training continues...", "#d00000")
            self.schedule(self.next_attempt, max(1500, self.delay_ms * 15))
        else:
            self.set_status("Hit a mine. That was the last snapshot: this board "
                            "beat the finished network.", "#d00000")

    # ---------- progress chart ----------

    def draw_chart(self):
        cv = self.chart
        if cv is None:
            return
        cv.delete("all")
        w, h = int(cv["width"]), CHART_H
        left, right, top, bottom = 44, 10, 22, h - 20
        cv.create_text(left, 10, anchor="w", font=("Segoe UI", 9, "bold"),
                       text=f"Win rate on {self.level} test boards, by snapshot")
        for frac in (0, 0.5, 1):
            y = bottom - frac * (bottom - top)
            cv.create_line(left, y, w - right, y, fill="#e4e4e4")
            cv.create_text(left - 6, y, anchor="e", font=("Segoe UI", 8),
                           text=f"{frac:.0%}")
        cv.create_text((left + w - right) / 2, h - 8, font=("Segoe UI", 8),
                       text="training progress \u2192")

        n = len(self.files)
        x_of = lambda i: left + (w - left - right) * i / max(n - 1, 1)
        y_of = lambda v: bottom - v * (bottom - top)

        ref = SOLVER[self.level]
        cv.create_line(left, y_of(ref), w - right, y_of(ref), fill="#888888", dash=(4, 3))
        cv.create_text(left + 4, y_of(ref) + 8, anchor="w", font=("Segoe UI", 8),
                       fill="#666666", text="rule-based solver")

        pts = []
        for i in range(self.attempt + 1):
            row = self.scores.get(os.path.basename(self.files[i]))
            if row and self.level in row:
                pts.append((x_of(i), y_of(row[self.level])))
        if len(pts) > 1:
            cv.create_line(*[c for p in pts for c in p], fill="#1f6feb", width=2)
        for x, y in pts:
            cv.create_oval(x - 2, y - 2, x + 2, y + 2, fill="#1f6feb", outline="")
        if pts:
            x, y = pts[-1]
            cv.create_oval(x - 5, y - 5, x + 5, y + 5, outline="#ff8c00", width=2)
            row = self.scores[os.path.basename(self.files[self.attempt])]
            cv.create_text(x + (8 if x < w / 2 else -8), y - 10,
                           anchor="w" if x < w / 2 else "e",
                           font=("Segoe UI", 9, "bold"), fill="#1f6feb",
                           text=f"{row[self.level]:.0%}")
        elif not self.scores:
            cv.create_text(w / 2, h / 2, fill="#888888", font=("Segoe UI", 9),
                           text="Run score_snapshots.py to fill in this chart")


class RLTrainingReplay(TrainingReplay):
    """The same replay, with copies saved while the RL agent trained."""

    PATTERN = "games_*.pt"
    MISSING = ("The repo ships with them in models/rl_snapshots/; run "
               "train_rl.py --snapshots models/rl_snapshots to make new ones.")
    TITLE = "ML Minesweeper: watch reinforcement learning"
    UNSURE_PAUSE_MS = 400    # early copies are unsure of nearly every click

    def model_args(self, level, model):
        return {"rl_models": {level: model}}

    def load(self, i):
        model = super().load(i)
        self.rl_models = {self.replay_level: model}
        return model

    def score_row(self, i):
        name = os.path.basename(self.files[i])
        return {"games": int(name[len("games_"):-len(".pt")])}

    def progress(self):
        games = self.info["games"]
        return "before any practice" if games == 0 else f"after {games:,} practice games"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("level", nargs="?", default="beginner", choices=LEVELS)
    parser.add_argument("--seed", type=int, default=0, help="which board to play")
    parser.add_argument("--delay", type=float, default=0.08,
                        help="seconds between moves")
    parser.add_argument("--start", type=int, default=1,
                        help="attempt to start from (skip the early ones)")

    parser.add_argument("--agent", choices=["cnn", "rl"], default="cnn")
    parser.add_argument("--folder", help="where the snapshots are (default: "
                        "models/snapshots for cnn, models/rl_snapshots for rl)")
    args = parser.parse_args()
    rl = args.agent == "rl"
    if rl and args.level != "beginner" and not args.folder:
        parser.error("the RL snapshots are from training on beginner only")
    args.folder = args.folder or os.path.join(
        HERE, "models", "rl_snapshots" if rl else "snapshots")

    try:  # sharp text on high-DPI Windows screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    root = tk.Tk()
    root.configure(bg=BG)
    (RLTrainingReplay if rl else TrainingReplay)(
        root, args.level, args.seed, args.delay, args.folder, args.start)
    root.mainloop()


if __name__ == "__main__":
    main()
