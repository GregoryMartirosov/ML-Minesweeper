"""
Watch the rule-based solver play Minesweeper on a graphical board.
Made for screen recordings. Uses tkinter, which comes with Python,
so there is nothing extra to install.

    python gui_demo.py                     # beginner, board seed 0
    python gui_demo.py expert --seed 1     # pick a level and a board
    python gui_demo.py intermediate --delay 0.1
    python gui_demo.py expert --seed 1 --agent cnn   # the neural network (step 3)
    python gui_demo.py expert --seed 4 --agent rl    # the RL agent (step 4)

Keys while it runs:
    Space   pause / resume          N   next board (seed + 1)
    R       replay this board       1 2 3   beginner / intermediate / expert
    + / -   faster / slower         Esc     quit

What you see:
    * Green outline: the last move was LOGIC (proven safe by the rules).
    * Orange outline: the last move was a GUESS. Before a guess the board
      shows each hidden cell's chance of being a mine, then clicks the lowest.
    * Flags: cells the solver has proven are mines (it never clicks them).

With --agent cnn, the trained network plays instead, on a plain board. It
clicks the cell it thinks is least likely to be a mine. An orange outline
means it wasn't confident (lowest predicted chance 3% or more). Press H to
show/hide the network's predicted mine chance on every cell.

With --agent rl, the reinforcement learning agent plays, using the network
trained for that level (models/rl_<level>.pt). It clicks the cell with the
highest Q-value: the reward it expects from clicking there. Orange means it
expects to lose reward on even its best click (Q of 0 or less).

All tiles are drawn with plain shapes in code; no image files are used.
"""

import argparse
import os
import tkinter as tk

from minesweeper import MinesweeperEnv
from minesweeper.solver import RuleBasedSolver, mine_probabilities

# Paths are relative to this file, so the scripts work from any folder.
HERE = os.path.dirname(os.path.abspath(__file__))

LEVELS = ["beginner", "intermediate", "expert"]
CELL = 32                      # pixels per cell

# Colours: a classic light-grey desktop look.
BG = "#c0c0c0"
LIGHT = "#ffffff"
SHADOW = "#7b7b7b"
OPEN = "#c6c6c6"
GRID = "#8e8e8e"
NUMBER_COLOURS = {1: "#0000ff", 2: "#007b00", 3: "#ff0000", 4: "#00007b",
                  5: "#7b0000", 6: "#007b7b", 7: "#000000", 8: "#7b7b7b"}
LOGIC_COLOUR = "#00b000"
GUESS_COLOUR = "#ff8c00"
UNSURE = 0.03   # CNN: a click with a predicted mine chance this high is a "guess"


class CNNPlayer:
    """Gives the CNN agent the same attributes the demo reads from the solver."""

    def __init__(self, model, total_mines):
        from minesweeper.cnn import CNNAgent
        self.agent = CNNAgent(model, total_mines)
        self.known_mines = set()   # the network keeps no list of proven mines

    def reset(self):
        self.agent.reset()
        self.guesses = 0
        self.last_move_was_guess = False

    def act(self, obs):
        action = self.agent.act(obs)
        r, c = divmod(action, obs.shape[1])
        self.probs = {(int(i), int(j)): float(self.agent.last_probs[i, j])
                      for i, j in zip(*(obs == -1).nonzero())}
        self.last_move_was_guess = self.probs[(r, c)] >= UNSURE
        self.guesses += self.last_move_was_guess
        return action


class RLPlayer:
    """The same wrapper for the RL agent, which scores cells by Q-value."""

    def __init__(self, model, total_mines):
        from minesweeper.dqn import DQNAgent
        self.agent = DQNAgent(model, total_mines)
        self.known_mines = set()

    def reset(self):
        self.agent.reset()
        self.guesses = 0
        self.last_move_was_guess = False

    def act(self, obs):
        action = self.agent.act(obs)
        self.q = float(self.agent.last_q.flat[action])
        self.last_move_was_guess = self.q <= 0
        self.guesses += self.last_move_was_guess
        return action


class MinesweeperDemo:
    UNSURE_PAUSE_MS = 1200   # shortest pause before a click the agent isn't sure of

    def __init__(self, root: tk.Tk, level: str, seed: int, delay: float,
                 model=None, rl_models=None):
        self.root = root
        # A trained MineNet, or None for the solver. The RL agent has one
        # network per level: {level: network} in `rl_models`.
        self.rl_models = rl_models
        self.model = rl_models[level] if rl_models else model
        self.show_heat = False      # H shows the network's mine chances
        self.delay_ms = int(delay * 1000)
        self.paused = False
        self.job = None

        root.title("ML Minesweeper: " + ("reinforcement learning agent" if rl_models
                                         else "neural network (CNN)" if model
                                         else "rule-based solver"))
        root.configure(bg=BG)
        root.resizable(False, False)

        # Top bar: mines left | status | move counter
        top = tk.Frame(root, bg=BG, bd=3, relief="sunken")
        top.pack(fill="x", padx=8, pady=(8, 4))
        self.mines_label = tk.Label(top, font=("Consolas", 22, "bold"), fg="#ff0000",
                                    bg="#000000", width=4)
        self.mines_label.pack(side="left", padx=6, pady=6)
        self.moves_label = tk.Label(top, font=("Consolas", 22, "bold"), fg="#ff0000",
                                    bg="#000000", width=4)
        self.moves_label.pack(side="right", padx=6, pady=6)
        self.title_label = tk.Label(top, font=("Segoe UI", 12, "bold"), bg=BG)
        self.title_label.pack(expand=True)

        # The board
        frame = tk.Frame(root, bg=BG, bd=4, relief="sunken")
        frame.pack(padx=8, pady=4)
        self.canvas = tk.Canvas(frame, bg=BG, highlightthickness=0)
        self.canvas.pack()

        # Status bar: what the solver just did
        self.status = tk.Label(root, font=("Segoe UI", 12), bg=BG, anchor="w",
                               justify="left")
        self.status.pack(fill="x", padx=10, pady=(4, 2))
        self.stats = tk.Label(root, font=("Segoe UI", 10), bg=BG, fg="#333333",
                              anchor="w")
        self.stats.pack(fill="x", padx=10, pady=(0, 8))

        root.bind("<space>", lambda e: self.toggle_pause())
        root.bind("n", lambda e: self.new_game(self.level, self.seed + 1))
        root.bind("r", lambda e: self.new_game(self.level, self.seed))
        for i, lvl in enumerate(LEVELS, start=1):
            root.bind(str(i), lambda e, lvl=lvl: self.new_game(lvl, self.seed))
        root.bind("<plus>", lambda e: self.change_speed(0.5))
        root.bind("<equal>", lambda e: self.change_speed(0.5))
        root.bind("<minus>", lambda e: self.change_speed(2.0))
        root.bind("h", lambda e: self.toggle_heat())
        root.bind("<Escape>", lambda e: root.destroy())

        self.new_game(level, seed)

    # ---------- game control ----------

    def new_game(self, level: str, seed: int):
        if self.job:
            self.root.after_cancel(self.job)
        self.level, self.seed = level, seed
        self.env = MinesweeperEnv(level)
        mines = self.env.difficulty.mines
        if self.rl_models:
            self.model = self.rl_models[level]
        self.solver = (RLPlayer(self.model, mines) if self.rl_models
                       else CNNPlayer(self.model, mines) if self.model
                       else RuleBasedSolver(total_mines=mines, seed=12345))
        self.obs, _ = self.env.reset(seed=seed)
        self.solver.reset()
        self.moves = 0
        self.last = None            # (row, col, was_guess)
        self.done = False
        self.won = False
        self.canvas.config(width=self.env.cols * CELL, height=self.env.rows * CELL)
        self.title_label.config(text=f"{level.capitalize()}  |  board #{seed}")
        self.set_status("Ready. The first click is always safe." if self.model else
                        "Ready. The first click is always safe, so it starts in the centre.")
        self.draw()
        self.schedule(self.think, 800)

    def schedule(self, fn, ms):
        self.job = self.root.after(max(1, ms), fn)

    def toggle_pause(self):
        self.paused = not self.paused
        if not self.paused and not self.done:
            self.schedule(self.think, 50)
        self.stats.config(text="PAUSED (Space to resume)" if self.paused else "")

    def toggle_heat(self):
        self.show_heat = not self.show_heat
        self.draw()

    def change_speed(self, factor: float):
        self.delay_ms = int(min(3000, max(10, self.delay_ms * factor)))

    # ---------- the solver loop ----------

    def think(self):
        """Ask the solver for a move. Guesses get a probability overlay first."""
        if self.paused or self.done:
            return
        # Snapshot before act(): act() may add newly proven mines.
        known_before = set(self.solver.known_mines)
        action = self.solver.act(self.obs)
        r, c = divmod(action, self.env.cols)

        if self.rl_models:
            return self.think_rl(action, r, c)
        if self.model:
            return self.think_cnn(action, r, c)
        if self.solver.last_move_was_guess:
            probs, _ = mine_probabilities(self.obs, known_before,
                                          self.env.difficulty.mines)
            self.draw(probs=probs, target=(r, c))
            self.set_status(f"Stuck: no cell is provably safe. Computing every cell's "
                            f"mine chance...\nClicking the lowest: row {r}, col {c} "
                            f"({probs.get((r, c), 0):.0%} chance of a mine).",
                            GUESS_COLOUR)
            self.schedule(lambda: self.click(action), max(1200, self.delay_ms * 5))
        else:
            self.click(action)

    def think_cnn(self, action, r, c):
        """CNN mode: show the network's mine chances, then click the lowest."""
        probs, p = self.solver.probs, self.solver.probs[(r, c)]
        self.draw(probs=probs if self.show_heat else None, target=(r, c),
                  colour=GUESS_COLOUR if p >= UNSURE else LOGIC_COLOUR)
        if p >= UNSURE:
            self.set_status(f"Not sure: the network's lowest mine chance is {p:.0%}.\n"
                            f"Clicking it anyway: row {r}, col {c}.", GUESS_COLOUR)
            self.schedule(lambda: self.click(action), max(1200, self.delay_ms * 5))
        else:
            self.set_status(f"Network: row {r}, col {c} has a {p:.1%} chance of a mine. "
                            f"Clicking it.", LOGIC_COLOUR)
            self.schedule(lambda: self.click(action), self.delay_ms)

    def think_rl(self, action, r, c):
        """RL mode: show the Q-value of the chosen click, then click it."""
        sure = not self.solver.last_move_was_guess
        colour = LOGIC_COLOUR if sure else GUESS_COLOUR
        self.draw(target=(r, c), colour=colour)
        self.set_status(f"RL agent: clicking row {r}, col {c}.  Q = {self.solver.q:+.2f}  "
                        f"({'expects it to pay off' if sure else 'not confident'})", colour)
        self.schedule(lambda: self.click(action),
                      self.delay_ms if sure else max(self.UNSURE_PAUSE_MS, self.delay_ms * 5))

    def click(self, action: int):
        r, c = divmod(action, self.env.cols)
        was_guess = self.solver.last_move_was_guess
        self.obs, _, terminated, truncated, info = self.env.step(action)
        self.moves += 1
        self.last = (r, c, was_guess)
        self.done = terminated or truncated
        self.won = bool(info["won"])

        if self.done:
            if self.won:
                g = self.solver.guesses
                self.set_status(f"SOLVED in {self.moves} moves with "
                                f"{g} {'guess' if g == 1 else 'guesses'}!   "
                                f"N = next board, R = replay", LOGIC_COLOUR)
            elif self.model:
                self.set_status(f"Boom. The network clicked a mine at row {r}, col {c}."
                                f"   N = next board, R = replay", "#d00000")
            else:
                self.set_status(f"Boom. Hit a mine on a forced guess at row {r}, col {c}."
                                f"   N = next board, R = replay", "#d00000")
        elif self.model:
            pass  # think_cnn writes the status for the next move
        elif self.moves == 1:
            self.set_status(f"Move 1: opened the centre (row {r}, col {c}).")
        elif was_guess:
            self.set_status(f"Move {self.moves}: GUESS at row {r}, col {c}, "
                            f"and it was safe.", GUESS_COLOUR)
        else:
            self.set_status(f"Move {self.moves}: LOGIC. Row {r}, col {c} is proven safe "
                            f"by the numbers around it.", LOGIC_COLOUR)
        self.draw()
        if not self.done:
            self.schedule(self.think, 1 if self.model else self.delay_ms)

    def set_status(self, text: str, colour: str = "#000000"):
        self.status.config(text=text, fg=colour)

    # ---------- drawing ----------

    def draw(self, probs=None, target=None, colour=GUESS_COLOUR):
        cv = self.canvas
        cv.delete("all")
        game = self.env.game
        flags = self.solver.known_mines
        hit = (self.last[0], self.last[1]) if (self.done and not self.won) else None

        for r in range(self.env.rows):
            for c in range(self.env.cols):
                x, y = c * CELL, r * CELL
                v = int(self.obs[r, c])
                is_mine = bool(game.mines[r, c]) if game.mines is not None else False
                if (r, c) == hit:          # the mine that ended the game
                    self.draw_open(x, y, 0, fill="#ff0000")
                    self.draw_mine(x, y)
                elif v >= 0:
                    self.draw_open(x, y, v)
                elif self.done and is_mine and not self.won and (r, c) not in flags:
                    self.draw_open(x, y, 0)
                    self.draw_mine(x, y)
                else:
                    self.draw_hidden(x, y)
                    if (r, c) in flags or (self.done and self.won and is_mine):
                        self.draw_flag(x, y)
                    elif probs is not None and (r, c) in probs:
                        self.draw_probability(x, y, probs[(r, c)])

        if target is not None:
            self.outline(*target, colour)
        elif self.last is not None and not self.done:
            r, c, was_guess = self.last
            self.outline(r, c, GUESS_COLOUR if was_guess else LOGIC_COLOUR)

        self.mines_label.config(text=f"{self.env.difficulty.mines - len(flags):03d}")
        self.moves_label.config(text=f"{self.moves:03d}")

    def draw_hidden(self, x, y):
        cv, s, b = self.canvas, CELL, 3   # b = bevel width
        cv.create_rectangle(x, y, x + s, y + s, fill=BG, outline="")
        cv.create_polygon(x, y, x + s, y, x + s - b, y + b, x + b, y + b,
                          x + b, y + s - b, x, y + s, fill=LIGHT, outline="")
        cv.create_polygon(x + s, y + s, x, y + s, x + b, y + s - b, x + s - b,
                          y + s - b, x + s - b, y + b, x + s, y, fill=SHADOW, outline="")

    def draw_open(self, x, y, n, fill=OPEN):
        cv, s = self.canvas, CELL
        cv.create_rectangle(x, y, x + s, y + s, fill=fill, outline=GRID)
        if n > 0:
            cv.create_text(x + s / 2, y + s / 2, text=str(n),
                           font=("Arial", int(s * 0.55), "bold"),
                           fill=NUMBER_COLOURS[n])

    def draw_mine(self, x, y):
        cv, s = self.canvas, CELL
        cx, cy, rad = x + s / 2, y + s / 2, s * 0.26
        for dx, dy in ((1, 0), (0, 1), (0.7, 0.7), (0.7, -0.7)):
            cv.create_line(cx - dx * rad * 1.45, cy - dy * rad * 1.45,
                           cx + dx * rad * 1.45, cy + dy * rad * 1.45,
                           fill="#000000", width=2)
        cv.create_oval(cx - rad, cy - rad, cx + rad, cy + rad, fill="#000000", outline="")
        cv.create_oval(cx - rad * 0.55, cy - rad * 0.55, cx - rad * 0.1, cy - rad * 0.1,
                       fill="#ffffff", outline="")

    def draw_flag(self, x, y):
        cv, s = self.canvas, CELL
        px = x + s * 0.55                                    # pole
        cv.create_line(px, y + s * 0.22, px, y + s * 0.72, fill="#000000", width=2)
        cv.create_polygon(px, y + s * 0.22, px, y + s * 0.5, x + s * 0.25,
                          y + s * 0.36, fill="#e00000", outline="")
        cv.create_rectangle(x + s * 0.3, y + s * 0.72, x + s * 0.78, y + s * 0.8,
                            fill="#000000", outline="")

    def draw_probability(self, x, y, p):
        """Tint a hidden cell green (safe) to red (likely mine) and print the %."""
        cv, s = self.canvas, CELL
        red, green = int(255 * min(1, 2 * p)), int(255 * min(1, 2 * (1 - p)))
        cv.create_rectangle(x + 4, y + 4, x + s - 4, y + s - 4,
                            fill=f"#{red:02x}{green:02x}40", outline="")
        cv.create_text(x + s / 2, y + s / 2, text=f"{round(p * 100)}",
                       font=("Arial", int(s * 0.3), "bold"), fill="#000000")

    def outline(self, r, c, colour):
        x, y = c * CELL, r * CELL
        self.canvas.create_rectangle(x + 1, y + 1, x + CELL - 1, y + CELL - 1,
                                     outline=colour, width=3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("level", nargs="?", default="beginner", choices=LEVELS)
    parser.add_argument("--seed", type=int, default=0, help="which board to play")
    parser.add_argument("--delay", type=float, default=0.25,
                        help="seconds between moves")
    parser.add_argument("--agent", choices=["solver", "cnn", "rl"], default="solver")
    parser.add_argument("--model", default=os.path.join(HERE, "models", "cnn.pt"),
                        help="trained network for --agent cnn")

    args = parser.parse_args()
    model = None
    if args.agent == "cnn":
        from minesweeper.cnn import load_model
        model = load_model(args.model)
    rl_models = None
    if args.agent == "rl":
        from minesweeper.dqn import load_model
        rl_models = {lvl: load_model(os.path.join(HERE, "models", f"rl_{lvl}.pt"))
                     for lvl in LEVELS}

    try:  # sharp text on high-DPI Windows screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    root = tk.Tk()
    MinesweeperDemo(root, args.level, args.seed, args.delay, model, rl_models)
    root.mainloop()


if __name__ == "__main__":
    main()
