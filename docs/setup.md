# Setup guide: running ML Minesweeper in VS Code

A step-by-step setup for Windows, Mac and Linux, starting from a fresh machine.

## 1. Install the tools (one time)

1. **Python 3.10 or newer** from https://www.python.org/downloads/
   * Windows: on the first installer screen, tick **"Add python.exe to PATH"**.
2. **VS Code** from https://code.visualstudio.com/
3. In VS Code, open the Extensions panel (`Ctrl+Shift+X`, or `Cmd+Shift+X` on Mac)
   and install **Python** (by Microsoft).

## 2. Get the code onto your computer

1. Clone the repository (or use **Code > Download ZIP** on GitHub and unzip it):
   ```
   git clone https://github.com/GregoryMartirosov/ml-minesweeper.git
   ```
2. In VS Code: **File > Open Folder...** and pick the `ml-minesweeper` folder
   (the one that contains `play.py` and `README.md`).
3. Open a terminal inside VS Code: **Terminal > New Terminal**. It starts in the
   project folder.

## 3. Create a virtual environment and install packages

A virtual environment is a private copy of Python for this project, so its
packages don't clash with anything else on your machine.

**Windows (PowerShell):**
```
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
If PowerShell says scripts are disabled, run this once, then activate again:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

**Mac / Linux:**
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` includes **PyTorch** (the neural-network library). It's a
big download (about 200 MB on Windows), so the install takes a few minutes.
Plain `pip install torch` gets a version that runs on the CPU, which is all
this project needs; no GPU required.

You'll see `(.venv)` at the start of the terminal prompt when it's active.
If VS Code pops up "We noticed a new environment, select it?", click **Yes**.
(Or: `Ctrl+Shift+P` > **Python: Select Interpreter** > pick the one in `.venv`.)

Next time you open the project, just run the activate line again.

## 4. Check it works

```
python -m pytest
```
Expected: every test passes (`37 passed`).

## 5. The commands

| Command | What it shows |
|---|---|
| `python gui_demo.py expert --seed 1` | A graphical board in its own window; the solver wins this one |
| `python gui_demo.py intermediate --seed 1` | Graphical, intermediate (also a win) |
| `python demo.py` | The solver playing a beginner board in the terminal, move by move |
| `python demo.py expert --seed 1` | The solver solving an expert board (this seed is a win) |
| `python demo.py intermediate --seed 1 --delay 0.1` | Intermediate win, faster |
| `python play.py beginner` | You play: type `row col`, e.g. `4 4` |
| `python evaluate.py --games 200` | Win-rate table for all three levels (~30 s) |
| `python evaluate.py` | Full 1,000-game benchmark (~2 min) |
| `python -m pytest -v` | All 37 tests, listed by name |
| `python gui_demo.py expert --seed 4 --agent cnn` | The neural network plays on a normal-looking board (it wins this one). Press `H` to show its predicted mine chances |
| `python gui_demo.py intermediate --seed 0 --agent cnn` | The network on intermediate (a win) |
| `python gui_demo.py expert --seed 4 --agent rl` | The trained RL agent solves the same expert board. Beginner seed 0 and intermediate seed 4 are wins too |
| `python training_replay.py beginner --seed 10` | **Watch it learn.** Snapshots from training take turns on one board; it resets after each loss until a snapshot solves it (attempt 12) |
| `python training_replay.py expert --seed 0 --delay 0.03` | The expert version: several near misses, solved on attempt 22 (~90 s) |
| `python training_replay.py --agent rl --seed 55` | The RL agent's version: 16 attempts on one board, solved after 28,000 practice games (~1 min) |
| `python evaluate.py --agent cnn` | The network's win rates on the same 1,000 boards (~4 min) |
| `python watch_rl.py` | **Watch reinforcement learning live** on beginner, from scratch (~20-30 min) |
| `python evaluate.py --agent rl` | The RL agent's win rates |
| `python train_rl.py --quick` | 1-minute RL training run, to check it works |
| `python train_rl.py` | Full RL training on beginner (~50 min on a 4-core CPU). Overwrites `models/rl_beginner.pt` |
| `python train_cnn.py --quick` | 1-minute training run, to check PyTorch works |
| `python train_cnn.py` | Full training, all three rounds (several hours on a laptop). Overwrites `models/cnn.pt` |

**Graphical demo keys:** `Space` pause/resume, `N` next board, `R` replay,
`1` `2` `3` switch level, `+` / `-` faster/slower, `H` show/hide the network's
mine chances (with `--agent cnn`), `Esc` quit. It uses tkinter,
which comes with the python.org installer, so there's nothing extra to install.
If you get "No module named tkinter", re-run the Python installer, choose
**Modify**, and tick **tcl/tk and IDLE**.

**Training replay keys:** `Space` pause/resume, `+` / `-` faster/slower, `H` show/hide
the network's mine chances, `Esc` quit. `--start 10` skips straight to attempt 10.

In the graphical demo, a green outline means the last move was proven safe and an
orange outline means a guess. Before a guess, every hidden cell is tinted green to
red and labelled with its % chance of being a mine, so viewers can see why it picks
the cell it does. Flags are mines the solver has proven, not guesses.

In the demo, each move is labelled **LOGIC** (proven safe by the rules) or
**GUESS** (no safe move exists, so it clicks the cell with the lowest mine
probability). Mines show as `*` when the game ends.

Tip: for the terminal demos, maximise the terminal panel (the `^` icon on its
top bar) and zoom in with `Ctrl+=` so the board is easy to read.
