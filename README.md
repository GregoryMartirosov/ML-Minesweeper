# ML Minesweeper

A neural network that learns to play Minesweeper from scratch, with no game
rules coded into it, and goes on to win expert boards.

![The network learning: each attempt is a more-trained snapshot playing the same board, until one solves it](docs/images/training_replay.gif)

*Snapshots saved during training take turns on one beginner board. The
untrained network clicks at random; each new attempt is a more-trained
version. The chart shows the win rate on 200 test boards climbing toward the
hand-written solver (dashed line).*

## Results

Every agent is scored on the same 1,000 seeded boards per level (seeds 0-999),
which are never used for training.

| Level | Random clicks | Rule-based solver, random guesses | **Neural network (CNN)** | **RL agent (DQN)** | Rule-based solver, probability guesses |
|---|---|---|---|---|---|
| Beginner (9x9, 10 mines) | 0% | 92.3% | **96.9%** | **94.9%** | 96.5% |
| Intermediate (16x16, 40 mines) | 0% | 74.1% | **83.7%** | **75.0%** | 86.5% |
| Expert (30x16, 99 mines) | 0% | 17.8% | **44.6%** | **29.5%** | 49.0% |

The network learned only from example boards labelled with where the mines
were. It beats a hand-written logic solver that guesses at random on every
level, and matches the full solver on beginner. The RL agent
had no labels at all, only a reward after each click. It learned beginner
first, then intermediate, then expert, each level starting from the network
that finished the one before.

![The trained network solving an expert board](docs/images/cnn_expert.gif)

*The finished network solving expert board #4. Green outline: it was confident
the cell was safe. Orange: it wasn't, and clicked its best guess.*

## How it works

The project is built in stages. Each stage has a write-up in `docs/`.

1. **[A game environment](docs/1-environment.md).** The Minesweeper rules
   (`engine.py`), wrapped in the standard Gymnasium reinforcement-learning
   interface (`env.py`). The agent sees exactly what a human sees: hidden
   cells and revealed numbers, never the mines. The first click is always
   safe, so no game is lost to pure luck on move one.
2. **[A rule-based baseline](docs/2-baseline-solver.md).** A hand-written
   solver with no learning, so there is a clear bar for the ML model to beat.
   It treats each number as a constraint ("2 mines among these 3 cells"),
   deduces safe cells, and when logic runs out it computes the exact mine
   probability of every cell by enumerating all consistent mine layouts.
3. **[A neural network](docs/3-neural-network.md).** A fully convolutional
   network (8 layers, about 265,000 weights) reads the board as a 12-channel
   image and predicts a mine probability for every cell. The agent clicks the
   cell it thinks is safest. Key ideas:
   * **Self-generated, labelled data.** Simulated games give unlimited board
     positions labelled with the true mine layout.
   * **Masked binary cross-entropy** on hidden cells, so the output is a
     calibrated mine probability.
   * **One model for all three board sizes**, since convolutions don't depend
     on the board's dimensions.
   * **Flip augmentation and DAgger** (letting the model play, then training
     on the boards it actually reaches) fixed early overfitting and doubled
     the expert win rate, from 17% to 34%.
   * **More expert practice.** Loss analysis showed the network was missing
     provably safe cells on expert. Retraining with 12x more expert games took
     the win rate from 34% to 45%, and those misses from 19.4% to 1.3% of games.
   * **Loss analysis.** Every lost game is checked against the rule-based
     logic: on expert, only 1.3% of games are now lost while the
     solver's two rules could prove a cell safe. Most of the other losses are guesses
     where no safer cell existed.

4. **[Reinforcement learning](docs/4-reinforcement-learning.md).** The same
   network, but no teacher: a Deep Q-Network (DQN) learns the expected
   reward of clicking each cell, purely from +1 win / -1 mine / +0.3 safe
   click, starting with 80,000 beginner games. Key ideas:
   * **Epsilon-greedy exploration, a replay buffer and a target network**,
     the standard DQN recipe, with action masking so it only picks hidden
     cells.
   * **Reward design.** I found that the env's original "blind guess"
     penalty taught the agent to prefer a risky cell next to the open area
     over a much safer one elsewhere, worked out why from the Q-values, and
     removed it.
   * **Curriculum.** The beginner network already won 55.1% of intermediate
     boards without training on them. Training on intermediate took that to
     75.0%, and the result became the starting point for expert.
   * **Watch it learn live** (`watch_rl.py`): training runs in the
     background while the window plays games with the newest network and
     charts the win rate climbing from 0% towards the solver.

   ![The RL agent learning live](docs/images/rl_live.gif)

   * **Or replay it in a minute.** Copies of the network saved during training
     take turns on one board, until one that has practised for 28,000 games
     solves it.

   ![Copies of the RL agent from different points in training, trying the same board](docs/images/rl_replay.gif)

## Try it

Requires Python 3.10+. Full setup instructions for VS Code on Windows, Mac and
Linux are in [docs/setup.md](docs/setup.md).

```
pip install -r requirements.txt
python -m pytest                                   # 37 tests

python watch_rl.py                                 # watch RL learn live (~20-30 min)
python training_replay.py beginner --seed 10       # watch the network learn
python training_replay.py --agent rl --seed 55     # watch the RL agent learn (~1 min)
python gui_demo.py expert --seed 4 --agent cnn     # the trained network plays expert
python gui_demo.py expert --seed 4 --agent rl      # the trained RL agent plays expert
python gui_demo.py expert --seed 1                 # the rule-based solver plays
python play.py beginner                            # play it yourself in the terminal

python evaluate.py                                 # solver win rates, 1,000 boards per level
python evaluate.py --agent cnn                     # network win rates
python evaluate.py --agent rl                      # RL agent win rates
python train_cnn.py                                # retrain the network (several hours on a CPU, see docs)
python train_rl.py                                 # retrain the RL agent on beginner (~50 min on a 4-core CPU)
```

The trained networks (`models/cnn.pt`, `models/rl_*.pt`) and the training snapshots used by the
replay (`models/snapshots/`, `models/rl_snapshots/`) are included, so no training is needed to run
the demos. The graphical demos use tkinter, which comes with Python.

## Project layout

| Path | What it is |
|---|---|
| `minesweeper/engine.py` | Game rules: mine placement, numbers, flood reveal, win/loss |
| `minesweeper/env.py` | Gymnasium environment: observations, actions, rewards |
| `minesweeper/solver.py` | Rule-based solver with exact probability guessing |
| `minesweeper/cnn.py` | The network, board encoding, and training-data generation |
| `minesweeper/dqn.py` | RL: Q-network, exploration, replay buffer, DQN update |
| `train_cnn.py` | Trains the network and saves snapshots |
| `train_rl.py` | Trains the RL agent |
| `watch_rl.py` | Live view of RL training: showcase games and win-rate chart |
| `evaluate.py` | Win rates for the solver, the CNN or the RL agent on fixed boards |
| `gui_demo.py` | Graphical demo of either agent playing |
| `training_replay.py` | Replays training snapshots on one board |
| `score_snapshots.py` | Scores each snapshot for the replay's chart |
| `play.py`, `demo.py` | Play in the terminal, or watch the solver there |
| `models/` | Trained network and training snapshots |
| `tests/` | Unit tests for the engine, environment, solver, network and RL agent |
| `docs/` | Write-ups for each stage and the setup guide |

## License

MIT. See [LICENSE](LICENSE).

## Tech

Python, PyTorch, NumPy, Gymnasium, pytest, tkinter.
