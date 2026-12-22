# Step 3: a neural network that learns where the mines are

Steps 1 and 2 had no learning. Here a convolutional neural network (CNN)
looks at a board and predicts, for every hidden cell, the chance that it's a
mine. **No Minesweeper rules are written into it.** It has never been told
what a number means; it works that out from examples.

The agent's whole strategy is one line: click the hidden cell the network
thinks is least likely to be a mine.

## The idea: supervised learning

Supervised learning means learning from examples that come with the right
answer. Here an example is a board in the middle of a game, and the answer
is where the mines really are. Show the network enough of these and it
learns which patterns of numbers mean "mine" and which mean "safe".

Where do the examples come from? We can make unlimited ones for free, since
we control the game and can peek at the mine layout while generating data.

## The pieces, in order

**1. Making training data** (`play_teacher_game` in `minesweeper/cnn.py`).
A "teacher" who can see the mines plays practice games. It only ever clicks
safe cells, so every game runs to the end and we get boards from every
stage: early, middle and nearly solved. It mostly clicks next to the open
area, like a real player. We save a snapshot of the board along the way,
together with the true mine map as the label.

The teacher is only used to *produce boards*. The labels are the real mine
positions, not the teacher's choices, so the network learns "where are the
mines", not "copy this player".

The training boards use seeds from 1,000,000 up, so the network never
trains on any of the evaluation boards (seeds 0-999). That would be like
seeing the exam questions in advance.

**2. Turning a board into numbers the network can read** (`encode`).
Each cell becomes 12 values of 0 or 1, stacked like the colour channels
of an image:

| Channel | Meaning |
|---|---|
| 0 | this cell is on the board (lets the network see the edges) |
| 1 | hidden |
| 2-10 | open and showing 0, 1, ... 8 (one channel per number) |
| 11 | mine density: total mines / hidden cells (the mine counter a human sees) |

Why one channel per number instead of just the number itself? "8" isn't
"twice as much" as "4" in the way the network would read raw numbers;
they're separate situations. Giving each its own on/off channel
("one-hot encoding") lets the network treat them separately.

**3. The network** (`MineNet`). Eight layers of 3x3 convolutions, 64
filters each, with ReLU in between, then a final layer that outputs one
number per cell. About 265,000 weights in total.

* A **3x3 convolution** slides a small 3x3 window over the board and
  computes the same weighted sum at every position. So a pattern learned in
  one corner works everywhere on the board. That suits Minesweeper, because
  the rules are the same in every spot.
* Each layer lets a cell "see" one step further. After 8 layers, the
  prediction for a cell can use everything in a 17x17 window around it,
  which covers nearly all real Minesweeper reasoning.
* There are no layers tied to the board size ("fully convolutional"), so
  **the same network plays 9x9, 16x16 and 16x30 boards**. One model for all
  three levels.
* The output goes through a **sigmoid**, which squashes any number into a
  probability between 0 and 1.

**4. Training** (`train_cnn.py`).

* **Loss function: binary cross-entropy.** For each hidden cell, it
  measures how wrong the predicted probability was: predicting 0.01 for a
  cell that turns out to be a mine costs a lot, 0.9 costs a little. Only
  hidden cells are scored, because open cells are obviously not mines and
  grading them would teach nothing.
* A neat property: the prediction that minimises this loss is the *true
  probability*. If 30% of boards that look like this one have a mine in that
  spot, the best answer is 0.3. So the network learns real mine
  probabilities, the same thing the step 2 solver calculates by hand.
* **Optimizer: Adam.** After each batch of 64 boards, backpropagation works
  out how each weight affected the error, and Adam nudges every weight a
  little in the direction that reduces it. The learning rate (step size)
  starts at 0.001 and shrinks smoothly toward zero (a "cosine schedule"):
  big steps early to learn fast, small steps at the end to settle.
* **Validation.** After each pass over the data (an "epoch") we measure the
  loss on boards the network never trains on, and keep the version that
  does best there. If training loss keeps falling while validation loss
  rises, the network is memorising rather than learning ("overfitting").
  My first version did exactly that after 4 epochs, which led to the next
  two fixes.
* **Data augmentation.** A board flipped left-right or upside-down is still
  a valid board, with its mines flipped the same way. Random flips give
  4x as many different-looking examples for free.
* **Round 2: learning from its own games.** The teacher's games don't look
  exactly like the network's own games. The network makes its own choices,
  reaches its own kinds of boards, and that's where its mistakes happen. So
  after round 1, the network plays a few thousand games itself, those
  boards are labelled with the true mines and added to the data, and
  training continues. This idea is called **DAgger** (dataset aggregation).
* **Round 3: far more expert practice.** Checking the losses after round 2
  showed that on expert the network lost 19.4% of games while the solver's
  simple rules could prove a cell safe. It wasn't bad luck, it was missing
  patterns. The cause: only 500 of the teacher's 8,100 games were expert.
  Round 3 makes a new set of about 626,000 boards, 78% of them expert (6,000
  teacher games plus 6,000 of the network's own), and trains on it for 4
  epochs. The network itself is unchanged, so the gain comes from the data
  and the extra training.

Rounds 1 and 2 take about 17 minutes on a 4-core CPU. Round 3 took about 50
minutes with `--bf16` (16-bit maths, on a CPU that supports it) and would take
roughly three times longer without. No GPU needed.

## Results (same 1,000 boards per level as the solver, seeds 0-999)

| Level | Random clicks | Solver, random guessing | **CNN** | Solver, probability guessing |
|---|---|---|---|---|
| Beginner | 0% | 92.3% | **96.9%** | 96.5% |
| Intermediate | 0% | 74.1% | **83.7%** | 86.5% |
| Expert | 0% | 17.8% | **44.6%** | 49.0% |

With no rules coded in, the network beats the hand-written solver that uses
random guessing on every level, and matches the full solver on beginner
(96.9% and 96.5% are too close to call on 1,000 games). On expert it is now
within five points of it.

How we know what's left to fix: whenever the network hits a mine,
`evaluate.py` asks the rule-based logic whether a provably safe cell
existed on that board. If so, the loss was the network's mistake, not bad
luck.

| Level | Lost although the two rules proved a cell safe: after round 2 | After round 3 |
|---|---|---|
| Beginner | 0.1% | 0.0% |
| Intermediate | 1.4% | 0.0% |
| Expert | 19.4% | 1.3% |

So the network now almost never misses a move the two rules can prove. Listing
every possible mine layout, as the solver does when stuck, finds a little more:
on expert another 3.7% of games were lost while that proved a cell safe, and
13.2% on a guess clearly riskier than the best one (over 2 percentage points).
The other 37.2% were the best guess available, and unlucky.

Version history, to show how each change helped (expert win rate):
first version (overfit, no flips, teacher boards only) 17%; then more varied
data + flips + learning from its own games 33.8%; then
12x more expert games 44.6%.

## Run it

```
python train_cnn.py --quick          # 1-minute run to check everything works
python train_cnn.py                  # all three rounds, saves models/cnn.pt (add --bf16 if your CPU supports it)
python evaluate.py --agent cnn       # win rates on the 1,000 boards (~4 min)
python gui_demo.py expert --seed 4 --agent cnn    # watch it win an expert board
```

A trained `models/cnn.pt` is included, so you can skip training. Running
`train_cnn.py` again overwrites it.

In the graphical demo with `--agent cnn`, the board looks like a normal game.
A green outline means the network was confident about its click (under 3%
predicted mine chance), orange means it wasn't. Press `H` to show the
network's predicted mine chance on every cell (green = safe, red = mine).

## Watch it learn: the training replay

```
python training_replay.py beginner --seed 10              # solved on attempt 12 (~30 s)
python training_replay.py expert --seed 0 --delay 0.03    # solved on attempt 22 (~90 s)
```

Expert board #0 makes the best finale: around attempts 16 to 21 the network
gets 200+ moves deep and hits a mine near the end several times, before
attempt 22 clears it.

While `train_cnn.py` trains, it saves a snapshot of the network every so
often: the untrained network, then after 10 batches of practice boards, 20,
35, and so on (close together early, when it changes fastest), up to the
finished model. `training_replay.py` plays them back on **one board**.
Attempt 1 is the untrained network, which clicks almost at random and hits
a mine. The board resets, the next, slightly more trained snapshot tries the
same board, and so on until one solves it.

The chart under the board shows each snapshot's win rate on 200 test boards,
so you can see the overall skill climbing, not just luck on this one board.
The dashed line is the rule-based solver from step 2.

A note on what this shows: the
network does **not** learn *from* these failed attempts. In supervised
learning it learns from the labelled practice boards; the attempts are just
check-ins on its progress. Learning from its own failures is what the next
step, reinforcement learning, will do, and that step will show learning
happening live.

`train_cnn.py` makes new snapshots each time it runs. If you retrain, run
`python score_snapshots.py` afterwards (about 20-40 min) to refresh the chart.
The boards that make a good story may change after retraining, so try a few
seeds.

## Key design decisions

* I framed Minesweeper as image segmentation: input a board, output a mine
  probability for every cell. A fully convolutional network fits because the
  rules are local and identical everywhere, and it lets one model play all
  three board sizes.
* I generated labelled data myself by simulating games, and kept the
  training seeds separate from the evaluation seeds to avoid leakage.
* Binary cross-entropy, masked to hidden cells, makes the network's output
  a calibrated mine probability, the same quantity my rule-based solver
  computes exactly.
* My first model overfit after a few epochs. I fixed it with more varied
  data and flip augmentation, and then used DAgger: let the model play, add
  the boards it actually reaches, retrain. Expert went from 17% to 34%.
* Loss analysis showed the network still missed provable moves on expert, so I
  retrained it with 12x more expert games: 34% to 45%, with the same network.
* To separate skill from luck, I check every loss against the rule-based
  logic: those missed moves fell from 19.4% to 1.3% of expert games.
* It's the right stepping stone to RL: the same network can become the
  policy, and reinforcement learning can then optimise for winning games
  directly, instead of for predicting mines.
