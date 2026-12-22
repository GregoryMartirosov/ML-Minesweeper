# Step 4: reinforcement learning, no teacher

The CNN in step 3 learned from a teacher who could see the mines: every
practice board came with the answer key. Here the agent gets **no teacher
and no answer key**. It sees the board, clicks, and gets a reward. That's
all. Everything it knows, it works out from those rewards by trial and
error, over tens of thousands of games.

This is reinforcement learning (RL), and the algorithm is **DQN** (Deep
Q-Network), the method DeepMind used to learn Atari games from the screen.

## The idea: learn what each click is worth

For every hidden cell, the network outputs a **Q-value**: "how much reward
do I expect if I click here now?" The agent clicks the cell with the highest
Q-value. At first those numbers are random, so it clicks at random and hits
mines. Each game teaches it a little about which clicks paid off.

Rewards (from the env in step 1, with one change explained below):

| Outcome | Reward |
|---|---|
| Win (every safe cell open) | +1 |
| Hit a mine | -1 |
| Safe click | +0.3 |

## The pieces, in order (`minesweeper/dqn.py`, `train_rl.py`)

**1. The network** (`QNet`). Exactly the same shape as the step 3 CNN:
8 layers of 3x3 convolutions, one output per cell, works on any board size.
Only the meaning of the output changes, from "chance of a mine" to
"expected reward". That makes the comparison with step 3 fair: same
network, different way of learning.

**2. Exploring** (`choose_actions`). If the agent always clicked its current
favourite, it would keep repeating its early, random habits. So with
probability epsilon it clicks a random hidden cell instead. Epsilon starts at
1 (all random) and shrinks to 0.01 over the first 30% of training. This is
the **exploration vs exploitation** trade-off.

**3. The replay buffer** (`ReplayBuffer`). Every click is stored as
(board, click, reward, next board, game over?). The last 100,000 are kept.
Training samples random batches from it instead of learning from the last
few clicks in order. Consecutive clicks in one game are very similar, and
learning from them in a row makes training unstable. Random sampling also
lets each click be reused many times.

**4. The update** (`DQNLearner`). For a sampled click, the **target** is

    reward + gamma * (best Q-value on the next board)

or just `reward` if the game ended. The network's Q-value for that click is
nudged towards the target (Huber loss, Adam optimizer). This is the
**Bellman equation**: a click is worth its immediate reward plus the
(discounted) value of where it leaves you.

* **gamma = 0.1.** gamma is how much the future counts. In Minesweeper each
  click is close to its own decision: a safe click is good, a mine is game
  over. A small gamma makes the agent mostly ask "will *this* click be
  safe?", which learns much faster. (gamma = 0 did about the same in tests.)
* **Target network.** The "best Q-value on the next board" comes from a
  frozen copy of the network, refreshed every 500 steps. Otherwise the
  network chases its own moving predictions and training can blow up.
* **Flips.** Same trick as step 3: a mirrored board is just as valid, as
  long as the clicked cell is mirrored too.
* **Learning-rate schedule.** Full speed while exploring, then a smooth
  slowdown to 1/10, so late updates fine-tune instead of jumping around.

**5. The training loop** (`Trainer` in `train_rl.py`). 32 games run side by
side. Each round: one click in every game, store the 32 clicks, one training
step on a batch of 128. Every 2,000 games, the agent plays 300 held-out
boards with no exploring, and the best version is saved.

Seeds: training boards from 1,000,000 up, held-out check boards from
2,000,000 up, evaluation boards 0-999 (never seen in training or tuning).

## Reward design: a bug I found

The env's original rewards gave -0.3 for a safe click with no open
neighbour (a "blind guess"). It seemed reasonable: discourage guessing.
But work out what the agent learns. With gamma near 0, a click's Q-value is
roughly its expected reward. For a cell with mine chance p:

* next to the open area: 0.3 x (1 - p) - 1 x p = 0.3 - 1.3p
* away from it (a blind guess): -0.3 x (1 - p) - 1 x p = -0.3 - 0.7p

So a frontier cell with a 40% mine chance (Q = -0.22) beats a blind cell
with a 12% chance (Q = -0.38). The reward taught the agent to take a worse
risk. Rewarding every safe click equally makes Q fall steadily as p rises,
so "highest Q" means "safest", which is what we want.

In tests on 1,000 held-out boards, the run with the penalty reached 84%
(after 20,000 games) and the run without it reached 87% (after 30,000). The
runs weren't the same length, so that experiment alone doesn't prove it; the
calculation above is the main argument. The lesson: in RL the agent
optimises exactly what you reward, not what you meant.

## Results (same 1,000 boards as every other agent, seeds 0-999)

| Level | Random clicks | Solver, random guessing | CNN (step 3) | **RL agent (DQN)** | Solver, probability guessing |
|---|---|---|---|---|---|
| Beginner | 0% | 92.3% | 96.9% | **94.9%** | 96.5% |
| Intermediate | 0% | 74.1% | 83.7% | **75.0%** | 86.5% |
| Expert | 0% | 17.8% | 44.6% | **29.5%** | 49.0% |

Beginner was trained from scratch, 80,000 games, about 50 minutes on a 4-core CPU.

With no teacher and no rules, the RL agent gets within two points of
both the supervised CNN and the full rule-based solver on beginner. The learning curve (300 held-out boards, no exploring): about 1%
after 2,000 games, 54% after 14,000, 90% after 48,000, and it levels off in
the low-to-mid 90s.

## Curriculum: beginner, then intermediate, then expert

The network is fully convolutional, so a network trained on one board size can
play any other. That allows a curriculum: learn the easy level first, then
start the next level from that network instead of from random weights.

| Tested on | Starting network, no training on this level | After training on this level |
|---|---|---|
| Intermediate | 55.1% (beginner network) | **75.0%** |
| Expert | 17.1% (intermediate network) | **29.5%** |

The beginner network alone won under 1% of expert games, so the intermediate
step mattered. All numbers use the 1,000 evaluation boards.

What changed for the bigger boards:

* **Less exploring.** The starting network already plays sensibly, so epsilon
  starts at 0.05 (intermediate) or 0.02 (expert) instead of 1. An expert win
  can take 200 clicks, so even 1% random clicks ruins many good games. Expert
  ends at 0.002.
* **Fewer games.** 24,000 on intermediate and 16,000 on expert, because each
  game has far more clicks to learn from.
* **Weight averaging (expert only).** On intermediate the held-out win rate
  jumped between 44% and 56% from one check to the next while the learning rate
  was high. For expert, a slow-moving average of the weights is what gets
  tested and saved, which smooths out that noise.
* **Held-out boards versus evaluation boards.** The best intermediate version
  scored 79.7% on the 300 held-out boards but 75.0% on the 1,000 evaluation
  boards. Picking the best of many noisy checks favours a lucky one, which is
  why the reported number always comes from boards that played no part in
  choosing the model.

## Watch it learn, live

```
python watch_rl.py                  # 30,000 games from scratch, ~20-30 min, ends near 90%
python watch_rl.py --games 15000    # shorter
```

![The RL agent learning live](images/rl_live.gif)

Training runs in the background. The window keeps playing showcase games
with the newest version of the network: before each game it grabs a copy
of the network as it is right now, then plays a fresh board with no
exploring. You see it click almost at random and blow up on move 2, then
start opening areas, then clear whole boards. The chart shows the win rate
climbing, against the rule-based solver and the CNN.

The status line shows the Q-value of each click. Green means the agent
expects the click to pay off (Q > 0); orange means it isn't confident.

Unlike the step 3 replay, this is learning *from its own mistakes*: every
lost game goes into the replay buffer and changes the next update.

## Or replay it in a minute

```
python training_replay.py --agent rl --seed 55
```

![Copies of the RL agent trying the same board](images/rl_replay.gif)

23 copies of the network were saved while the beginner agent trained, from
before its first game to after its 80,000th. They take turns on one board
until one solves it: here attempt 16, after 28,000 practice games. The chart
shows each copy's win rate on 200 test boards. The agent doesn't learn from
these attempts. It learned from the practice games it played in between.

To make new copies: `python train_rl.py --snapshots models/rl_snapshots`, then
`python score_snapshots.py --agent rl`.

## Run it

```
python train_rl.py --quick          # 1-minute run to check everything works
python train_rl.py                  # full run: 80,000 games, saves models/rl_beginner.pt
python train_rl.py --level intermediate --init models/rl_beginner.pt --games 24000
python train_rl.py --level expert --init models/rl_intermediate.pt --games 16000 --lr 2e-4 --eps-start 0.02 --eps-end 0.002 --average-decay 0.999
python evaluate.py --agent rl       # win rates on the 1,000 boards
```

Trained networks for all three levels are included. The two bigger levels take
1.5 to 2.5 hours each with `--bf16`, on a CPU that supports it, and about three
times longer without. `watch_rl.py` saves to
`models/rl_beginner_live.pt`, so watching never overwrites it.

## Key design decisions

* DQN over PPO: Minesweeper has a discrete action per cell, and the
  per-cell Q-value map fits the same fully convolutional network as step 3.
  Off-policy replay also reuses each click many times, which matters on a
  CPU.
* Action masking: the agent only ever chooses among hidden cells, both when
  acting and when computing the target's "best next Q".
* Small gamma, because each click is nearly an independent decision.
* I found and fixed a reward-design bug (the blind-guess penalty) by
  working out what Q-value the reward implies, then confirmed it with an
  experiment.
* Comparison with step 3: same network, same boards. Supervised learning
  gets an exact label for every cell on every board; RL only gets one noisy
  reward per click. That's why RL needs far more games and ends lower, and
  why it's still impressive that it gets close with no teacher at all.
