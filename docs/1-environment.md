# Step 1: the game environment

The `minesweeper/` package (`engine.py` and `env.py`) is the "world" the ML
agents live in. There is no learning here. It is the Minesweeper game itself,
wrapped in the standard interface that reinforcement-learning code expects.

## How it works, in plain language

**Two layers.** The engine knows the rules of Minesweeper and nothing else.
The environment translates the game into the language RL agents speak. Keeping
them separate means the rules can be tested alone, and a human, a hand-written
solver, or a neural network can all play the identical game.

**The board.** Three numpy grids: where the mines are, the number on each cell
(how many of its 8 neighbours are mines), and which cells are open. The numbers
are computed all at once by padding the mine grid and adding up 9 shifted
copies of it, instead of looping over every cell.

**Safe first click.** Mines are not placed until the first click. They are then
scattered randomly, avoiding the clicked cell and its 8 neighbours. So the first
click always shows a 0 and opens an area to reason from. Without this, the agent
would sometimes lose on move one through pure luck, which is noise it can't
learn from.

**Flood reveal.** Clicking a 0 means all its neighbours are safe, so the game
opens them automatically, and keeps spreading through connected 0s. It uses a
stack (a to-do list) rather than recursion, so a huge empty area on an expert
board can't crash Python's recursion limit.

**What the agent sees (observation).** A grid of numbers: `-1` for hidden,
`0`-`8` for opened cells. The mine locations are never in the observation. The
agent sees exactly what a human player sees, nothing more.

**What the agent does (action).** One integer picking a cell:
`row * columns + col`. Beginner has 81 possible actions, expert has 480.
I left out flagging: flags only help a human remember, they never change
whether you win, so they would just make the problem bigger.

**Action mask.** Each step also returns which cells are still hidden. Later
agents can use this to never waste a move clicking an open cell.

**Rewards (how the agent is graded).**

| Outcome | Reward |
|---|---|
| Win (all safe cells open) | +1.0 |
| Hit a mine | -1.0 |
| Safe click next to an opened cell | +0.3 |
| Safe click with no open neighbour (a blind guess) | -0.3 |
| Clicking an already-open cell | -0.3 |

The idea: reward careful moves that use information on the board, and
discourage lucky guesses even when they work, so the agent learns to reason
instead of gamble. These were starting values, and the blind-guess penalty
turned out to be a mistake for training: it made the agent prefer risky cells
next to the open area over safer ones elsewhere. The RL agent trains with
+0.3 for every safe click instead. [Step 4](4-reinforcement-learning.md)
explains how I found that.

**Episodes.** A game ends ("terminated") on a win or a loss. As a safety net,
it is also cut off ("truncated") after rows x cols moves, in case an agent gets
stuck clicking open cells forever.

**Reproducibility.** `env.reset(seed=7)` always produces the same board, so
experiments can be repeated and compared fairly.

**Baseline.** A random agent (clicking any hidden cell) won 0 of 1,000 games
at every difficulty. That's the floor every later model must beat.

## Key design decisions

* I separated the game rules from the RL interface so each could be tested
  on its own, and so different agents could play the same game.
* I followed the Gymnasium API, and the environment passes Gymnasium's own
  `check_env` validator, so it plugs into standard RL libraries.
* The observation contains only what a human can see. The agent can't cheat.
* My first reward penalised blind guesses. That taught the RL agent the wrong
  thing, so I removed the penalty for training (see step 4).
* Mines are placed after the first click, which removes unlearnable
  first-move losses.
