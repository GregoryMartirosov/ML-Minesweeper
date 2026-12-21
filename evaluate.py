"""
Measure an agent's win rate on all three difficulties.

    python evaluate.py               # rule-based solver, 1000 games per level
    python evaluate.py --games 200
    python evaluate.py --guess random   # the simpler random-guess version
    python evaluate.py --agent cnn      # the trained neural network (step 3)
    python evaluate.py --agent rl       # the reinforcement learning agent (step 4)

Every game uses a fixed seed (0, 1, 2, ...) so results are reproducible
and later agents can be scored on exactly the same boards.
"""

import argparse
import os
import time

import numpy as np

from minesweeper import MinesweeperEnv
from minesweeper.solver import RuleBasedSolver, deduce

# Paths are relative to this file, so the scripts work from any folder.
HERE = os.path.dirname(os.path.abspath(__file__))


def play_games(level: str, games: int, guess: str = "probability") -> dict:
    env = MinesweeperEnv(level)
    solver = RuleBasedSolver(total_mines=env.difficulty.mines, guess=guess, seed=12345)
    wins = 0
    guesses_per_game, wins_without_guessing = [], 0
    lost_on_logic = 0  # should always be 0: deduced moves are never wrong
    for seed in range(games):
        obs, _ = env.reset(seed=seed)
        solver.reset()
        done = False
        while not done:
            obs, _, terminated, truncated, info = env.step(solver.act(obs))
            done = terminated or truncated
        if info["won"]:
            wins += 1
            wins_without_guessing += solver.guesses == 0
        elif not solver.last_move_was_guess:
            lost_on_logic += 1
        guesses_per_game.append(solver.guesses)
    return {
        "win_rate": wins / games,
        "no_guess_wins": wins_without_guessing / games,
        "avg_guesses": float(np.mean(guesses_per_game)),
        "lost_on_logic": lost_on_logic,
    }


def play_games_cnn(level: str, games: int, model_path: str) -> dict:
    """
    Same boards (seeds 0..games-1), played by the CNN agent.

    All games run side by side and the network scores every board in one
    batch per move, which is much faster on a CPU than one board at a time.
    The policy is exactly CNNAgent's: click the hidden cell with the lowest
    predicted mine probability.

    When the network hits a mine, we ask the rule-based logic whether a
    provably safe cell existed on that board. If yes, the loss was the
    network's mistake; if no, it was a forced guess (like the solver's losses).
    """
    from minesweeper.cnn import load_model, pick_safest, predict

    model = load_model(model_path)
    envs = [MinesweeperEnv(level) for _ in range(games)]
    obs = [env.reset(seed=seed)[0] for seed, env in enumerate(envs)]
    active = list(range(games))
    wins = avoidable = 0
    while active:
        probs = predict(model, [obs[i] for i in active], envs[0].difficulty.mines)
        still = []
        for i, p in zip(active, probs):
            before = obs[i]
            obs[i], _, terminated, truncated, info = envs[i].step(pick_safest(before, p))
            if not (terminated or truncated):
                still.append(i)
            elif info["won"]:
                wins += 1
            elif info["result"] == "mine" and deduce(before)[0]:
                avoidable += 1
        active = still
    return {"win_rate": wins / games, "avoidable_losses": avoidable / games}


def main_cnn(args):
    print(f"CNN agent ({args.model}), {args.games} games per level\n")
    print(f"{'level':<14}{'win rate':>10}{'lost w/ safe move available':>30}{'time':>8}")
    for level in ("beginner", "intermediate", "expert"):
        start = time.time()
        s = play_games_cnn(level, args.games, args.model)
        print(f"{level:<14}{s['win_rate']:>10.1%}{s['avoidable_losses']:>30.1%}"
              f"{time.time() - start:>7.0f}s")


def main_rl(args):
    """The DQN agent: click the hidden cell with the highest Q-value."""
    from minesweeper.dqn import load_model, play_greedy

    print(f"Reinforcement learning (DQN) agent, {args.games} games per level\n")
    print(f"{'level':<14}{'model':<28}{'win rate':>10}{'time':>8}")
    for level in ("beginner", "intermediate", "expert"):
        path = args.model or os.path.join(HERE, "models", f"rl_{level}.pt")
        if not os.path.exists(path):
            print(f"{level:<14}{'(not trained yet)':<28}")
            continue
        start = time.time()
        won = play_greedy(load_model(path), level, range(args.games))
        print(f"{level:<14}{os.path.basename(path):<28}{won.mean():>10.1%}"
              f"{time.time() - start:>7.0f}s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--guess", choices=["probability", "random"],
                        default="probability")
    parser.add_argument("--agent", choices=["solver", "cnn", "rl"], default="solver")
    parser.add_argument("--model", help="trained network to load (default: "
                        "models/cnn.pt for cnn, models/rl_<level>.pt for rl)")

    args = parser.parse_args()
    if args.agent == "cnn":
        args.model = args.model or os.path.join(HERE, "models", "cnn.pt")
        return main_cnn(args)
    if args.agent == "rl":
        return main_rl(args)

    print(f"Rule-based solver ({args.guess} guessing), {args.games} games per level\n")
    print(f"{'level':<14}{'win rate':>10}{'won w/o guessing':>18}"
          f"{'guesses/game':>14}{'time':>8}")
    for level in ("beginner", "intermediate", "expert"):
        start = time.time()
        s = play_games(level, args.games, args.guess)
        assert s["lost_on_logic"] == 0, "a deduced-safe cell was a mine!"
        print(f"{level:<14}{s['win_rate']:>10.1%}{s['no_guess_wins']:>18.1%}"
              f"{s['avg_guesses']:>14.2f}{time.time() - start:>7.0f}s")


if __name__ == "__main__":
    main()
