"""
Watch the rule-based solver play a game, move by move, in the terminal.
Made for screen recordings.

    python demo.py                      # beginner board, seed 0
    python demo.py expert --seed 3      # pick a level and a board
    python demo.py intermediate --delay 0.05   # faster animation
"""

import argparse
import os
import time

from minesweeper import MinesweeperEnv
from minesweeper.solver import RuleBasedSolver


def clear_screen():
    os.system("cls" if os.name == "nt" else "clear")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("level", nargs="?", default="beginner",
                        choices=["beginner", "intermediate", "expert"])
    parser.add_argument("--seed", type=int, default=0, help="which board to play")
    parser.add_argument("--delay", type=float, default=0.25,
                        help="seconds to pause between moves")
    args = parser.parse_args()

    env = MinesweeperEnv(args.level)
    solver = RuleBasedSolver(total_mines=env.difficulty.mines, seed=12345)
    obs, _ = env.reset(seed=args.seed)
    solver.reset()

    move, done = 0, False
    while not done:
        action = solver.act(obs)
        r, c = divmod(action, env.cols)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        move += 1

        kind = "GUESS (safest cell by probability)" if solver.last_move_was_guess \
            else "LOGIC (proven safe)"
        clear_screen()
        print(f"Rule-based solver | {args.level} | board seed {args.seed}\n")
        print(env.render())
        print(f"\nMove {move}: clicked row {r}, col {c}   [{kind}]")
        print(f"Reward {reward:+.1f}   Guesses so far: {solver.guesses}")
        time.sleep(args.delay)

    print("\nSOLVED!" if info["won"] else "\nHit a mine on a forced guess. Game over.")


if __name__ == "__main__":
    main()
