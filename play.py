"""
Play Minesweeper in the terminal against the same environment the ML
agent will use.  Usage:  python play.py [beginner|intermediate|expert]
Type a move as:  row col   (e.g. "3 4")
"""

import sys

from minesweeper import MinesweeperEnv


def main():
    level = sys.argv[1] if len(sys.argv) > 1 else "beginner"
    env = MinesweeperEnv(difficulty=level)
    env.reset()
    print(env.render())
    while True:
        try:
            r, c = map(int, input("\nrow col > ").split())
        except (ValueError, EOFError):
            print("Enter two numbers, e.g. 3 4  (Ctrl+C to quit)")
            continue
        if not (0 <= r < env.rows and 0 <= c < env.cols):
            print("That cell is off the board.")
            continue
        _, reward, terminated, truncated, info = env.step(r * env.cols + c)
        print(env.render())
        print(f"reward {reward:+.1f}")
        if terminated or truncated:
            print("You win!" if info["won"] else "Boom. Game over.")
            break


if __name__ == "__main__":
    main()
