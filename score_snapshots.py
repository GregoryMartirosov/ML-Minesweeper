"""
Score every training snapshot, for the progress chart in training_replay.py.

    python score_snapshots.py             # about 20-40 min on a laptop
    python score_snapshots.py --games 50  # quicker, rougher

Each snapshot plays the same evaluation boards (seeds 0, 1, 2, ...) on all
three levels, and its win rates are saved to models/snapshots/scores.json.
"""

import argparse
import glob
import json
import os
import time

import torch

from evaluate import play_games_cnn

# Paths are relative to this file, so the scripts work from any folder.
HERE = os.path.dirname(os.path.abspath(__file__))

LEVELS = ["beginner", "intermediate", "expert"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", default=os.path.join(HERE, "models", "snapshots"))
    parser.add_argument("--games", type=int, default=200,
                        help="boards per level (expert uses half)")
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.folder, "step_*.pt")))
    scores = {}
    for f in files:
        t0 = time.time()
        info = torch.load(f, map_location="cpu", weights_only=False)
        row = {"step": info["step"], "boards_seen": info["boards_seen"],
               "round": info["round"]}

        for level in LEVELS:
            games = args.games // 2 if level == "expert" else args.games
            row[level] = play_games_cnn(level, games, f)["win_rate"]
        scores[os.path.basename(f)] = row
        print(f"{os.path.basename(f)}  trained on {row['boards_seen']:>7,} boards  "
              + "  ".join(f"{lv[:5]} {row[lv]:6.1%}" for lv in LEVELS)
              + f"  ({time.time() - t0:.0f}s)")
    with open(os.path.join(args.folder, "scores.json"), "w") as fh:
        json.dump(scores, fh, indent=1)
    print(f"\nSaved {os.path.join(args.folder, 'scores.json')}")


if __name__ == "__main__":
    main()
