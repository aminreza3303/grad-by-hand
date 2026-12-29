"""Train XOR and optionally save the steps for the interactive replay."""

import argparse
import json
from pathlib import Path

from .xor import INPUTS, TARGETS, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, metavar="PATH", help="write a JSON replay")
    args = parser.parse_args()

    run = train()
    first, last = run["frames"][0], run["frames"][-1]
    print(f"XOR | {last['step']} updates | learning rate {run['rate']}")
    print(f"Mean binary cross-entropy {first['loss']:.6f} -> {last['loss']:.6f}")
    for point, target, pred in zip(INPUTS, TARGETS, last["pred"]):
        print(f"{str(point):>8}  target {target}  prediction {pred:.6f}")

    if args.export:
        args.export.parent.mkdir(parents=True, exist_ok=True)
        args.export.write_text(json.dumps(run, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Wrote {len(run['frames'])} frames to {args.export}")


if __name__ == "__main__":
    main()
