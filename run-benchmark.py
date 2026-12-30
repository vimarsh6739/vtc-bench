"""Run a library comparison from the repository root."""

import argparse
import os
import sys
from pathlib import Path

BENCHMARKS = ["fla", "jvp", "liger", "nemo", "flaggems", "equitriton", "generative-recommenders", "mamba"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="list available comparisons")
    parser.add_argument("name", nargs="?", choices=BENCHMARKS)
    parser.add_argument("options", nargs=argparse.REMAINDER, help="options for this comparison")
    args = parser.parse_args()
    if args.list:
        print(*BENCHMARKS, sep="\n")
    elif args.name:
        script = Path(__file__).resolve().parent / "benchmarks" / args.name / "benchmark.py"
        os.execv(sys.executable, [sys.executable, str(script), *args.options])
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
