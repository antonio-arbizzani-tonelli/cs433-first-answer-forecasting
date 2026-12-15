"""On a GPU job: run run_outer_control_and_test_parts.py on several outer splits in turn, one process each.

  python run_parts_in_sequence.py --root ROOT --key-file KEY --context 512 --rate 0.0002 --condition trained
      --splits outer_fold_1,outer_fold_2,outer_fold_3,outer_fold_4,outer_fold_5 [--dry-run]

Reads ROOT/language_model_inputs.bin and writes under ROOT/outer_and_test. With --dry-run, each split only
checks the package and prints its signature. A finished split is checked and skipped, so a stopped job resumes."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--key-file", required=True)
    parser.add_argument("--context", required=True)
    parser.add_argument("--rate", required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    root = args.root
    context = args.context
    rate = args.rate
    condition = args.condition
    splits = args.splits.split(",")
    for split in splits:
        command = [sys.executable, "-u", str(HERE / "run_outer_control_and_test_parts.py"), "--context", context,
                   "--rate", rate, "--condition", condition, "--split", split,
                   "--inputs", str(root / "language_model_inputs.bin"),
                   "--key-file", args.key_file,
                   "--output", str(root / "outer_and_test")]
        if args.dry_run:
            command.append("--dry-run")
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
