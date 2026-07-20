#!/usr/bin/env python3
"""Select the best training checkpoint by validation loss.

Parses a saved training log file to find the checkpoint with the lowest
validation loss, then copies it to adapters.safetensors (the "active" adapter).

This is a standalone version of the post-training step in fine_tune.py.
Use it when:
  - Training was run without the integrated checkpoint selection
  - You want to re-select from an existing set of checkpoints
  - You have a training.log but need to reapply checkpoint selection

Usage:
    python scripts/select_best_checkpoint.py --adapter-dir adapters/
    python scripts/select_best_checkpoint.py --adapter-dir adapters/ --log-file training.log
    python scripts/select_best_checkpoint.py --adapter-dir adapters/ --save-every 100
"""

import argparse
import sys
from pathlib import Path

# Add scripts/ to path so we can import from fine_tune
SCRIPT_DIR = Path(__file__).parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from fine_tune import parse_val_losses, select_best_checkpoint


def find_log_file(adapter_dir: Path) -> Path | None:
    """Look for a training log in common locations."""
    candidates = [
        adapter_dir / "training.log",           # saved by fine_tune.py
        adapter_dir.parent / "training.log",     # parent of adapters/
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Select the best training checkpoint by validation loss"
    )
    parser.add_argument(
        "--adapter-dir", type=str, required=True,
        help="Directory containing checkpoint files (e.g., adapters/)"
    )
    parser.add_argument(
        "--log-file", type=str, default=None,
        help="Path to training log file. If not provided, looks for "
             "training.log in the adapter directory."
    )
    parser.add_argument(
        "--save-every", type=int, default=50,
        help="Checkpoint save interval used during training (default: 50)"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print selection results without copying files"
    )

    args = parser.parse_args()

    adapter_dir = Path(args.adapter_dir).resolve()
    if not adapter_dir.is_dir():
        print(f"ERROR: Adapter directory not found: {adapter_dir}")
        sys.exit(1)

    # Find log file
    if args.log_file:
        log_path = Path(args.log_file).resolve()
    else:
        log_path = find_log_file(adapter_dir)

    if log_path is None or not log_path.exists():
        print(f"ERROR: No training log file found.")
        if args.log_file:
            print(f"  Specified path does not exist: {args.log_file}")
        else:
            print(f"  Looked in: {adapter_dir / 'training.log'}")
            print(f"  Specify with --log-file <path>")
        sys.exit(1)

    print(f"Reading log file: {log_path}")
    log_text = log_path.read_text()

    # Parse val losses
    val_losses = parse_val_losses(log_text)
    if not val_losses:
        print("ERROR: No validation loss entries found in the log file.")
        print("  Expected lines like: 'Iter 50: Val loss 1.234, Val took 5.678s'")
        sys.exit(1)

    print(f"Found {len(val_losses)} validation loss entries.")

    if args.dry_run:
        # Print summary without copying
        print()
        print("=" * 60)
        print("Checkpoint Selection — DRY RUN (no files will be modified)")
        print("=" * 60)
        best_it, best_loss = min(val_losses, key=lambda x: x[1])
        for it, loss in val_losses:
            marker = " <-- best" if it == best_it else ""
            ckpt = f"{it:07d}_adapters.safetensors"
            print(f"  Iter {it:>6d}: val_loss={loss:.3f}  [{ckpt}]{marker}")
        print("=" * 60)
        return

    result = select_best_checkpoint(adapter_dir, val_losses, save_every=args.save_every)
    if result is None:
        sys.exit(1)


if __name__ == "__main__":
    main()
