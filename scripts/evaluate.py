#!/usr/bin/env python3
"""Command-line entry point for the complete evaluation pipeline."""

from pathlib import Path
import sys

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))

from thirddeck.eval.pipeline import main  # noqa: E402


if __name__ == "__main__":
    main()
