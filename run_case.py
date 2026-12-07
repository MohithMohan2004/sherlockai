"""Backward-compatible entry point. Prefer: python -m sherlock.cli run <folder>"""
import sys

from sherlock.cli import main

if __name__ == "__main__":
    sys.exit(main(["run", sys.argv[1] if len(sys.argv) > 1 else "data/synthetic/case_001", *sys.argv[2:]]))
