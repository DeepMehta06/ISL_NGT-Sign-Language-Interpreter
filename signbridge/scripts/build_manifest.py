#!/usr/bin/env python
"""Convenience wrapper: (re)build the train/val/test manifest CSVs."""

# isort: skip_file
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.phase3.data.manifest_builder import build_manifest

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(build_manifest(force=args.force))
