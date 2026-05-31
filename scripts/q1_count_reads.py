#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.markov_core import ensure_dir, read_fasta


def main() -> None:
    parser = argparse.ArgumentParser(description="Q1: count reads in reads.fa")
    parser.add_argument("--reads", default="proj1/reads.fa")
    parser.add_argument("--out", default="results/q1_read_count.txt")
    args = parser.parse_args()

    records = read_fasta(PROJECT_ROOT / args.reads)
    out_path = PROJECT_ROOT / args.out
    ensure_dir(out_path.parent)
    out_path.write_text(f"total_reads\t{len(records)}\n")
    print(f"Q1 total reads: {len(records)}")


if __name__ == "__main__":
    main()
