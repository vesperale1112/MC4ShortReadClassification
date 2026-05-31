#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.markov_core import read_tsv, write_tsv


def main() -> None:
    parser = argparse.ArgumentParser(description="Q4: count groups with at least j assigned reads")
    parser.add_argument("--assignments", default="results/read_assignments.tsv")
    parser.add_argument("--out", default="results/q4_group_thresholds.tsv")
    args = parser.parse_args()

    rows = read_tsv(PROJECT_ROOT / args.assignments)
    counts = Counter(row["genome"] for row in rows if row["assigned"] == "yes")
    output_rows = []
    for threshold in [1, 5, 10, 50]:
        output_rows.append(
            {
                "minimum_reads_in_group": threshold,
                "number_of_groups": sum(1 for count in counts.values() if count >= threshold),
            }
        )
    write_tsv(PROJECT_ROOT / args.out, output_rows, ["minimum_reads_in_group", "number_of_groups"])
    for row in output_rows:
        print(f"j={row['minimum_reads_in_group']}: groups={row['number_of_groups']}")


if __name__ == "__main__":
    main()
