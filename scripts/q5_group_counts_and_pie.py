#!/usr/bin/env python
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.markov_core import ensure_dir, read_genomes, read_tsv, write_tsv

matplotlib_config = ensure_dir(PROJECT_ROOT / "results" / ".matplotlib")
os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_config))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description="Q5: list groups with >=10 reads and draw pie chart")
    parser.add_argument("--genomes", default="proj1/genomes")
    parser.add_argument("--assignments", default="results/read_assignments.tsv")
    parser.add_argument("--out-table", default="results/q5_groups_at_least_10.tsv")
    parser.add_argument("--out-pie", default="results/q5_group_pie.png")
    args = parser.parse_args()

    genomes = read_genomes(PROJECT_ROOT / args.genomes)
    descriptions = {genome.accession: genome.description for genome in genomes}
    rows = read_tsv(PROJECT_ROOT / args.assignments)
    counts = Counter(row["genome"] for row in rows if row["assigned"] == "yes")

    selected = [
        (accession, count)
        for accession, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        if count >= 10
    ]
    output_rows = [
        {
            "genome": accession,
            "description": descriptions.get(accession, ""),
            "assigned_reads": count,
        }
        for accession, count in selected
    ]
    write_tsv(PROJECT_ROOT / args.out_table, output_rows, ["genome", "description", "assigned_reads"])

    if selected:
        labels = [accession for accession, _ in selected]
        sizes = [count for _, count in selected]
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.pie(sizes, labels=labels, autopct="%1.1f%%", startangle=90)
        ax.axis("equal")
        ax.set_title("Relative frequency of groups with at least 10 reads")
        ensure_dir((PROJECT_ROOT / args.out_pie).parent)
        fig.tight_layout()
        fig.savefig(PROJECT_ROOT / args.out_pie, dpi=200)
        plt.close(fig)
    print(f"groups with at least 10 reads: {len(selected)}")


if __name__ == "__main__":
    main()
