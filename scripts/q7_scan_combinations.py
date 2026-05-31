#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.markov_core import (
    accuracy_from_scores,
    encode_records_as_segments,
    parse_combo,
    read_fasta,
    read_genomes,
    read_truth_map,
    score_encoded_segments_matrix,
    train_markov_model_for_codes,
    write_tsv,
)


DEFAULT_COMBOS = [
    "3+5",
    "4+6",
    "5+7",
    "6+8",
    "8+10",
    "10+12",
    "12+14",
    "14+16",
    "3+5+7",
    "5+7+9",
    "6+8+10",
    "8+10+12",
    "10+12+14",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Q7: scan combined k-order Markov models")
    parser.add_argument("--genomes", default="proj1/genomes")
    parser.add_argument("--test-fasta", default="proj1/test.fa")
    parser.add_argument("--truth", default="proj1/seq_id.map")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--combo", action="append", dest="combos", help="Combination such as 5+7+9")
    parser.add_argument("--out", default="results/q7_combo_accuracy.tsv")
    args = parser.parse_args()

    combos = [parse_combo(combo) for combo in (args.combos or DEFAULT_COMBOS)]
    needed_k = sorted({k for combo in combos for k in combo})

    genomes = read_genomes(PROJECT_ROOT / args.genomes)
    records = read_fasta(PROJECT_ROOT / args.test_fasta)
    truth = read_truth_map(PROJECT_ROOT / args.truth, genomes)

    score_cache: dict[int, np.ndarray] = {}
    for k in needed_k:
        start = time.perf_counter()
        encoded = encode_records_as_segments(records, k)
        model = train_markov_model_for_codes(genomes, k=k, query_codes=encoded["concatenated_codes"], alpha=args.alpha)
        score_cache[k] = score_encoded_segments_matrix(model, encoded)
        print(f"cached score matrix for k={k} in {time.perf_counter() - start:.3f}s")

    rows = []
    for combo in combos:
        start = time.perf_counter()
        combo_scores = np.mean([score_cache[k] for k in combo], axis=0)
        correct, total, acc = accuracy_from_scores(combo_scores, genomes_accessions(genomes), records, truth)
        elapsed = time.perf_counter() - start
        combo_name = "+".join(str(k) for k in combo)
        rows.append(
            {
                "combo": combo_name,
                "correct": correct,
                "total": total,
                "accuracy": f"{acc:.6f}",
                "seconds": f"{elapsed:.3f}",
            }
        )
        print(f"combo={combo_name}: accuracy={acc:.6f} ({correct}/{total})")

    write_tsv(PROJECT_ROOT / args.out, rows, ["combo", "correct", "total", "accuracy", "seconds"])
    best = max(rows, key=lambda row: (float(row["accuracy"]), -len(parse_combo(row["combo"]))))
    print(f"Best combo: {best['combo']} accuracy={best['accuracy']}")


def genomes_accessions(genomes) -> list[str]:
    return [genome.accession for genome in genomes]


if __name__ == "__main__":
    main()
