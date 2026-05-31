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
    read_fasta,
    read_genomes,
    read_truth_map,
    score_encoded_segments_matrix,
    train_markov_model_for_codes,
    write_tsv,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Q6: scan single k-order Markov models")
    parser.add_argument("--genomes", default="proj1/genomes")
    parser.add_argument("--test-fasta", default="proj1/test.fa")
    parser.add_argument("--truth", default="proj1/seq_id.map")
    parser.add_argument("--k-min", type=int, default=3)
    parser.add_argument("--k-max", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--out", default="results/q6_single_k_accuracy.tsv")
    args = parser.parse_args()

    genomes = read_genomes(PROJECT_ROOT / args.genomes)
    records = read_fasta(PROJECT_ROOT / args.test_fasta)
    truth = read_truth_map(PROJECT_ROOT / args.truth, genomes)

    rows = []
    for k in range(args.k_min, args.k_max + 1):
        start = time.perf_counter()
        encoded = encode_records_as_segments(records, k)
        model = train_markov_model_for_codes(genomes, k=k, query_codes=encoded["concatenated_codes"], alpha=args.alpha)
        scores = score_encoded_segments_matrix(model, encoded)
        correct, total, acc = accuracy_from_scores(scores, model.accessions, records, truth)
        elapsed = time.perf_counter() - start
        assigned = int((~np.isneginf(scores).all(axis=1)).sum())
        rows.append(
            {
                "k": k,
                "correct": correct,
                "total": total,
                "accuracy": f"{acc:.6f}",
                "assigned": assigned,
                "unassigned": len(records) - assigned,
                "seconds": f"{elapsed:.3f}",
            }
        )
        print(f"k={k}: accuracy={acc:.6f} ({correct}/{total}), seconds={elapsed:.3f}")

    write_tsv(PROJECT_ROOT / args.out, rows, ["k", "correct", "total", "accuracy", "assigned", "unassigned", "seconds"])
    best = max(rows, key=lambda row: (float(row["accuracy"]), -int(row["k"])))
    print(f"Best single k: {best['k']} accuracy={best['accuracy']}")


if __name__ == "__main__":
    main()
