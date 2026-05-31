#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.markov_core import (
    Prediction,
    assignment_counts,
    encode_records_as_segments,
    ensure_dir,
    parse_combo,
    predict_reads,
    read_fasta,
    read_genomes,
    read_tsv,
    score_read_by_genome,
    train_markov_model_for_codes,
    write_tsv,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Q2/Q3: classify reads.fa with the best model")
    parser.add_argument("--genomes", default="proj1/genomes")
    parser.add_argument("--reads", default="proj1/reads.fa")
    parser.add_argument("--single-k-results", default="results/q6_single_k_accuracy.tsv")
    parser.add_argument("--combo-results", default="results/q7_combo_accuracy.tsv")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    out_dir = ensure_dir(PROJECT_ROOT / args.out_dir)
    genomes = read_genomes(PROJECT_ROOT / args.genomes)
    records = read_fasta(PROJECT_ROOT / args.reads)

    model_kind, model_spec, model_accuracy = choose_best_model(
        PROJECT_ROOT / args.single_k_results,
        PROJECT_ROOT / args.combo_results,
    )

    if model_kind == "single":
        encoded = encode_records_as_segments(records, int(model_spec))
        model = train_markov_model_for_codes(
            genomes,
            k=int(model_spec),
            query_codes=encoded["concatenated_codes"],
            alpha=args.alpha,
        )
        predictions = predict_reads(model, records)
    else:
        ks = parse_combo(str(model_spec))
        models = []
        for k in ks:
            encoded = encode_records_as_segments(records, k)
            models.append(
                train_markov_model_for_codes(
                    genomes,
                    k=k,
                    query_codes=encoded["concatenated_codes"],
                    alpha=args.alpha,
                )
            )
        predictions = predict_combo_reads(models, records)

    assignment_rows = [
        {
            "read_id": prediction.record_id,
            "assigned": "yes" if prediction.assigned else "no",
            "genome": prediction.genome,
            "description": prediction.description,
            "score": f"{prediction.score:.8f}" if prediction.assigned else "-inf",
            "strand": prediction.strand,
        }
        for prediction in predictions
    ]
    write_tsv(
        out_dir / "read_assignments.tsv",
        assignment_rows,
        ["read_id", "assigned", "genome", "description", "score", "strand"],
    )

    assigned = sum(1 for prediction in predictions if prediction.assigned)
    unassigned = len(predictions) - assigned
    counts = assignment_counts(predictions)
    count_rows = [
        {
            "genome": genome.accession,
            "description": genome.description,
            "assigned_reads": counts.get(genome.accession, 0),
        }
        for genome in genomes
    ]
    write_tsv(out_dir / "group_counts.tsv", count_rows, ["genome", "description", "assigned_reads"])

    summary = (
        f"model_kind\t{model_kind}\n"
        f"model_spec\t{model_spec}\n"
        f"test_accuracy\t{model_accuracy:.6f}\n"
        f"total_reads\t{len(predictions)}\n"
        f"assigned_reads\t{assigned}\n"
        f"unassigned_reads\t{unassigned}\n"
        "assignment_criteria\tforced assignment to the genome with the highest normalized log-likelihood; "
        "only reads without any valid k-mer are unassigned\n"
    )
    (out_dir / "q2_q3_assignment_summary.txt").write_text(summary)
    print(summary, end="")


def choose_best_model(single_path: Path, combo_path: Path) -> tuple[str, str, float]:
    single_rows = read_tsv(single_path)
    combo_rows = read_tsv(combo_path)

    best_single = max(single_rows, key=lambda row: (float(row["accuracy"]), -int(row["k"])))
    best_combo = max(combo_rows, key=lambda row: (float(row["accuracy"]), -len(parse_combo(row["combo"]))))

    single_acc = float(best_single["accuracy"])
    combo_acc = float(best_combo["accuracy"])
    if combo_acc > single_acc:
        return "combo", best_combo["combo"], combo_acc
    return "single", best_single["k"], single_acc


def predict_combo_reads(models, records) -> list[Prediction]:
    accessions = models[0].accessions
    descriptions = models[0].descriptions
    predictions: list[Prediction] = []

    for record in records:
        total_scores = np.zeros(len(accessions), dtype=np.float64)
        strand_votes: list[list[str]] = [[] for _ in accessions]
        valid = True
        for model in models:
            scores, strands = score_read_by_genome(model, record.sequence)
            if np.all(np.isneginf(scores)):
                valid = False
                break
            total_scores += scores
            for idx, strand in enumerate(strands):
                strand_votes[idx].append(strand)
        if not valid:
            predictions.append(Prediction(record.record_id, "unassigned", "unassigned", float("-inf"), "unassigned", False))
            continue
        avg_scores = total_scores / len(models)
        best_idx = int(np.argmax(avg_scores))
        votes = set(strand_votes[best_idx])
        strand = strand_votes[best_idx][0] if len(votes) == 1 else "mixed"
        predictions.append(
            Prediction(
                record_id=record.record_id,
                genome=accessions[best_idx],
                description=descriptions[accessions[best_idx]],
                score=float(avg_scores[best_idx]),
                strand=strand,
                assigned=True,
            )
        )
    return predictions


if __name__ == "__main__":
    main()
