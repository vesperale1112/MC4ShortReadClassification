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
    encode_records_as_segments,
    ensure_dir,
    iter_transition_codes,
    read_fasta,
    read_genomes,
    write_tsv,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bonus: CPU vs GPU Markov classification benchmark")
    parser.add_argument("--genomes", default="proj1/genomes")
    parser.add_argument("--reads", default="proj1/test.fa", help="Use test.fa by default for a stable benchmark size")
    parser.add_argument("--k", type=int, default=None, help="If omitted, read best k from q6 results")
    parser.add_argument("--single-k-results", default="results/q6_single_k_accuracy.tsv")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    out_dir = ensure_dir(PROJECT_ROOT / args.out_dir)
    try:
        import torch
    except ImportError:
        write_unavailable(out_dir, "PyTorch is not installed")
        return

    cuda_available = torch.cuda.is_available()
    if not cuda_available:
        write_unavailable(out_dir, "torch.cuda.is_available() is False")
        print("CUDA is not available in this shell; wrote bonus_unavailable_summary.txt.")
        return

    k = args.k if args.k is not None else best_k_from_q6(PROJECT_ROOT / args.single_k_results)
    genomes = read_genomes(PROJECT_ROOT / args.genomes)
    records = read_fasta(PROJECT_ROOT / args.reads)
    core_encoded = encode_records_as_segments(records, k)
    encoded = encode_records_for_gpu(core_encoded, len(records))
    genome_codes = encode_genome_transition_codes(genomes, k)
    gpu_training_inputs = prepare_gpu_training_inputs(torch, genome_codes, encoded["unique_codes"])

    training_cpu_times = []
    training_gpu_times = []
    cpu_table = None
    gpu_table = None

    for repeat in range(args.repeats):
        start = time.perf_counter()
        cpu_table = cpu_train_logprob_table(genome_codes, encoded["unique_codes"], args.alpha)
        training_cpu_time = time.perf_counter() - start
        training_cpu_times.append(training_cpu_time)

        torch.cuda.synchronize()
        start = time.perf_counter()
        gpu_table = gpu_train_logprob_table(torch, gpu_training_inputs, args.alpha)
        torch.cuda.synchronize()
        training_gpu_time = time.perf_counter() - start
        training_gpu_times.append(training_gpu_time)

        print(f"training repeat {repeat + 1}: CPU={training_cpu_time:.6f}s GPU={training_gpu_time:.6f}s")

    assert cpu_table is not None
    assert gpu_table is not None
    table_sample_diff = table_sample_max_abs_diff(torch, cpu_table, gpu_table)
    gpu_inputs = prepare_gpu_inputs(torch, gpu_table, encoded)

    cpu_times = []
    gpu_times = []
    cpu_predictions = None
    gpu_predictions = None

    for repeat in range(args.repeats):
        start = time.perf_counter()
        cpu_scores = cpu_score_encoded(cpu_table, encoded)
        cpu_time = time.perf_counter() - start
        cpu_times.append(cpu_time)
        cpu_predictions = np.argmax(cpu_scores, axis=1)

        torch.cuda.synchronize()
        start = time.perf_counter()
        gpu_scores = gpu_score_encoded(torch, gpu_inputs)
        torch.cuda.synchronize()
        gpu_time = time.perf_counter() - start
        gpu_times.append(gpu_time)
        gpu_predictions = torch.argmax(gpu_scores, dim=1).cpu().numpy()

        print(f"scoring repeat {repeat + 1}: CPU={cpu_time:.6f}s GPU={gpu_time:.6f}s")

    assert cpu_predictions is not None
    assert gpu_predictions is not None
    mismatches = int(np.sum(cpu_predictions != gpu_predictions))
    cpu_mean = float(np.mean(cpu_times))
    gpu_mean = float(np.mean(gpu_times))
    speedup = cpu_mean / gpu_mean if gpu_mean > 0 else float("inf")
    training_cpu_mean = float(np.mean(training_cpu_times))
    training_gpu_mean = float(np.mean(training_gpu_times))
    training_speedup = training_cpu_mean / training_gpu_mean if training_gpu_mean > 0 else float("inf")
    device_name = torch.cuda.get_device_name(0)

    write_tsv(
        out_dir / "bonus_cpu_gpu_speed.tsv",
        [
            {
                "k": k,
                "reads": len(records),
                "repeats": args.repeats,
                "training_cpu_mean_seconds": f"{training_cpu_mean:.6f}",
                "training_gpu_mean_seconds": f"{training_gpu_mean:.6f}",
                "training_speedup": f"{training_speedup:.3f}",
                "training_table_sample_max_abs_diff": f"{table_sample_diff:.6g}",
                "cpu_mean_seconds": f"{cpu_mean:.6f}",
                "gpu_mean_seconds": f"{gpu_mean:.6f}",
                "speedup": f"{speedup:.3f}",
                "prediction_mismatches": mismatches,
                "gpu": device_name,
            }
        ],
        [
            "k",
            "reads",
            "repeats",
            "training_cpu_mean_seconds",
            "training_gpu_mean_seconds",
            "training_speedup",
            "training_table_sample_max_abs_diff",
            "cpu_mean_seconds",
            "gpu_mean_seconds",
            "speedup",
            "prediction_mismatches",
            "gpu",
        ],
    )
    summary = (
        f"gpu\t{device_name}\n"
        f"k\t{k}\n"
        f"reads\t{len(records)}\n"
        f"repeats\t{args.repeats}\n"
        f"training_cpu_mean_seconds\t{training_cpu_mean:.6f}\n"
        f"training_gpu_mean_seconds\t{training_gpu_mean:.6f}\n"
        f"training_speedup\t{training_speedup:.3f}\n"
        f"training_table_sample_max_abs_diff\t{table_sample_diff:.6g}\n"
        f"scoring_cpu_mean_seconds\t{cpu_mean:.6f}\n"
        f"scoring_gpu_mean_seconds\t{gpu_mean:.6f}\n"
        f"scoring_speedup\t{speedup:.3f}\n"
        f"prediction_mismatches\t{mismatches}\n"
        "training_timing_scope\tquery log-probability table construction from encoded genome/read k-mers; sequence encoding and CPU-GPU transfer are excluded\n"
        "scoring_timing_scope\tclassification scoring only; model training and read encoding are excluded\n"
    )
    (out_dir / "bonus_summary.txt").write_text(summary)
    print(summary, end="")


def best_k_from_q6(path: Path) -> int:
    import csv

    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    best = max(rows, key=lambda row: (float(row["accuracy"]), -int(row["k"])))
    return int(best["k"])


def write_unavailable(out_dir: Path, reason: str) -> None:
    (out_dir / "bonus_unavailable_summary.txt").write_text(
        f"gpu_available\tno\n"
        f"reason\t{reason}\n"
        "Run this script from the local shell where PyTorch can access CUDA.\n"
    )


def encode_records_for_gpu(core_encoded: dict[str, object], num_records: int) -> dict[str, object]:
    lengths = core_encoded["lengths"]
    concatenated = core_encoded["concatenated_codes"]
    segment_ids = core_encoded["segment_ids"]
    assert isinstance(lengths, np.ndarray)
    assert isinstance(concatenated, np.ndarray)
    assert isinstance(segment_ids, np.ndarray)
    if len(concatenated) == 0:
        raise ValueError("No valid transition codes found for benchmark reads")

    unique_codes, inverse = np.unique(concatenated, return_inverse=True)
    return {
        "num_reads": num_records,
        "lengths": lengths,
        "inverse": inverse.astype(np.int64),
        "segment_ids": segment_ids,
        "unique_codes": unique_codes.astype(np.int64),
    }


def encode_genome_transition_codes(genomes, k: int) -> list[np.ndarray]:
    return [
        np.fromiter(iter_transition_codes(genome.sequence, k), dtype=np.int64)
        for genome in genomes
    ]


def cpu_train_logprob_table(genome_codes: list[np.ndarray], unique_codes: np.ndarray, alpha: float) -> np.ndarray:
    query_codes = unique_codes.astype(np.int64, copy=False)
    query_contexts = query_codes >> 2
    table = np.empty((len(query_codes), len(genome_codes)), dtype=np.float64)

    for col, codes in enumerate(genome_codes):
        sorted_codes = np.sort(codes)
        sorted_contexts = sorted_codes >> 2

        code_counts = count_sorted_occurrences(sorted_codes, query_codes).astype(np.float64)
        context_counts = count_sorted_occurrences(sorted_contexts, query_contexts).astype(np.float64)
        table[:, col] = np.log((code_counts + alpha) / (context_counts + 4.0 * alpha))

    return table


def count_sorted_occurrences(sorted_values: np.ndarray, keys: np.ndarray) -> np.ndarray:
    left = np.searchsorted(sorted_values, keys, side="left")
    right = np.searchsorted(sorted_values, keys, side="right")
    return right - left


def prepare_gpu_training_inputs(torch, genome_codes: list[np.ndarray], unique_codes: np.ndarray) -> dict[str, object]:
    device = torch.device("cuda")
    return {
        "genome_codes": [
            torch.as_tensor(codes, dtype=torch.long, device=device)
            for codes in genome_codes
        ],
        "query_codes": torch.as_tensor(unique_codes, dtype=torch.long, device=device),
        "query_contexts": torch.as_tensor(unique_codes >> 2, dtype=torch.long, device=device),
    }


def gpu_train_logprob_table(torch, gpu_training_inputs: dict[str, object], alpha: float):
    query_codes = gpu_training_inputs["query_codes"]
    query_contexts = gpu_training_inputs["query_contexts"]
    columns = []

    for codes in gpu_training_inputs["genome_codes"]:
        sorted_codes = torch.sort(codes).values
        sorted_contexts = sorted_codes >> 2

        code_counts = count_sorted_occurrences_torch(torch, sorted_codes, query_codes).to(torch.float64)
        context_counts = count_sorted_occurrences_torch(torch, sorted_contexts, query_contexts).to(torch.float64)
        columns.append(torch.log((code_counts + alpha) / (context_counts + 4.0 * alpha)))

    return torch.stack(columns, dim=1)


def count_sorted_occurrences_torch(torch, sorted_values, keys):
    left = torch.searchsorted(sorted_values, keys, right=False)
    right = torch.searchsorted(sorted_values, keys, right=True)
    return right - left


def table_sample_max_abs_diff(torch, cpu_table: np.ndarray, gpu_table) -> float:
    sample_count = min(10000, cpu_table.shape[0])
    if sample_count == 0:
        return 0.0
    sample_idx = np.linspace(0, cpu_table.shape[0] - 1, sample_count, dtype=np.int64)
    gpu_sample = gpu_table.index_select(
        0,
        torch.as_tensor(sample_idx, dtype=torch.long, device=gpu_table.device),
    ).cpu().numpy()
    return float(np.max(np.abs(cpu_table[sample_idx] - gpu_sample)))


def cpu_score_encoded(table: np.ndarray, encoded: dict[str, object]) -> np.ndarray:
    num_reads = int(encoded["num_reads"])
    transition_scores = table[encoded["inverse"]]
    num_genomes = table.shape[1]
    segment_scores = np.zeros((num_reads * 2, num_genomes), dtype=np.float64)
    np.add.at(segment_scores, encoded["segment_ids"], transition_scores)
    lengths = encoded["lengths"].astype(np.float64)
    segment_scores = segment_scores / lengths[:, None]
    segment_scores = segment_scores.reshape(num_reads, 2, num_genomes)
    scores = np.max(segment_scores, axis=1)
    return scores


def prepare_gpu_inputs(torch, gpu_table: np.ndarray, encoded: dict[str, object]) -> dict[str, object]:
    device = torch.device("cuda")
    if hasattr(gpu_table, "is_cuda"):
        table = gpu_table
    else:
        table = torch.as_tensor(gpu_table, dtype=torch.float64, device=device)
    return {
        "table": table,
        "inverse": torch.as_tensor(encoded["inverse"], dtype=torch.long, device=device),
        "segment_ids": torch.as_tensor(encoded["segment_ids"], dtype=torch.long, device=device),
        "lengths": torch.as_tensor(encoded["lengths"], dtype=torch.float64, device=device),
        "num_segments": int(len(encoded["lengths"])),
        "num_genomes": int(table.shape[1]),
        "num_reads": int(encoded["num_reads"]),
    }

def gpu_score_encoded(torch, gpu_inputs: dict[str, object]):
    table = gpu_inputs["table"]
    inverse = gpu_inputs["inverse"]
    segment_ids = gpu_inputs["segment_ids"]
    lengths = gpu_inputs["lengths"]
    num_segments = int(gpu_inputs["num_segments"])
    num_genomes = int(gpu_inputs["num_genomes"])
    num_reads = int(gpu_inputs["num_reads"])
    device = table.device
    transition_scores = table.index_select(0, inverse)
    segment_scores = torch.zeros((num_segments, num_genomes), dtype=torch.float64, device=device)
    segment_scores.index_add_(0, segment_ids, transition_scores)
    segment_scores = segment_scores / lengths[:, None]
    segment_scores = segment_scores.reshape(num_reads, 2, num_genomes)
    return torch.max(segment_scores, dim=1).values


if __name__ == "__main__":
    main()
