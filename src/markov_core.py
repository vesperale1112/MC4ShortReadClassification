from __future__ import annotations

import csv
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


BASE_TO_INT = {
    "A": 0,
    "C": 1,
    "G": 2,
    "T": 3,
    "a": 0,
    "c": 1,
    "g": 2,
    "t": 3,
}
COMPLEMENT = str.maketrans("ACGTacgt", "TGCAtgca")
LOG_QUARTER = math.log(0.25)


@dataclass(frozen=True)
class FastaRecord:
    record_id: str
    description: str
    sequence: str


@dataclass(frozen=True)
class GenomeInfo:
    accession: str
    description: str
    header: str
    path: Path
    sequence: str


@dataclass
class GenomeModel:
    accession: str
    description: str
    log_probs: dict[int, float]
    context_default_log_probs: dict[int, float]
    transition_count: int


@dataclass
class MarkovModel:
    k: int
    alpha: float
    genomes: list[GenomeModel]

    @property
    def accessions(self) -> list[str]:
        return [genome.accession for genome in self.genomes]

    @property
    def descriptions(self) -> dict[str, str]:
        return {genome.accession: genome.description for genome in self.genomes}


@dataclass(frozen=True)
class Prediction:
    record_id: str
    genome: str
    description: str
    score: float
    strand: str
    assigned: bool


def read_fasta(path: str | Path) -> list[FastaRecord]:
    records: list[FastaRecord] = []
    current_header: str | None = None
    chunks: list[str] = []
    path = Path(path)

    with path.open() as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_header is not None:
                    records.append(_make_fasta_record(current_header, chunks))
                current_header = line[1:].strip()
                chunks = []
            else:
                chunks.append(line)

    if current_header is not None:
        records.append(_make_fasta_record(current_header, chunks))

    return records


def _make_fasta_record(header: str, chunks: Sequence[str]) -> FastaRecord:
    record_id = header.split()[0] if header else ""
    return FastaRecord(record_id=record_id, description=header, sequence="".join(chunks).upper())


def read_genomes(genomes_dir: str | Path) -> list[GenomeInfo]:
    genomes: list[GenomeInfo] = []
    for path in sorted(Path(genomes_dir).glob("*.fna")):
        records = read_fasta(path)
        if len(records) != 1:
            raise ValueError(f"Expected exactly one FASTA record in {path}, found {len(records)}")
        record = records[0]
        genomes.append(
            GenomeInfo(
                accession=path.stem,
                description=parse_genome_description(record.description),
                header=record.description,
                path=path,
                sequence=record.sequence,
            )
        )
    if not genomes:
        raise ValueError(f"No .fna genome files found under {genomes_dir}")
    return genomes


def parse_genome_description(header: str) -> str:
    parts = header.split("|", 4)
    if len(parts) == 5:
        return parts[4].strip()
    pieces = header.split(maxsplit=1)
    return pieces[1].strip() if len(pieces) == 2 else header.strip()


def read_truth_map(path: str | Path, genomes: Sequence[GenomeInfo]) -> dict[str, str]:
    description_to_accession = {genome.description: genome.accession for genome in genomes}
    truth: dict[str, str] = {}
    path = Path(path)
    with path.open() as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2:
                raise ValueError(f"Malformed truth-map line {line_no} in {path}: {line!r}")
            record_id, description = parts
            if description not in description_to_accession:
                raise ValueError(
                    f"Truth label on line {line_no} does not match any genome description: "
                    f"{description!r}"
                )
            truth[record_id] = description_to_accession[description]
    return truth


def reverse_complement(sequence: str) -> str:
    return sequence.translate(COMPLEMENT)[::-1]


def iter_transition_codes(sequence: str, k: int) -> Iterable[int]:
    window_size = k + 1
    mask = (1 << (2 * window_size)) - 1
    code = 0
    valid_len = 0

    for base in sequence:
        value = BASE_TO_INT.get(base)
        if value is None:
            code = 0
            valid_len = 0
            continue
        code = ((code << 2) | value) & mask
        valid_len += 1
        if valid_len >= window_size:
            yield code


def transition_codes(sequence: str, k: int) -> list[int]:
    return list(iter_transition_codes(sequence, k))


def train_markov_model_for_codes(
    genomes: Sequence[GenomeInfo],
    k: int,
    query_codes: Sequence[int] | np.ndarray,
    alpha: float = 1.0,
) -> MarkovModel:
    if k < 0:
        raise ValueError("k must be non-negative")
    if alpha <= 0:
        raise ValueError("alpha must be positive")

    query_codes_array = np.asarray(query_codes, dtype=np.int64)
    if query_codes_array.size == 0:
        return MarkovModel(
            k=k,
            alpha=alpha,
            genomes=[
                GenomeModel(genome.accession, genome.description, {}, {}, 0)
                for genome in genomes
            ],
        )
    query_codes_unique = np.unique(query_codes_array)
    query_contexts_unique = np.unique(query_codes_unique >> 2)

    genome_models: list[GenomeModel] = []
    for genome in genomes:
        codes = np.fromiter(iter_transition_codes(genome.sequence, k), dtype=np.int64)
        if len(codes) == 0:
            genome_models.append(
                GenomeModel(genome.accession, genome.description, {}, {}, 0)
            )
            continue

        contexts = codes >> 2
        context_mask = mask_in_sorted(contexts, query_contexts_unique)
        selected_contexts = contexts[context_mask]
        unique_contexts, context_count_values = np.unique(selected_contexts, return_counts=True)
        context_counts = {
            int(context): int(count)
            for context, count in zip(unique_contexts.tolist(), context_count_values.tolist())
        }

        code_mask = mask_in_sorted(codes, query_codes_unique)
        selected_codes = codes[code_mask]
        unique_codes, code_count_values = np.unique(selected_codes, return_counts=True)

        context_default_log_probs: dict[int, float] = {}
        for context, count in context_counts.items():
            context_default_log_probs[context] = math.log(alpha / (count + 4.0 * alpha))

        log_probs: dict[int, float] = {}
        for code, count in zip(unique_codes.tolist(), code_count_values.tolist()):
            code_int = int(code)
            context = code_int >> 2
            log_probs[code_int] = math.log((count + alpha) / (context_counts[context] + 4.0 * alpha))

        genome_models.append(
            GenomeModel(
                accession=genome.accession,
                description=genome.description,
                log_probs=log_probs,
                context_default_log_probs=context_default_log_probs,
                transition_count=int(codes.size),
            )
        )

    return MarkovModel(k=k, alpha=alpha, genomes=genome_models)


def mask_in_sorted(values: np.ndarray, sorted_keys: np.ndarray) -> np.ndarray:
    if sorted_keys.size == 0 or values.size == 0:
        return np.zeros(values.shape, dtype=bool)
    positions = np.searchsorted(sorted_keys, values, side="left")
    valid = positions < sorted_keys.size
    mask = np.zeros(values.shape, dtype=bool)
    valid_positions = positions[valid]
    mask[valid] = sorted_keys[valid_positions] == values[valid]
    return mask


def score_codes_against_genome(codes: Sequence[int], genome_model: GenomeModel) -> float:
    if len(codes) == 0:
        return float("-inf")
    total = 0.0
    log_probs = genome_model.log_probs
    context_defaults = genome_model.context_default_log_probs
    for code in codes:
        total += score_code_against_genome(code, log_probs, context_defaults)
    return total / len(codes)


def score_code_against_genome(
    code: int,
    log_probs: dict[int, float] | GenomeModel,
    context_default_log_probs: dict[int, float] | None = None,
) -> float:
    if isinstance(log_probs, GenomeModel):
        genome_model = log_probs
        return genome_model.log_probs.get(
            int(code),
            genome_model.context_default_log_probs.get(int(code) >> 2, LOG_QUARTER),
        )
    assert context_default_log_probs is not None
    return log_probs.get(int(code), context_default_log_probs.get(int(code) >> 2, LOG_QUARTER))


def score_read_by_genome(model: MarkovModel, sequence: str) -> tuple[np.ndarray, list[str]]:
    forward_codes = transition_codes(sequence, model.k)
    reverse_codes = transition_codes(reverse_complement(sequence), model.k)

    scores = np.full(len(model.genomes), float("-inf"), dtype=np.float64)
    strands: list[str] = ["unassigned"] * len(model.genomes)
    for idx, genome_model in enumerate(model.genomes):
        forward_score = score_codes_against_genome(forward_codes, genome_model)
        reverse_score = score_codes_against_genome(reverse_codes, genome_model)
        if forward_score == float("-inf") and reverse_score == float("-inf"):
            continue
        if reverse_score > forward_score:
            scores[idx] = reverse_score
            strands[idx] = "-"
        else:
            scores[idx] = forward_score
            strands[idx] = "+"
    return scores, strands


def predict_read(model: MarkovModel, record: FastaRecord) -> Prediction:
    scores, strands = score_read_by_genome(model, record.sequence)
    if np.all(np.isneginf(scores)):
        return Prediction(record.record_id, "unassigned", "unassigned", float("-inf"), "unassigned", False)
    best_idx = int(np.argmax(scores))
    genome = model.genomes[best_idx]
    return Prediction(
        record_id=record.record_id,
        genome=genome.accession,
        description=genome.description,
        score=float(scores[best_idx]),
        strand=strands[best_idx],
        assigned=True,
    )


def predict_reads(model: MarkovModel, records: Sequence[FastaRecord]) -> list[Prediction]:
    return [predict_read(model, record) for record in records]


def score_reads_matrix(model: MarkovModel, records: Sequence[FastaRecord]) -> np.ndarray:
    encoded = encode_records_as_segments(records, model.k)
    if len(encoded["concatenated_codes"]) == 0:
        return np.full((len(records), len(model.genomes)), float("-inf"), dtype=np.float64)
    return score_encoded_segments_matrix(model, encoded)


def score_reads_matrix_slow(model: MarkovModel, records: Sequence[FastaRecord]) -> np.ndarray:
    matrix = np.full((len(records), len(model.genomes)), float("-inf"), dtype=np.float64)
    for row, record in enumerate(records):
        matrix[row], _ = score_read_by_genome(model, record.sequence)
    return matrix


def encode_records_as_segments(records: Sequence[FastaRecord], k: int) -> dict[str, np.ndarray | int]:
    segment_codes: list[list[int]] = []
    for record in records:
        segment_codes.append(transition_codes(record.sequence, k))
        segment_codes.append(transition_codes(reverse_complement(record.sequence), k))

    lengths = np.array([len(codes) for codes in segment_codes], dtype=np.int64)
    concatenated_codes = np.array([code for codes in segment_codes for code in codes], dtype=np.int64)
    segment_ids = np.repeat(np.arange(len(segment_codes), dtype=np.int64), lengths)
    return {
        "num_reads": len(records),
        "lengths": lengths,
        "concatenated_codes": concatenated_codes,
        "segment_ids": segment_ids,
    }


def score_encoded_segments_matrix(model: MarkovModel, encoded: dict[str, np.ndarray | int]) -> np.ndarray:
    num_reads = int(encoded["num_reads"])
    lengths = encoded["lengths"]
    concatenated_codes = encoded["concatenated_codes"]
    segment_ids = encoded["segment_ids"]
    assert isinstance(lengths, np.ndarray)
    assert isinstance(concatenated_codes, np.ndarray)
    assert isinstance(segment_ids, np.ndarray)

    if len(concatenated_codes) == 0:
        return np.full((num_reads, len(model.genomes)), float("-inf"), dtype=np.float64)

    unique_codes, inverse = np.unique(concatenated_codes, return_inverse=True)
    num_segments = len(lengths)
    matrix = np.full((num_reads, len(model.genomes)), float("-inf"), dtype=np.float64)
    valid_lengths = lengths.astype(np.float64)

    for genome_idx, genome_model in enumerate(model.genomes):
        unique_scores = np.fromiter(
            (score_code_against_genome(int(code), genome_model) for code in unique_codes),
            dtype=np.float64,
            count=len(unique_codes),
        )
        transition_scores = unique_scores[inverse]
        segment_totals = np.bincount(segment_ids, weights=transition_scores, minlength=num_segments)
        segment_scores = np.full(num_segments, float("-inf"), dtype=np.float64)
        valid = lengths > 0
        segment_scores[valid] = segment_totals[valid] / valid_lengths[valid]
        per_read = segment_scores.reshape(num_reads, 2)
        matrix[:, genome_idx] = np.max(per_read, axis=1)

    return matrix


def predictions_from_score_matrix(
    scores: np.ndarray,
    accessions: Sequence[str],
    record_ids: Sequence[str],
) -> list[Prediction]:
    predictions: list[Prediction] = []
    for row, record_id in enumerate(record_ids):
        if np.all(np.isneginf(scores[row])):
            predictions.append(Prediction(record_id, "unassigned", "unassigned", float("-inf"), "unassigned", False))
            continue
        best_idx = int(np.argmax(scores[row]))
        predictions.append(
            Prediction(
                record_id=record_id,
                genome=accessions[best_idx],
                description="",
                score=float(scores[row, best_idx]),
                strand="mixed",
                assigned=True,
            )
        )
    return predictions


def accuracy(predictions: Sequence[Prediction], truth: dict[str, str]) -> tuple[int, int, float]:
    correct = 0
    total = 0
    for prediction in predictions:
        expected = truth.get(prediction.record_id)
        if expected is None:
            continue
        total += 1
        if prediction.genome == expected:
            correct += 1
    return correct, total, correct / total if total else float("nan")


def accuracy_from_scores(
    scores: np.ndarray,
    accessions: Sequence[str],
    records: Sequence[FastaRecord],
    truth: dict[str, str],
) -> tuple[int, int, float]:
    correct = 0
    total = 0
    for row, record in enumerate(records):
        expected = truth.get(record.record_id)
        if expected is None:
            continue
        total += 1
        if not np.all(np.isneginf(scores[row])):
            predicted = accessions[int(np.argmax(scores[row]))]
            if predicted == expected:
                correct += 1
    return correct, total, correct / total if total else float("nan")


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_tsv(path: str | Path, rows: Sequence[dict[str, object]], fieldnames: Sequence[str]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def read_tsv(path: str | Path) -> list[dict[str, str]]:
    path = Path(path)
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def assignment_counts(predictions: Sequence[Prediction]) -> Counter[str]:
    return Counter(prediction.genome for prediction in predictions if prediction.assigned)


def parse_combo(combo: str) -> tuple[int, ...]:
    return tuple(int(part) for part in combo.replace(",", "+").split("+") if part)
