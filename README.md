# MC4ShortReadClassification

Short-read genome classification using kth-order Markov models.

This repository contains the code, input files, generated results, and figures for a small-scale bioinformatics project. The task is to classify short genomic reads against 10 reference genomes using kth-order Markov models, evaluate model orders from `k = 3` to `k = 20`, test several combined-order models, and benchmark the core computation on CPU and GPU.

## Project Overview

For each reference genome, the classifier estimates:

```text
P(next base | previous k bases)
```

Each read is scored against every genome using the normalized log-likelihood of its observed transitions. Both the forward strand and reverse-complement strand are scored, and the read is assigned to the genome with the highest score.

Laplace smoothing is used with `alpha = 1.0`:

```text
P(base | context) = (count(context + base) + alpha) / (count(context) + 4 * alpha)
```

To reduce memory usage and speed up high-order models, the implementation constructs probabilities only for transition combinations that appear in the query reads being classified, instead of materializing the full `4^(k+1)` transition space.

## Repository Structure

```text
MC4ShortReadClassification/
├── model.png
├── proj1/
│   ├── reads.fa
│   ├── test.fa
│   ├── seq_id.map
│   └── genomes/
│       └── *.fna
├── src/
│   ├── __init__.py
│   └── markov_core.py
├── scripts/
│   ├── q1_count_reads.py
│   ├── q2_q3_classify_reads.py
│   ├── q4_group_thresholds.py
│   ├── q5_group_counts_and_pie.py
│   ├── q6_scan_single_k.py
│   ├── q7_scan_combinations.py
│   ├── bonus_gpu_benchmark.py
│   ├── run_all_cpu.sh
│   └── run_bonus_gpu.sh
└── results/
    ├── *.txt
    ├── *.tsv
    └── *.png
```

## Requirements

Python 3.10 or newer is recommended.

Required Python packages:

```bash
python -m pip install numpy matplotlib
```

Optional package for the GPU benchmark:

```bash
python -m pip install torch
```

The GPU benchmark requires a CUDA-capable PyTorch installation and a shell where `torch.cuda.is_available()` returns `True`.

## Quick Start

Run all CPU analyses from the repository root:

```bash
bash scripts/run_all_cpu.sh
```

This command regenerates the main result files under `results/`, including:

- read count
- single-k model accuracy scan
- combined-k model accuracy scan
- final read assignments
- group-count summaries
- pie chart for groups with at least 10 assigned reads

Run the optional GPU benchmark:

```bash
bash scripts/run_bonus_gpu.sh
```

## Main Scripts

| Script | Purpose |
|:--|:--|
| `scripts/q1_count_reads.py` | Count the number of reads in `proj1/reads.fa`. |
| `scripts/q2_q3_classify_reads.py` | Classify `reads.fa` using the best selected model and report assigned/unassigned reads. |
| `scripts/q4_group_thresholds.py` | Count how many genome groups have at least 1, 5, 10, or 50 assigned reads. |
| `scripts/q5_group_counts_and_pie.py` | List groups with at least 10 reads and generate a pie chart. |
| `scripts/q6_scan_single_k.py` | Evaluate single-order Markov models for `k = 3` to `20` on the labeled test set. |
| `scripts/q7_scan_combinations.py` | Evaluate two- and three-order combined Markov models. |
| `scripts/bonus_gpu_benchmark.py` | Benchmark CPU vs GPU probability-table construction and scoring. |

## Reproducing Individual Results

Count reads:

```bash
python scripts/q1_count_reads.py
```

Scan single-k models:

```bash
python scripts/q6_scan_single_k.py --k-min 3 --k-max 20
```

Scan combined-k models:

```bash
python scripts/q7_scan_combinations.py
```

Classify the reads in `reads.fa` using the best model:

```bash
python scripts/q2_q3_classify_reads.py
```

Generate group-threshold results:

```bash
python scripts/q4_group_thresholds.py
```

Generate the table and pie chart for groups with at least 10 reads:

```bash
python scripts/q5_group_counts_and_pie.py
```

Run the GPU benchmark:

```bash
python scripts/bonus_gpu_benchmark.py
```

## Key Results

- Total reads in `reads.fa`: `1876`
- Assigned reads: `1876`
- Unassigned reads: `0`
- Best single-k model: `k = 18`
- Best single-k test accuracy: `0.999800`
- Best tested combined model: `14+16`
- Best combined-model test accuracy: `0.999750`

The best tested combined model did not outperform the best single-order model, so the final classification used the single `k = 18` Markov model.

## GPU Benchmark Summary

The GPU benchmark was run for `k = 18` on 20,000 test reads. It measures the core numerical workload only: query-specific log-probability table construction and read scoring. FASTA parsing, DNA encoding, and CPU-GPU transfer are excluded from the timing.

| Task | CPU mean seconds | GPU mean seconds | Speedup |
|:--|--:|--:|--:|
| Query-specific log-probability table construction | 3.237318 | 0.139775 | 23.161x |
| Read classification scoring | 0.475665 | 0.026904 | 17.680x |

Correctness checks:

- `training_table_sample_max_abs_diff = 0`
- `prediction_mismatches = 0`

## Output Files

Important generated outputs include:

| File | Description |
|:--|:--|
| `results/q1_read_count.txt` | Total read count for `reads.fa`. |
| `results/q2_q3_assignment_summary.txt` | Assigned/unassigned read summary. |
| `results/read_assignments.tsv` | Per-read classification output. |
| `results/group_counts.tsv` | Assigned read count per genome. |
| `results/q4_group_thresholds.tsv` | Number of groups passing each read-count threshold. |
| `results/q5_groups_at_least_10.tsv` | Groups with at least 10 assigned reads. |
| `results/q5_group_pie.png` | Pie chart for relative group frequencies. |
| `results/q6_single_k_accuracy.tsv` | Single-k test accuracy scan. |
| `results/q6_single_k_accuracy.png` | Single-k accuracy plot. |
| `results/q7_combo_accuracy.tsv` | Combined-k test accuracy scan. |
| `results/q7_combo_accuracy.png` | Combined-k accuracy plot. |
| `results/bonus_summary.txt` | GPU benchmark summary. |
| `results/bonus_cpu_gpu_speed.tsv` | CPU/GPU benchmark timing table. |

## Notes

- All commands should be run from the repository root.
- Result files under `results/` may be overwritten when scripts are rerun.
- The classifier uses forced assignment for valid reads: a read is assigned to the genome with the highest normalized log-likelihood unless no valid k-mer transition exists.
