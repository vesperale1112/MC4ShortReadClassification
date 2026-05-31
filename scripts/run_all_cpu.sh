#!/usr/bin/env bash
set -euo pipefail

python scripts/q1_count_reads.py
python scripts/q6_scan_single_k.py
python scripts/q7_scan_combinations.py
python scripts/q2_q3_classify_reads.py
python scripts/q4_group_thresholds.py
python scripts/q5_group_counts_and_pie.py
