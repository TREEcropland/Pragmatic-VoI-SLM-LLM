#!/usr/bin/env bash
# End-to-end reproduction reference script for:
# "Pragmatic Value-of-Information Control for Token-Level Small--Large Language Model Collaboration"
#
# Usage:
#   bash scripts/run_all.sh figures-only   # Re-plot IEEE figures in ~3s without GPU
#   bash scripts/run_all.sh eval           # Run full evaluation using provided checkpoints
#   bash scripts/run_all.sh full           # Full pipeline from Stage 1 counterfactual labeling
set -euo pipefail

MODE="${1:-figures-only}"

if [[ "$MODE" == "figures-only" ]]; then
    python scripts/08_reproduce_figures.py \
        --from-summary results/iotj_master_summary.json \
        --out-dir outputs/figures
    exit 0
fi

if [[ "$MODE" == "full" ]]; then
    echo "=== Stage 1: Mixed-Trajectory Counterfactual Labeling (0.5B+7B, 1800 GSM8K train qs) ==="
    python scripts/01_collect_data.py \
        --slm_model Qwen/Qwen2.5-0.5B-Instruct \
        --llm_model Qwen/Qwen2.5-7B-Instruct \
        --out_dir outputs/pit_train_1800_0.5b_7b \
        --num_samples 1800 --seed 123

    echo "=== Stage 2: Train FactorizedPITRouter & DirectVoIRouter (0.5B+7B) ==="
    python scripts/02_train_router.py \
        --data_dir outputs/pit_train_1800_0.5b_7b \
        --out_dir checkpoints/pit_0.5b_7b \
        --epochs 45 --seed 42

    echo "=== Stage 1b & 2b: Cross-Scale Training (1.5B+32B, 600 GSM8K train qs) ==="
    python scripts/01_collect_data.py \
        --slm_model Qwen/Qwen2.5-1.5B-Instruct \
        --llm_model Qwen/Qwen2.5-32B-Instruct \
        --out_dir outputs/pit_train_600_1.5b_32b \
        --num_samples 600 --seed 123
    python scripts/02_train_router.py \
        --data_dir outputs/pit_train_600_1.5b_32b \
        --out_dir checkpoints/pit_1.5b_32b \
        --epochs 45 --seed 42
fi

if [[ "$MODE" == "eval" || "$MODE" == "full" ]]; then
    echo "=== Stage 3a: GSM8K Full Test (N=1,319, 66 configs) ==="
    python scripts/03_eval_gsm8k.py --mode all_fast
    python scripts/03_eval_gsm8k.py --mode sit_jsd
    python scripts/03_eval_gsm8k.py --mode merge_sit_jsd --num_workers 1

    echo "=== Stage 3b: Online Primal-Dual Budget Control (Algorithm 1, 8 streams) ==="
    python scripts/04_eval_online_dual.py

    echo "=== Stage 3c: Zero-Retraining OOD (MATH-500 & HumanEval) ==="
    python scripts/05_eval_ood.py --benchmark math500
    python scripts/05_eval_ood.py --benchmark humaneval

    echo "=== Stage 3d: Cross-Scale Validation (Qwen2.5-1.5B + 32B, 30 configs) ==="
    python scripts/06_eval_scale_32b.py

    echo "=== Stage 3e: Edge Profiling, Diagnostics & Replica Consistency ==="
    python scripts/07_profile_edge.py

    echo "=== Stage 4: Full 147-Config Verification, McNemar Tests & IEEE Figures ==="
    python scripts/08_reproduce_figures.py --root outputs --out-dir outputs/figures
fi
