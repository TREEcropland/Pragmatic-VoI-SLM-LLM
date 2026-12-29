# Pragmatic Value-of-Information Control for Token-Level Small–Large Language Model Collaboration

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python 3.10+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg" alt="PyTorch"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Models-Qwen2.5%20(0.5B%2B7B%20%7C%201.5B%2B32B)-orange.svg" alt="Qwen2.5">
  <img src="https://img.shields.io/badge/Evaluations-147%20Configs%20%7C%20127%2C684%20Runs-purple.svg" alt="147 Configs">
</p>

Official implementation, pre-trained lightweight edge routers, verified experimental tables, and reproduction scripts for:

> **Pragmatic Value-of-Information Control for Token-Level Small–Large Language Model Collaboration**  
> **Jijia Tian**, **Mu Jia**, **Junting Chen\***, and **Pooi-Yuen Kam**  
> *School of Science and Engineering, School of Artificial Intelligence, and Shenzhen Future Network of Intelligence Institute (FNii-Shenzhen), The Chinese University of Hong Kong (Shenzhen), China*  
> (\*Corresponding author: Junting Chen)

---

## Overview

<p align="center">
  <img src="assets/architecture.png" alt="Cloud-Mirrored Edge-Cloud Collaborative Token Generation and Pragmatic VoI" width="100%">
</p>

Token-level edge–cloud collaborative decoding allows an on-device small language model (SLM) to generate routine tokens locally while selectively consulting a cloud large language model (LLM) over a compact top-$K$ candidate pool. However, our counterfactual audit of **11,151** cloud-divergent high-entropy steps on GSM8K reveals that **89.97%** of uncertainty-triggered cloud interventions do not improve final-answer correctness (**82.87%** exhibit *pragmatic equifinality* and **7.10%** cause *harmful interventions*, leaving only **10.03%** genuine rescues).

This repository implements our **Level-C Pragmatic Information Theory (PIT)** framework for budget-constrained edge–cloud collaborative token generation:

1. **Cloud-Mirrored Architecture & Telescoping Pragmatic VoI:** Eliminates candidate-list uplink traffic via a weight-synchronized cloud SLM replica and links signed per-step pragmatic value of information $\mathrm{VoI}_t(K) = \mathbb{E}[\Delta_t(K)\mid \mathbf{z}_t] \in [-1, +1]$ directly to end-to-end task accuracy gain.
2. **Online Primal–Dual Control & Closed-Form Dynamic-Bit Rule:** Tracks stationary and abruptly time-varying communication budgets $\bar{B}_t$ causally via $\lambda_{t+1} = \max\{0, \lambda_t + \eta(C(K_t^*) - \bar{B}_t)\}$ with provable deterministic budget feasibility and $O(1)$ dynamic candidate selection $K_t^* \in \{0, 2, 4, 8\}$ ($0$–$3$ downlink bits vs. $18$-bit open-vocabulary indices).
3. **Sub-Millisecond Dual-Branch Edge Router:** A **104.8K-parameter** ($0.20\text{ MB}$ FP16) causal router operating directly on the SLM's penultimate hidden state $\mathbf{h}_t$ and a $22$-dimensional local summary vector $\mathbf{s}_t$, requiring **zero extra SLM forward passes** and **$0.343\text{ ms}$ on a single CPU core** ($116\times$ faster than GPU-based SIT-JSD).

---

## Key Results

All results below are compiled from **147 clean-link configurations** totaling **127,684 deterministic greedy decoding evaluations** (full data in [`results/iotj_master_summary.json`](results/iotj_master_summary.json) and [`results/tables/`](results/tables/)).

### 1. Cross-Benchmark Performance (Zero Target-Domain Retraining on MATH-500 & HumanEval)

| Benchmark (Model Pair) | Method (Downlink Feedback) | Acc. / Pass@1 (%) | Call Rate (%) | Downlink Bits / Query | Avg. Step Cost $\bar{C}$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **GSM8K** ($1{,}319$ qs, 0.5B + 7B) | Edge SLM / Cloud LLM Bounds | 44.20 / 92.04 | 0.0 / 100.0 | 0.0 / 5,121.7 | 0.000 / 10.00 |
| | Query-Level Cascade (18b, 65% offload) | 79.30 | 64.28 | 3,311.9 | 6.428 |
| | Trained-OpenVocab (18b, $\lambda = 0.0015$) | 83.85 | 14.87 | 779.6 | 1.489 |
| | S2T Fixed $K=8$ (3b, $\tau = 0.55$ / $0.30$) | 81.88 / 86.66 | 16.20 / 22.40 | 139.6 / 190.2 | 0.402 / 0.553 |
| | SIT-JSD + Dyn-$K$ (1–3b, $\tau = 0.30$) | 80.67 | 21.87 | 76.6 | 0.350 |
| | Direct-VoI Ablation (0–3b, $\lambda = 0.0020$) | 79.68 | 12.86 | 89.5 | 0.281 |
| | **Ours: Factorized PIT ($\lambda = 0.0012$ / $0.0002$)** | **85.67 / 88.02** | **18.94 / 25.58** | **104.1 / 174.2** | **0.369 / 0.556** |
| **MATH-500 OOD** ($500$ qs, 0.5B + 7B) | Edge SLM / Cloud LLM Bounds | 27.40 / 72.80 | 0.0 / 100.0 | 0.0 / 9,490.0 | 0.000 / 10.00 |
| | S2T Fixed $K=8$ (3b, $\tau = 0.85$ / $0.55$) | 51.00 / 63.60 | 8.32 / 14.69 | 133.6 / 230.1 | 0.202 / 0.358 |
| | SIT-Emb + Dyn-$K$ (1–3b, $\tau = 0.30$) | 62.20 | 19.57 | 130.2 | 0.315 |
| | **Ours: Factorized PIT ($\lambda = 0.0035$ / $0.0012$)** | **57.60 / 66.60** | **9.38 / 16.17** | **94.4 / 166.1** | **0.179 / 0.317** |
| **HumanEval OOD** ($164$ qs, 0.5B + 7B) | Edge SLM / Cloud LLM Bounds | 28.66 / 78.66 | 0.0 / 100.0 | 0.0 / 3,498.1 | 0.000 / 10.00 |
| | S2T Fixed $K=8$ (3b, $\tau = 0.30$) | 73.17 | 12.69 | 74.0 | 0.308 |
| | SIT-Emb + Dyn-$K$ (1–3b, $\tau = 0.30$) | 68.29 | 11.91 | 32.2 | 0.194 |
| | **Ours: Factorized PIT ($\lambda = 0.0008$ / $0.0002$)** | **76.22 / 77.44** | **14.10 / 15.36** | **61.6 / 78.0** | **0.289 / 0.341** |
| **GSM8K Scale** ($500$ qs, 1.5B + 32B) | Edge SLM / Cloud LLM Bounds | 65.80 / 95.00 | 0.0 / 100.0 | 0.0 / 4,538.6 | 0.000 / 10.00 |
| | S2T Fixed $K=8$ (3b, $\tau = 0.55$ / $0.30$) | 92.00 / 92.40 | 18.91 / 25.34 | 141.1 / 190.3 | 0.459 / 0.617 |
| | Direct-VoI Ablation ($\lambda = 0.0005$ / $0.00015$) | 90.00 / 92.00 | 16.29 / 26.78 | 111.4 / 188.4 | 0.381 / 0.630 |
| | **Ours: Factorized PIT ($\lambda = 0.0032$ / $0.0012$)** | **90.20 / 93.00** | **16.47 / 28.53** | **68.5 / 118.9** | **0.294 / 0.509** |

- **Iso-Accuracy Downlink Compression:** Compared with S2T Fixed $K=8$, Factorized PIT reduces downlink bits by **41.6%** on GSM8K at 85% accuracy (`100.9` vs. `172.7` bits; **$50.8\times$** fewer bits than Cloud 7B), **44.0%** on MATH-500 OOD at 60%, **26.8%** on HumanEval OOD at 72% (reaching **98.5%** of standalone 7B Pass@1 with **$44.8\times$** fewer downlink bits), and **46.4%** relative to Direct-VoI on Qwen2.5-1.5B + 32B at 92% (`100.9` vs. `188.4` bits).
- **Online Primal–Dual Tracking:** Under strictly sequential single-query streams ($B=1$), Algorithm 1 tracks stationary budgets within **0.00%–0.24%** error, clamps abrupt IoT budget throttling ($\bar{B}_t: 0.35 \to 0.15 \to 0.35$) to mean cost **0.151** (vs. **2.4×** budget violation for fixed $\lambda$), and keeps cross-domain drift (GSM8K $\to$ MATH-500 $\to$ GSM8K) within **3.7%** across every segment.
- **Edge Deployment & Replica Consistency:** `104.8K` parameters (`0.20 MB` FP16, `0.343 ms` on 1 CPU core; `0.64%` amortized overhead over SLM decoding) and **100.0%** bit-exact top-$K$ agreement under matched BF16 edge–cloud replicas (`96.55%` at $K=2$ even under cross-precision BF16 vs. FP16 mismatch).

---

## Repository Structure

```text
Pragmatic-VoI-SLM-LLM/
├── README.md                          # Project overview, 22-dim features, hyperparameters & reproduction guide
├── LICENSE                            # MIT License
├── requirements.txt                   # Python dependencies
├── pyproject.toml                     # Editable package metadata (pit_collab)
├── assets/
│   └── architecture.png               # System architecture overview (Fig. 1)
├── src/pit_collab/
│   ├── __init__.py
│   ├── common_utils.py                # 22-dim feature extractor, PenultimateHook, SIT utils, GSM8K & MATH-500 graders
│   ├── router.py                      # FactorizedPITRouter, DirectVoIRouter, O(1) dynamic-bit rule (Eq. 13)
│   ├── collab_engine.py               # Unified batched collaborative decoder & sequential Algorithm 1 dual controller
│   └── humaneval_utils.py             # HumanEval prompt formatting & isolated subprocess Pass@1 verifier
├── scripts/
│   ├── 01_collect_data.py             # Stage 1: Mixed-trajectory counterfactual VoI labeling (GSM8K train split)
│   ├── 02_train_router.py             # Stage 2: Factorized PIT & Direct-VoI router training + val calibration
│   ├── 03_eval_gsm8k.py               # Stage 3a: GSM8K (1,319) Pareto, SIT-Emb/JSD, Trained-OpenVocab & c_bit sweep
│   ├── 04_eval_online_dual.py         # Stage 3b: Algorithm 1 online primal-dual streams (stationary / throttle / drift)
│   ├── 05_eval_ood.py                 # Stage 3c: Zero-retraining OOD evaluation (MATH-500 & HumanEval)
│   ├── 06_eval_scale_32b.py           # Stage 3d: Cross-scale evaluation (Qwen2.5-1.5B + 32B, GSM8K N=500)
│   ├── 07_profile_edge.py             # Stage 3e: CPU/GPU latency, query cascade, ECE diagnostics & replica audit
│   ├── 08_reproduce_figures.py        # Stage 4: 147-config integrity verifier, McNemar tests & IEEE figure generator
│   └── run_all.sh                     # End-to-end reproduction shell driver
├── checkpoints/
│   ├── pit_0.5b_7b/                   # Pre-trained 105K FactorizedPITRouter & DirectVoIRouter + train_report.json
│   └── pit_1.5b_32b/                  # Pre-trained 169K FactorizedPITRouter & DirectVoIRouter + train_report.json
└── results/
    ├── iotj_master_summary.json       # Verified master summary across all 147 configs & 127,684 runs
    └── tables/                        # 16 structured CSV tables (01_...csv to 16_...csv)
```

---

## Installation

```bash
git clone https://github.com/TREEcropland/Pragmatic-VoI-SLM-LLM.git
cd Pragmatic-VoI-SLM-LLM
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Optional: install pit_collab in editable mode
pip install -e .
```

> **Tested Environment:** Python 3.10.12, PyTorch 2.11.0+cu128, Transformers 5.20.2, Datasets 5.2.0, SymPy 1.14.0, Matplotlib 3.10.9 on NVIDIA A100-80GB GPUs. For figure/table verification only (`--from-summary` or raw JSONL audit), only `numpy` and `matplotlib` on CPU are needed.

---

## Quickstart: Instant Verification Without GPUs

### Option A — Re-plot Publication Figures in ~3 Seconds (Offline Summary Mode)

All aggregated metrics, trajectories, and significance tests are committed under [`results/`](results/). Regenerate IEEE-formatted vector PDF and 300-DPI PNG figures directly on CPU:

```bash
python scripts/08_reproduce_figures.py \
    --from-summary results/iotj_master_summary.json \
    --out-dir outputs/figures
```

### Option B — Full 147-Configuration Raw-JSONL Integrity Audit (127,684 Per-Query Records)

All 147 per-query `.jsonl` evaluation logs and diagnostic JSON files (~40 MB uncompressed, ~5 MB compressed) are published in **GitHub Release `v1.0.0`** (`raw_clean_link_evals_147configs.tar.gz`) to keep the git history lightweight:

```bash
mkdir -p outputs
# Download raw_clean_link_evals_147configs.tar.gz from Release v1.0.0 (or via gh release download v1.0.0)
tar -xzf raw_clean_link_evals_147configs.tar.gz -C outputs

# Verify all 147 configs (zero missing/duplicate queries), recompute all 18 paired McNemar tests, and plot figures
python scripts/08_reproduce_figures.py --root outputs --out-dir outputs/figures
```

---

## Full GPU Reproduction Pipeline

Models (`Qwen/Qwen2.5-0.5B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`, `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-32B-Instruct`) and benchmarks (`openai/gsm8k`, `HuggingFaceH4/MATH-500`, `openai/openai_humaneval`) are loaded automatically via HuggingFace Hub (or point `--slm_model` / `--llm_model` to local directories). Every evaluation script supports resumable JSONL appending and multi-GPU sharding via `--worker_id` and `--num_workers`.

### 1. Using Pre-Trained Routers (Skip Straight to Stage 3 Evaluation)

Pre-trained routers are provided in `checkpoints/pit_0.5b_7b/` and `checkpoints/pit_1.5b_32b/`.

```bash
# Stage 3a: Full GSM8K test (N=1,319, 66 configs: main Pareto + weight sweep + SIT-JSD)
python scripts/03_eval_gsm8k.py --mode all_fast
python scripts/03_eval_gsm8k.py --mode sit_jsd --worker_id 0 --num_workers 1
python scripts/03_eval_gsm8k.py --mode merge_sit_jsd --num_workers 1

# Stage 3b: Algorithm 1 strictly sequential single-query online primal-dual control (8 streams)
python scripts/04_eval_online_dual.py

# Stage 3c: Zero-retraining OOD transfer (MATH-500: 24 configs; HumanEval: 19 configs)
python scripts/05_eval_ood.py --benchmark math500
python scripts/05_eval_ood.py --benchmark humaneval

# Stage 3d: Cross-scale validation on Qwen2.5-1.5B + 32B (GSM8K N=500, 30 configs; requires 80 GB VRAM)
python scripts/06_eval_scale_32b.py

# Stage 3e: Edge latency profiling, Query-Level Cascade, calibration diagnostics & replica audit
python scripts/07_profile_edge.py

# Stage 4: Integrity audit, McNemar tests & IEEE publication figures
python scripts/08_reproduce_figures.py --root outputs --out-dir outputs/figures
```

> **Multi-GPU Parallelism Example:** To split Stage 3a across 3 GPUs (e.g., 3 workers), launch `CUDA_VISIBLE_DEVICES=g python scripts/03_eval_gsm8k.py --mode all_fast --worker_id g --num_workers 3` for `g in 0 1 2`.

### 2. Re-Collecting Data & Re-Training Routers from Scratch (Stages 1 & 2)

```bash
# Primary scale (Qwen2.5-0.5B + 7B, isolated 1,800-question GSM8K train split)
python scripts/01_collect_data.py \
    --slm_model Qwen/Qwen2.5-0.5B-Instruct \
    --llm_model Qwen/Qwen2.5-7B-Instruct \
    --out_dir outputs/pit_train_1800_0.5b_7b \
    --num_samples 1800 --seed 123

python scripts/02_train_router.py \
    --data_dir outputs/pit_train_1800_0.5b_7b \
    --out_dir checkpoints/pit_0.5b_7b \
    --epochs 45 --seed 42

# Cross-scale (Qwen2.5-1.5B + 32B, isolated 600-question GSM8K train split)
python scripts/01_collect_data.py \
    --slm_model Qwen/Qwen2.5-1.5B-Instruct \
    --llm_model Qwen/Qwen2.5-32B-Instruct \
    --out_dir outputs/pit_train_600_1.5b_32b \
    --num_samples 600 --seed 123

python scripts/02_train_router.py \
    --data_dir outputs/pit_train_600_1.5b_32b \
    --out_dir checkpoints/pit_1.5b_32b \
    --epochs 45 --seed 42
```

---

## 22-Dimensional Local Summary Feature List ($\mathbf{s}_t$)

At each generation step $t$, the causal local state $\mathbf{z}_t = (\mathbf{h}_t, \mathbf{s}_t)$ pairs the $\ell_2$-normalized penultimate hidden state $\mathbf{h}_t \in \mathbb{R}^{d_h}$ (from `slm.model.layers[-2]`, zero extra forward passes) with a $z$-score standardized $22$-dimensional summary vector $\mathbf{s}_t \in \mathbb{R}^{22}$ extracted in [`src/pit_collab/common_utils.py`](src/pit_collab/common_utils.py) (`TokenFlagTable.extract_local_stats`):

| Index | Feature Name | Category | Exact Mathematical / Operational Definition |
| :---: | :--- | :--- | :--- |
| 1 | `h_full` | Predictive Entropy | Full-vocabulary Shannon entropy $H_t = -\sum_{w \in \mathcal{V}} p_t(w)\log p_t(w)$ (nats) |
| 2 | `h_top8` | Predictive Entropy | Renormalized Shannon entropy over top-8 probabilities $\tilde{p}_i = p_{(i)} / \sum_{j=1}^8 p_{(j)}$ |
| 3 | `p0` | Top-$K$ Probabilities | SLM top-1 probability $p_{(1)}$ |
| 4 | `p1` | Top-$K$ Probabilities | SLM top-2 probability $p_{(2)}$ |
| 5 | `p2` | Top-$K$ Probabilities | SLM top-3 probability $p_{(3)}$ |
| 6 | `p3` | Top-$K$ Probabilities | SLM top-4 probability $p_{(4)}$ |
| 7 | `p7` | Top-$K$ Probabilities | SLM top-8 probability $p_{(8)}$ |
| 8 | `cum2` | Cumulative Mass | Top-2 cumulative probability mass $\sum_{i=1}^{2} p_{(i)}$ |
| 9 | `cum4` | Cumulative Mass | Top-4 cumulative probability mass $\sum_{i=1}^{4} p_{(i)}$ |
| 10 | `cum8` | Cumulative Mass | Top-8 cumulative probability mass $\sum_{i=1}^{8} p_{(i)}$ |
| 11 | `margin_12` | Margins & Ratios | Top-1 vs. top-2 probability gap $p_{(1)} - p_{(2)}$ |
| 12 | `ratio_12` | Margins & Ratios | Runner-up probability ratio $p_{(2)} / (p_{(1)} + 10^{-6})$ |
| 13 | `margin_24` | Margins & Ratios | Rank 3–4 incremental probability mass $\text{cum}_4 - \text{cum}_2$ |
| 14 | `margin_48` | Margins & Ratios | Rank 5–8 incremental probability mass $\text{cum}_8 - \text{cum}_4$ |
| 15 | `pos_norm` | Decoding Position | Clipped relative token index $\min(1.0,\, t / T_{\max})$ |
| 16 | `is_dig1` | Lexical Indicators | Binary indicator: top-1 token contains a numeric digit `[0-9]` |
| 17 | `is_op1` | Lexical Indicators | Binary indicator: top-1 token contains a math/logic operator `[+\-*/=<>%^$]` |
| 18 | `is_prot1` | Lexical Indicators | Binary indicator: top-1 token is protected (digit, math/punctuation symbol, or logical/arithmetic keyword such as `not`, `less`, `half`, `divide`) |
| 19 | `dig_in2` | Candidate-Pool Flags | Binary indicator: any token in $\mathcal{C}_{t,2}$ contains a digit |
| 20 | `dig_in4` | Candidate-Pool Flags | Binary indicator: any token in $\mathcal{C}_{t,4}$ contains a digit |
| 21 | `dig_in8` | Candidate-Pool Flags | Binary indicator: any token in $\mathcal{C}_{t,8}$ contains a digit |
| 22 | `op_in4` | Candidate-Pool Flags | Binary indicator: any token in $\mathcal{C}_{t,4}$ contains a math/logic operator |

---

## Router Architecture & Hyperparameters

All hyperparameters are defined explicitly in [`src/pit_collab/router.py`](src/pit_collab/router.py) and [`scripts/02_train_router.py`](scripts/02_train_router.py) (reproducible with `seed=123` for Stage 1 collection and `seed=42` for Stage 2 training and Stage 3 evaluation):

| Component | Setting | Value |
| :--- | :--- | :--- |
| **Input Representation** | Penultimate hidden dim $d_h$ / Summary dim $d_s$ | $d_h = 896$ (0.5B) or $1{,}536$ (1.5B); $d_s = 22$ ($z$-normalized on train split) |
| **Call-Value Branch ($\widehat{V}_t$)** | Encoders & fusion trunk | `v_h`: `LN(d_h) → Drop(0.30) → Linear(d_h, 64) → GELU → Drop(0.24)`; `v_s`: `Linear(22, 64) → GELU`; `v_trunk`: `Linear(128, 64) → GELU → Drop(0.24)`; 4 linear scalar heads (`res8`, `harm8`, `dis8`, `softplus(adv8)`) |
| **Coverage Branch ($\widehat{q}_{t,2}, \widehat{q}_{t,4}$)** | Encoders & monotonic heads | `q_h`: `LN(d_h) → Drop(0.30) → Linear(d_h, 32) → GELU`; `q_s`: `Linear(22, 48) → GELU`; `q_trunk`: `Linear(80, 48) → GELU → Drop(0.20)`; sigmoid heads $\widehat{q}_{t,4}$ and $\widehat{q}_{t,2\mid 4}$ with $\widehat{q}_{t,2} = \widehat{q}_{t,4}\,\widehat{q}_{t,2\mid 4}$ |
| **Total Router Footprint** | Parameters / MACs / FP16 memory | **104,774** params / **100,864** MACs / **0.20 MB** (0.5B); **168,774** params / **162,304** MACs / **0.32 MB** (1.5B) |
| **Direct-VoI Ablation** | Unfactorized multi-$K$ MLP | `hid=80`, `dropout=0.30`, independent 3-output `res` and `harm` heads for $K \in \{2,4,8\}$ (`88,758` params for 0.5B; `141,238` params for 1.5B) |
| **Offline Data Collection** | Split, trajectory mix & fork sampling | Isolated GSM8K train split ($1{,}800$ qs for 0.5B+7B; $600$ qs for 1.5B+32B), 50% standalone SLM + 50% collaborative ($\tau = 0.85$), $h \ge 0.25$, top-12 highest-entropy + up to 4 random forks/query |
| **Train / Val Split** | Question-disjoint partition | 85% train / 15% validation at the question level (zero test-set overlap) |
| **Optimization** | Optimizer, schedule, epochs, clipping | `AdamW` (`weight_decay=2e-2`), `CosineAnnealingLR` (`45` epochs), gradient norm clip `1.0`, best validation loss checkpointing |
| **Learning Rate & Batch Size** | Branch A ($\widehat{V}_t$) / Branch B ($\widehat{q}_{t,K}$) | Branch A: `lr=1e-3`, `batch_size=256`; Branch B: `lr=1.5e-3`, `batch_size=128` (cloud-divergent steps only) |
| **Loss Weights (Branch A)** | Main + auxiliary objectives | $\mathcal{L}_{\mathrm{BCE}}(\text{res}_8) + \mathcal{L}_{\mathrm{BCE}}(\text{harm}_8) + 0.35\,\mathcal{L}_{\mathrm{BCE}}(\text{dis}_8) + 0.25\,\mathcal{L}_{\mathrm{SmoothL1}}(\widehat{a}_8, \log(1 + a_8))$ |
| **Val Advantage Calibration** | $\beta_{\mathrm{adv}}$ grid search (val-only) | Grid $\{0, 0.002, 0.005, 0.008, 0.012, 0.020\}$; selected $\beta_{\mathrm{adv}} = 0.020$ (0.5B+7B, val AUROC: `res8=0.712`, `q4=0.804`, `q2=0.743`) and $\beta_{\mathrm{adv}} = 0.012$ (1.5B+32B, val AUROC: `res8=0.732`, `q4=0.783`, `q2=0.725`) |
| **Online Control Defaults** | Pre-gate, cost weights, dual step size | $h_{\min} = 0.20$, $c_{\mathrm{call}} = 1.0$, $c_{\mathrm{bit}} = 0.50$, stationary $\eta = 5 \times 10^{-5}$ (non-stationary throttling $\eta = 1.2 \times 10^{-4}$, drift $\eta = 8 \times 10^{-5}$), deterministic greedy decoding |

---

## Curated Result Tables (`results/tables/`)

Every figure and table in the manuscript can also be inspected directly from the 16 flat CSV tables under [`results/tables/`](results/tables/):

| File | Contents |
| :--- | :--- |
| `01_diagnostics_gain_breakdown.csv` | Single-step task gain $\Delta_t(8) \in \{+1, 0, -1\}$ breakdown (11,151 divergent & 28,798 total forks) |
| `02_diagnostics_coverage_calibration.csv` | 8-bin held-out validation reliability curves & ECE for $\widehat{q}_{t,4}$ (0.0181) and $\widehat{q}_{t,2}$ (0.0218) |
| `03_gsm8k_1319_pareto_all_methods.csv` | All 12 methods / 56 operating points on full GSM8K ($N=1{,}319$) |
| `04_gsm8k_1319_query_cascade.csv` | Query-Level Cascade (Entropy & PIT) Pareto curves on GSM8K |
| `05_online_dual_summary.csv` | Summary metrics across all 8 sequential single-query Algorithm 1 runs |
| `06_online_dual_static_trajectories.csv` | 1,319-query per-step cost & $\lambda_t$ trajectories for stationary budgets and $\eta$ sweep |
| `07_online_dual_throttle_trajectory.csv` | 1,319-query abrupt IoT budget-throttling trajectory ($\bar{B}_t: 0.35 \to 0.15 \to 0.35$) |
| `08_online_dual_domain_drift_trajectory.csv` | 1,300-query cross-domain drift trajectory (GSM8K $\to$ MATH-500 $\to$ GSM8K) |
| `09_cost_weight_sensitivity.csv` | Cost-weight ratio $c_{\mathrm{bit}}/c_{\mathrm{call}} \in \{0, 0.25, 0.5, 1, 2\}$ sweep (high & mid regimes) |
| `10_ood_math500_500_all_methods.csv` | Zero-retraining MATH-500 OOD ($N=500$, 24 configs) |
| `11_ood_humaneval_164_all_methods.csv` | Zero-retraining HumanEval OOD ($N=164$, 19 configs) |
| `12_cross_scale_1.5b_32b_gsm8k_500_all_methods.csv` | Cross-scale Qwen2.5-1.5B + 32B on GSM8K ($N=500$, 30 configs) |
| `13_iso_accuracy_bit_savings.csv` | Piecewise-linear iso-accuracy downlink bit budgets & compression ratios |
| `14_e2e_wallclock_latency.csv` | End-to-end single-query latency across 20 / 50 / 100 ms network RTTs |
| `15_mcnemar_significance_tests.csv` | All 18 paired two-sided McNemar statistical significance tests |
| `16_replica_consistency.csv` | Cloud-mirrored SLM replica top-$K$ consistency (BF16 vs. BF16 & BF16 vs. FP16) |

---

## Citation

If you find this code or our pragmatic VoI collaborative decoding framework useful in your research, please cite:

```bibtex
@article{tian2026pragmatic,
  author  = {Tian, Jijia and Jia, Mu and Chen, Junting and Kam, Pooi-Yuen},
  title   = {Pragmatic Value-of-Information Control for Token-Level Small--Large Language Model Collaboration},
  journal = {IEEE Internet of Things Journal},
  year    = {2026},
  note    = {Submitted / Preprint}
}
```

## License

This project is released under the [MIT License](LICENSE). Base language models ([Qwen2.5](https://huggingface.co/Qwen)) and evaluation benchmarks ([GSM8K](https://huggingface.co/datasets/openai/gsm8k), [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval)) remain subject to their respective licenses.
