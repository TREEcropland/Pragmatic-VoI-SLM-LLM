#!/usr/bin/env python3
"""Stage 3b: Strictly sequential single-query Online Primal-Dual Budget Control (Algorithm 1).

Evaluates 8 sequential streams (batch size = 1) validating Proposition 1:
  - Stationary GSM8K (N=1,319): B_bar in {0.12, 0.25, 0.40} and step-size sweep eta in {1e-5, 5e-5, 2e-4}
  - Abrupt IoT budget throttling on GSM8K (N=1,319): B_bar_t = 0.35 -> 0.15 -> 0.35 at queries 440, 880
  - Cross-domain drift (N=1,300): GSM8K (400) -> MATH-500 (500) -> GSM8K (400) at constant B_bar = 0.25
    comparing online dual control against offline fixed-lambda calibration.
"""

import argparse
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from pit_collab import collab_engine as ce
from pit_collab import common_utils as cu
from pit_collab.router import load_factorized_router

STREAMS = [
    # (tag, stream_type, target_b, eta, lam_init, fixed_lam, budget_schedule)
    ("clean_dual_gsm8k_b012",          "gsm8k_1319",  0.12, 5e-5,   0.0050, False, None),
    ("clean_dual_gsm8k_b025",          "gsm8k_1319",  0.25, 5e-5,   0.0025, False, None),
    ("clean_dual_gsm8k_b040",          "gsm8k_1319",  0.40, 5e-5,   0.0010, False, None),
    ("clean_dual_gsm8k_b025_eta1e5",   "gsm8k_1319",  0.25, 1e-5,   0.0025, False, None),
    ("clean_dual_gsm8k_b025_eta2e4",   "gsm8k_1319",  0.25, 2e-4,   0.0025, False, None),
    ("clean_dual_throttle_online",     "gsm8k_1319",  0.35, 1.2e-4, 0.0014, False, [(0, 0.35), (440, 0.15), (880, 0.35)]),
    ("clean_dual_domain_drift_online", "domain_1300", 0.25, 8e-5,   0.0025, False, None),
    ("clean_dual_domain_drift_fixed",  "domain_1300", 0.25, 0.0,    0.0025, True,  None),
]


def main():
    p = argparse.ArgumentParser(description="Stage 3b: Sequential online primal-dual budget control (Algorithm 1).")
    p.add_argument("--slm_model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--llm_model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--ckpt_path", default="checkpoints/pit_0.5b_7b/factorized_pit_router.pt")
    p.add_argument("--out_dir", default="outputs/online_dual_0.5b_7b")
    p.add_argument("--worker_id", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    my_streams = [s for i, s in enumerate(STREAMS) if i % args.num_workers == args.worker_id]
    if not my_streams:
        return

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    router, s_mean_t, s_std_t, meta = load_factorized_router(args.ckpt_path, device)

    tok = AutoTokenizer.from_pretrained(args.slm_model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    slm = AutoModelForCausalLM.from_pretrained(args.slm_model, device_map={"": 0}, dtype=torch.bfloat16).eval()
    llm = AutoModelForCausalLM.from_pretrained(args.llm_model, device_map={"": 0}, dtype=torch.bfloat16).eval()
    common_vocab = min(slm.config.vocab_size, llm.config.vocab_size, len(tok))
    flag_tbl = cu.TokenFlagTable(tok, common_vocab)
    hook = cu.PenultimateHook(slm)

    ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
    g_idxs = list(range(len(ds_gsm)))
    random.Random(args.seed).shuffle(g_idxs)
    gsm_items = [
        {"idx": qi, "ds_type": "gsm8k", "max_new": 512, "question": ds_gsm[qi]["question"], "answer": ds_gsm[qi]["answer"]}
        for qi in g_idxs
    ]

    ds_math = load_dataset("HuggingFaceH4/MATH-500", split="test")
    m_idxs = list(range(len(ds_math)))
    random.Random(args.seed).shuffle(m_idxs)
    math_items = [
        {"idx": 10000 + mi, "ds_type": "math", "max_new": 1024, "question": ds_math[mi]["problem"], "answer": ds_math[mi]["answer"]}
        for mi in m_idxs
    ]
    domain_items = gsm_items[:400] + math_items[:500] + gsm_items[400:800]

    for tag, stype, target_b, eta, lam_init, fixed_lam, b_sched in my_streams:
        items = gsm_items if stype == "gsm8k_1319" else domain_items
        fp = os.path.join(args.out_dir, f"{tag}.jsonl")
        ce.run_online_dual_stream(
            tag, items, slm, llm, tok, common_vocab, flag_tbl, hook, device,
            router, s_mean_t, s_std_t,
            target_b=target_b, eta=eta, lam_init=lam_init,
            fixed_lam=fixed_lam, budget_schedule=b_sched,
            beta_adv=meta["beta_adv"], c_call=meta["c_call"], c_bit=meta["c_bit"],
            out_fp=fp,
        )
    hook.remove()


if __name__ == "__main__":
    main()
