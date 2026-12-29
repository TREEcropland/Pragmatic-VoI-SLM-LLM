#!/usr/bin/env python3
"""Stage 3d: Cross-scale validation on Qwen2.5-1.5B-Instruct + Qwen2.5-32B-Instruct (GSM8K N=500).

Evaluates all 30 clean-link configurations across standalone bounds, S2T Fixed K=8,
SIT-Emb + Dyn-K, Trained-OpenVocab (18b), Direct-VoI ablation (7 points),
Trained-S2T Fixed K=8 (c_bit=0), and Factorized PIT (7 points).
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from pit_collab import collab_engine as ce
from pit_collab import common_utils as cu
from pit_collab.router import load_direct_router, load_factorized_router


def build_scale32b_configs():
    """Exact 30 clean-link configurations for Qwen2.5-1.5B + 32B (GSM8K test, N=500)."""
    cfgs = [
        ("slm_only", "slm_only", 0.0),
        ("llm_only", "llm_only", 1.0),
    ]
    for tau in (1.20, 0.85, 0.55, 0.30):
        cfgs.append((f"s2t_fixed8_{tau:.2f}", "s2t_fixed8", tau))
        cfgs.append((f"sit_emb_dynk_{tau:.2f}", "sit_emb_dynk", tau))
    for lam in (0.0045, 0.0018):
        cfgs.append((f"trained_openvocab_{lam:.5f}", "trained_openvocab", lam))
    for lam in (0.0110, 0.0065, 0.0035, 0.0015, 0.0005, 0.00015, 0.00001):
        cfgs.append((f"direct_voi_{lam:.5f}", "direct_voi_dynk", lam))
    for lam in (0.0110, 0.0075, 0.0045, 0.0018):
        cfgs.append((f"trained_s2t_{lam:.5f}", "trained_s2t_fixed8", lam))
    for lam in (0.0145, 0.0110, 0.0080, 0.0055, 0.0032, 0.0012, 0.0004):
        cfgs.append((f"ours_pit_{lam:.5f}", "ours_pit_dynk", lam))
    return cfgs


def main():
    p = argparse.ArgumentParser(description="Stage 3d: Cross-scale evaluation (Qwen2.5-1.5B + 32B, 30 configs).")
    p.add_argument("--slm_model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--llm_model", default="Qwen/Qwen2.5-32B-Instruct")
    p.add_argument("--ckpt_path", default="checkpoints/pit_1.5b_32b/factorized_pit_router.pt")
    p.add_argument("--direct_ckpt_path", default="checkpoints/pit_1.5b_32b/direct_voi_router.pt")
    p.add_argument("--out_dir", default="outputs/scale_gsm8k_500_1.5b_32b")
    p.add_argument("--num_samples", type=int, default=500)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--worker_id", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=1)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    cfgs = build_scale32b_configs()
    my_cfgs = [c for i, c in enumerate(cfgs) if i % args.num_workers == args.worker_id]
    if not my_cfgs:
        return

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    router, s_mean_t, s_std_t, meta = load_factorized_router(args.ckpt_path, device)
    direct_router = None
    if os.path.exists(args.direct_ckpt_path):
        direct_router, _, _ = load_direct_router(args.direct_ckpt_path, device)

    tok = AutoTokenizer.from_pretrained(args.slm_model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    slm = AutoModelForCausalLM.from_pretrained(args.slm_model, device_map={"": 0}, dtype=torch.bfloat16).eval()
    llm = AutoModelForCausalLM.from_pretrained(args.llm_model, device_map={"": 0}, dtype=torch.bfloat16).eval()
    common_vocab = min(slm.config.vocab_size, llm.config.vocab_size, len(tok))
    emb_w = F.normalize(slm.get_input_embeddings().weight[:common_vocab].float(), dim=-1)
    flag_tbl = cu.TokenFlagTable(tok, common_vocab)
    sit_tbl = cu.SITTokenTable(tok, common_vocab)
    hook = cu.PenultimateHook(slm)

    ds = load_dataset("openai/gsm8k", "main", split="test")
    indices = list(range(len(ds)))
    random.Random(args.seed).shuffle(indices)
    all_items = [
        {"idx": qi, "question": ds[qi]["question"], "answer": ds[qi]["answer"]}
        for qi in indices[: args.num_samples]
    ]

    for tag, method, param in my_cfgs:
        fp = os.path.join(args.out_dir, f"{tag}.jsonl")
        done = {json.loads(l)["idx"] for l in open(fp, encoding="utf-8") if l.strip()} if os.path.exists(fp) else set()
        todo = [it for it in all_items if it["idx"] not in done]
        t0 = time.time()
        print(f"[W{args.worker_id}] 1.5B+32B {tag} (done={len(done)}, todo={len(todo)})...", flush=True)
        if todo:
            if method in ("slm_only", "llm_only"):
                mdl = slm if method == "slm_only" else llm
                bs = args.batch_size * 2 if method == "slm_only" else args.batch_size
                recs = ce.run_static_batched(todo, mdl, tok, common_vocab, device, method, "gsm8k", 512, bs)
                with open(fp, "a", encoding="utf-8") as fout:
                    for r in recs:
                        fout.write(json.dumps(r) + "\n")
            else:
                ce.run_collab_batched(
                    todo, method, param,
                    slm, llm, tok, common_vocab, flag_tbl, hook, device,
                    router=router, direct_router=direct_router,
                    s_mean_t=s_mean_t, s_std_t=s_std_t,
                    emb_w=emb_w, sit_tbl=sit_tbl, beta_adv=meta["beta_adv"],
                    c_call=meta["c_call"], c_bit=meta["c_bit"],
                    dataset_type="gsm8k", max_new_tokens=512,
                    batch_size=args.batch_size, seed=args.seed, out_fp=fp,
                )
        rs = [json.loads(l) for l in open(fp, encoding="utf-8") if l.strip()]
        print(
            f"[W{args.worker_id}] DONE 1.5B+32B {tag} in {time.time() - t0:.1f}s -> "
            f"N={len(rs)}, Acc={np.mean([r['ok'] for r in rs]) * 100:.2f}%, "
            f"CR={np.mean([r['call_rate'] for r in rs]) * 100:.2f}%, Down={np.mean([r['down_bits'] for r in rs]):.1f}b",
            flush=True,
        )

    hook.remove()


if __name__ == "__main__":
    main()
