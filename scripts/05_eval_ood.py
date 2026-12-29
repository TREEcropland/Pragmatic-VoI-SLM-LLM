#!/usr/bin/env python3
"""Stage 3c: Zero-retraining Out-of-Distribution (OOD) evaluation on MATH-500 and HumanEval.

Deploys the exact GSM8K-trained 105K-parameter FactorizedPITRouter (Qwen2.5-0.5B + 7B)
with zero target-domain retraining onto:
  - MATH-500 (500 competition mathematics problems, 24 clean-link configurations)
  - HumanEval (164 Python code-generation tasks, 19 clean-link configurations)
"""

import argparse
import json
import os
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
from pit_collab import humaneval_utils as hu
from pit_collab.router import load_factorized_router


def build_math500_configs():
    """Exact 24 clean-link configurations on MATH-500 (N=500)."""
    cfgs = [
        ("slm_only", "slm_only", 0.0),
        ("llm_only", "llm_only", 1.0),
    ]
    for tau in (1.20, 0.85, 0.55, 0.30):
        cfgs.append((f"s2t_fixed8_{tau:.2f}", "s2t_fixed8", tau))
        cfgs.append((f"sit_emb_dynk_{tau:.2f}", "sit_emb_dynk", tau))
    for lam in (0.0040, 0.0015):
        cfgs.append((f"trained_openvocab_{lam:.5f}", "trained_openvocab", lam))
    for lam in (0.0125, 0.0075, 0.0040, 0.0015, 0.0005):
        cfgs.append((f"trained_s2t_{lam:.5f}", "trained_s2t_fixed8", lam))
    for lam in (0.0165, 0.0110, 0.0065, 0.0035, 0.0012, 0.0005, 0.0002):
        cfgs.append((f"ours_pit_{lam:.5f}", "ours_pit_dynk", lam))
    return cfgs


def build_humaneval_configs():
    """Exact 19 clean-link configurations on HumanEval (N=164)."""
    cfgs = [
        ("slm_only", "slm_only", 0.0),
        ("llm_only", "llm_only", 1.0),
    ]
    for tau in (1.20, 0.85, 0.55, 0.30):
        cfgs.append((f"s2t_fixed8_{tau:.2f}", "s2t_fixed8", tau))
        cfgs.append((f"sit_emb_dynk_{tau:.2f}", "sit_emb_dynk", tau))
    for lam in (0.0085, 0.0040, 0.0015, 0.0005):
        cfgs.append((f"trained_s2t_{lam:.5f}", "trained_s2t_fixed8", lam))
    for lam in (0.0090, 0.0045, 0.0020, 0.0008, 0.0002):
        cfgs.append((f"ours_pit_{lam:.5f}", "ours_pit_dynk", lam))
    return cfgs


def main():
    p = argparse.ArgumentParser(description="Stage 3c: Zero-retraining OOD evaluation (MATH-500 / HumanEval).")
    p.add_argument("--benchmark", required=True, choices=["math500", "humaneval"])
    p.add_argument("--slm_model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--llm_model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--ckpt_path", default="checkpoints/pit_0.5b_7b/factorized_pit_router.pt")
    p.add_argument("--out_dir", default=None, help="Defaults to outputs/math500_500_0.5b_7b or outputs/humaneval_164_0.5b_7b.")
    p.add_argument("--humaneval_path", default=None, help="Optional local HumanEval.jsonl (otherwise downloads from HuggingFace).")
    p.add_argument("--batch_size", type=int, default=24)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--worker_id", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=1)
    args = p.parse_args()

    if args.benchmark == "math500":
        out_dir = args.out_dir or "outputs/math500_500_0.5b_7b"
        cfgs = build_math500_configs()
        dataset_type, max_new_tokens = "math", 1024
    else:
        out_dir = args.out_dir or "outputs/humaneval_164_0.5b_7b"
        cfgs = build_humaneval_configs()
        dataset_type, max_new_tokens = "humaneval", 512

    os.makedirs(out_dir, exist_ok=True)
    my_cfgs = [c for i, c in enumerate(cfgs) if i % args.num_workers == args.worker_id]
    if not my_cfgs:
        return

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    router, s_mean_t, s_std_t, meta = load_factorized_router(args.ckpt_path, device)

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

    if args.benchmark == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        all_items = [{"idx": i, "question": ds[i]["problem"], "answer": ds[i]["answer"]} for i in range(len(ds))]
    else:
        all_items = hu.load_humaneval_items(args.humaneval_path)

    for tag, method, param in my_cfgs:
        fp = os.path.join(out_dir, f"{tag}.jsonl")
        done = {json.loads(l)["idx"] for l in open(fp, encoding="utf-8") if l.strip()} if os.path.exists(fp) else set()
        todo = [it for it in all_items if it["idx"] not in done]
        t0 = time.time()
        print(f"[W{args.worker_id}] {args.benchmark}/{tag} (done={len(done)}, todo={len(todo)})...", flush=True)
        if todo:
            if method in ("slm_only", "llm_only"):
                mdl = slm if method == "slm_only" else llm
                bs = args.batch_size * 2 if method == "slm_only" else args.batch_size
                recs = ce.run_static_batched(todo, mdl, tok, common_vocab, device, method, dataset_type, max_new_tokens, bs)
                with open(fp, "a", encoding="utf-8") as fout:
                    for r in recs:
                        fout.write(json.dumps(r) + "\n")
            else:
                ce.run_collab_batched(
                    todo, method, param,
                    slm, llm, tok, common_vocab, flag_tbl, hook, device,
                    router=router, s_mean_t=s_mean_t, s_std_t=s_std_t,
                    emb_w=emb_w, sit_tbl=sit_tbl, beta_adv=meta["beta_adv"],
                    c_call=meta["c_call"], c_bit=meta["c_bit"],
                    dataset_type=dataset_type, max_new_tokens=max_new_tokens,
                    batch_size=args.batch_size, seed=args.seed, out_fp=fp,
                )
        rs = [json.loads(l) for l in open(fp, encoding="utf-8") if l.strip()]
        print(
            f"[W{args.worker_id}] DONE {args.benchmark}/{tag} in {time.time() - t0:.1f}s -> "
            f"N={len(rs)}, Acc={np.mean([r['ok'] for r in rs]) * 100:.2f}%, "
            f"CR={np.mean([r['call_rate'] for r in rs]) * 100:.2f}%, Down={np.mean([r['down_bits'] for r in rs]):.1f}b",
            flush=True,
        )

    hook.remove()


if __name__ == "__main__":
    main()
