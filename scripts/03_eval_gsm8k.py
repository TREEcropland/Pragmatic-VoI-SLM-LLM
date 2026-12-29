#!/usr/bin/env python3
"""Stage 3a: Full GSM8K test evaluation (N=1,319, Qwen2.5-0.5B + 7B) — 66 clean-link configurations.

Modes (--mode):
  - main          : 51 configs (Bounds, Random CIT, Entropy Takeover, S2T Fixed K=8, Raw-DynK,
                    SIT-Emb, Trained-OpenVocab, Trained-S2T, Direct-VoI, Factorized PIT)
  - weight_sweep  : 10 configs sweeping c_bit/c_call in {0.00, 0.25, 0.50, 1.00, 2.00} (high & mid)
  - sit_jsd       : 5 Level-B SIT-JSD configs (question-sharded across workers)
  - merge_sit_jsd : Merge sharded SIT-JSD JSONL files into outputs/gsm8k_1319_0.5b_7b/
  - all_fast      : Runs both main + weight_sweep (61 configs) in one worker pass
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


def build_main_configs():
    """Exact 51 non-JSD clean-link configurations on full GSM8K (N=1,319)."""
    cfgs = [
        ("slm_only_0.00000", "slm_only", 0.0, 1.0, 0.50, 64),
        ("llm_only_1.00000", "llm_only", 1.0, 1.0, 0.50, 32),
    ]
    for p_rand in (0.03, 0.08, 0.16, 0.28):
        cfgs.append((f"random_cit_{p_rand:.5f}", "random_cit", p_rand, 1.0, 0.50, 32))
    for tau in (1.50, 1.15, 0.85, 0.55, 0.30):
        cfgs.append((f"entropy_takeover_{tau:.5f}", "entropy_takeover", tau, 1.0, 0.50, 32))
        cfgs.append((f"s2t_fixed8_{tau:.5f}", "s2t_fixed8", tau, 1.0, 0.50, 32))
        cfgs.append((f"raw_dynk_{tau:.5f}", "raw_dynk", tau, 1.0, 0.50, 32))
        cfgs.append((f"sit_emb_dynk_{tau:.5f}", "sit_emb_dynk", tau, 1.0, 0.50, 32))
    for lam in (0.0180, 0.0120, 0.0075, 0.0040, 0.0015, 0.0005):
        cfgs.append((f"trained_openvocab_{lam:.5f}", "trained_openvocab", lam, 1.0, 0.50, 32))
        cfgs.append((f"trained_s2t_fixed8_{lam:.5f}", "trained_s2t_fixed8", lam, 1.0, 0.50, 32))
    for lam in (0.0085, 0.0058, 0.0038, 0.0020, 0.0005):
        cfgs.append((f"direct_voi_dynk_{lam:.5f}", "direct_voi_dynk", lam, 1.0, 0.50, 32))
    for lam in (0.0220, 0.0155, 0.0105, 0.0065, 0.0035, 0.0012, 0.0005, 0.0002):
        cfgs.append((f"ours_pit_dynk_{lam:.5f}", "ours_pit_dynk", lam, 1.0, 0.50, 32))
    return cfgs


def build_weight_sweep_configs():
    """Exact 10 cost-weight ratio sweep configs (c_bit / c_call in {0, 0.25, 0.5, 1, 2})."""
    cfgs = []
    for regime, base_num in [("hi", 0.0036), ("mid", 0.0090)]:
        for cb in (0.00, 0.25, 0.50, 1.00, 2.00):
            lam = round(base_num / (1.0 + 2.0 * cb), 6)
            cfgs.append((f"wsweep_{regime}_cb{cb:.2f}", "ours_pit_dynk", lam, 1.0, cb, 32))
    return cfgs


def build_sit_jsd_configs():
    return [
        (f"sit_jsd_dynk_{tau:.5f}", "sit_jsd_dynk", tau, 1.0, 0.50, 16)
        for tau in (1.50, 1.15, 0.85, 0.55, 0.30)
    ]


def merge_sit_jsd_shards(out_dir: str, num_workers: int):
    for tag, _, _, _, _, _ in build_sit_jsd_configs():
        merged = {}
        for wid in range(num_workers):
            sf = os.path.join(out_dir, "shards", f"{tag}_w{wid}.jsonl")
            if os.path.exists(sf):
                for line in open(sf, encoding="utf-8"):
                    if line.strip():
                        r = json.loads(line)
                        merged[r["idx"]] = r
        assert len(merged) == 1319, f"Merge failed for {tag}: got {len(merged)} != 1319"
        fp = os.path.join(out_dir, f"{tag}.jsonl")
        with open(fp, "w", encoding="utf-8") as fout:
            for idx in sorted(merged.keys()):
                fout.write(json.dumps(merged[idx]) + "\n")
        rs = list(merged.values())
        print(
            f"[MERGED] {tag}: N={len(rs)}, Acc={np.mean([r['ok'] for r in rs]) * 100:.2f}%, "
            f"CR={np.mean([r['call_rate'] for r in rs]) * 100:.2f}%, Down={np.mean([r['down_bits'] for r in rs]):.1f}b",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description="Stage 3a: Full GSM8K test evaluation (66 clean-link configs).")
    p.add_argument("--mode", default="all_fast", choices=["all_fast", "main", "weight_sweep", "sit_jsd", "merge_sit_jsd"])
    p.add_argument("--slm_model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--llm_model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--ckpt_path", default="checkpoints/pit_0.5b_7b/factorized_pit_router.pt")
    p.add_argument("--direct_ckpt_path", default="checkpoints/pit_0.5b_7b/direct_voi_router.pt")
    p.add_argument("--out_dir", default="outputs/gsm8k_1319_0.5b_7b")
    p.add_argument("--num_samples", type=int, default=1319)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--worker_id", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=1)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.mode == "merge_sit_jsd":
        merge_sit_jsd_shards(args.out_dir, args.num_workers)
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

    if args.mode == "sit_jsd":
        os.makedirs(os.path.join(args.out_dir, "shards"), exist_ok=True)
        my_items = [it for rank, it in enumerate(all_items) if rank % args.num_workers == args.worker_id]
        for tag, method, param, c_call, c_bit, bs in build_sit_jsd_configs():
            fp = os.path.join(args.out_dir, "shards", f"{tag}_w{args.worker_id}.jsonl")
            done = {json.loads(l)["idx"] for l in open(fp, encoding="utf-8") if l.strip()} if os.path.exists(fp) else set()
            todo = [it for it in my_items if it["idx"] not in done]
            t0 = time.time()
            print(f"[W{args.worker_id}] SIT-JSD {tag} (done={len(done)}, todo={len(todo)})...", flush=True)
            if todo:
                ce.run_collab_batched(
                    todo, method, param,
                    slm, llm, tok, common_vocab, flag_tbl, hook, device,
                    router=router, s_mean_t=s_mean_t, s_std_t=s_std_t,
                    emb_w=emb_w, sit_tbl=sit_tbl, beta_adv=meta["beta_adv"],
                    c_call=c_call, c_bit=c_bit, dataset_type="gsm8k",
                    max_new_tokens=512, batch_size=bs, seed=args.seed, out_fp=fp,
                )
            rs = [json.loads(l) for l in open(fp, encoding="utf-8") if l.strip()]
            print(f"[W{args.worker_id}] DONE {tag} in {time.time() - t0:.1f}s -> n={len(rs)}, Acc={np.mean([r['ok'] for r in rs]) * 100:.2f}%", flush=True)
    else:
        if args.mode == "main":
            cfgs = build_main_configs()
        elif args.mode == "weight_sweep":
            cfgs = build_weight_sweep_configs()
        else:
            cfgs = build_main_configs() + build_weight_sweep_configs()
        my_cfgs = [c for i, c in enumerate(cfgs) if i % args.num_workers == args.worker_id]
        for tag, method, param, c_call, c_bit, bs in my_cfgs:
            fp = os.path.join(args.out_dir, f"{tag}.jsonl")
            done = {json.loads(l)["idx"] for l in open(fp, encoding="utf-8") if l.strip()} if os.path.exists(fp) else set()
            todo = [it for it in all_items if it["idx"] not in done]
            t0 = time.time()
            print(f"[W{args.worker_id}] GSM8K {tag} (done={len(done)}, todo={len(todo)})...", flush=True)
            if todo:
                if method in ("slm_only", "llm_only"):
                    mdl = slm if method == "slm_only" else llm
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
                        c_call=c_call, c_bit=c_bit, dataset_type="gsm8k",
                        max_new_tokens=512, batch_size=bs, seed=args.seed, out_fp=fp,
                    )
            rs = [json.loads(l) for l in open(fp, encoding="utf-8") if l.strip()]
            print(
                f"[W{args.worker_id}] DONE {tag} in {time.time() - t0:.1f}s -> "
                f"N={len(rs)}, Acc={np.mean([r['ok'] for r in rs]) * 100:.2f}%, "
                f"CR={np.mean([r['call_rate'] for r in rs]) * 100:.2f}%, Down={np.mean([r['down_bits'] for r in rs]):.1f}b",
                flush=True,
            )

    hook.remove()


if __name__ == "__main__":
    main()
