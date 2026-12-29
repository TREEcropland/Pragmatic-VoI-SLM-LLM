#!/usr/bin/env python3
"""Stage 1: Mixed-trajectory offline counterfactual VoI labeling on GSM8K train split.

Implements Section IV-A of the paper:
  1. Generates a balanced 50/50 mixture of standalone edge-SLM responses and
     cloud-assisted collaborative responses on an isolated GSM8K train split
     (1,800 questions for 0.5B+7B; 600 questions for 1.5B+32B; zero test overlap).
  2. Runs a single parallel cloud LLM prefill over each trajectory to obtain exact
     cloud disagreement indicators (w_t* != w_{t,1}) and binary top-2 / top-4 coverage labels.
  3. Performs batched edge-SLM counterfactual completions at top-12 highest-entropy
     + up to 4 random uncertain steps per query to obtain exact task-gain labels
     Delta_t(K) in {-1, 0, +1} for K in {2, 4, 8}.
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

from pit_collab import common_utils as cu


@torch.inference_mode()
def batched_slm_finish(slm, tok, prefixes, device, max_new_tokens: int = 384, batch_size: int = 64):
    if not prefixes:
        return []
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id
    results = []
    for start in range(0, len(prefixes), batch_size):
        chunk = prefixes[start : start + batch_size]
        max_l = max(len(seq) for seq in chunk)
        inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(chunk), max_l), dtype=torch.long, device=device)
        for bi, seq in enumerate(chunk):
            ln = len(seq)
            inp[bi, max_l - ln :] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[bi, max_l - ln :] = 1
        out = slm.generate(
            input_ids=inp,
            attention_mask=mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )
        for bi in range(len(chunk)):
            results.append(out[bi, max_l:].tolist())
        del inp, mask, out
    return results


@torch.inference_mode()
def run_worker(args):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.slm_model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    slm = AutoModelForCausalLM.from_pretrained(args.slm_model, device_map={"": 0}, dtype=torch.bfloat16).eval()
    llm = AutoModelForCausalLM.from_pretrained(args.llm_model, device_map={"": 0}, dtype=torch.bfloat16).eval()
    common_vocab = min(slm.config.vocab_size, llm.config.vocab_size, len(tok))
    h_dim = int(slm.config.hidden_size)
    flag_tbl = cu.TokenFlagTable(tok, common_vocab)
    hook = cu.PenultimateHook(slm)

    ds = load_dataset("openai/gsm8k", "main", split="train")
    indices = list(range(len(ds)))
    random.Random(args.seed).shuffle(indices)
    target_indices = indices[: args.num_samples]
    my_pairs = [
        (rank, q_idx)
        for rank, q_idx in enumerate(target_indices)
        if rank % args.num_workers == args.worker_id
    ]

    shard_npz = os.path.join(args.out_dir, f"pit_shard_w{args.worker_id}.npz")
    shard_meta = os.path.join(args.out_dir, f"pit_meta_w{args.worker_id}.jsonl")
    if os.path.exists(shard_npz) and os.path.exists(shard_meta) and not args.overwrite:
        print(f"[W{args.worker_id}] Shard already exists, skipping.", flush=True)
        hook.remove()
        return

    h_list, stats_list, meta_list = [], [], []
    t0 = time.time()
    eos_id = tok.eos_token_id

    for done_cnt, (rank, q_idx) in enumerate(my_pairs):
        rng = random.Random(args.seed * 10000 + q_idx)
        use_collab_traj = rank >= args.num_samples // 2
        question = ds[q_idx]["question"]
        gold = cu.extract_gsm8k_gold(ds[q_idx]["answer"])
        prompt_ids = cu.build_prompt_ids(question, tok, "gsm8k").to(device)
        prompt_len = prompt_ids.shape[1]

        # 1) Roll out base trajectory (standalone SLM or collaborative prefix)
        full_list = prompt_ids[0].tolist()
        gen_ids = []
        step_records = []

        s_out = slm(input_ids=prompt_ids, use_cache=True)
        slm_past = s_out.past_key_values
        slm_lg = s_out.logits[0, -1, :common_vocab]
        slm_h = hook.h[0, -1, :].float()

        llm_past = None
        llm_cached_len = 0

        def call_llm_inc():
            nonlocal llm_past, llm_cached_len
            cur_len = len(full_list)
            inc = torch.tensor([full_list[llm_cached_len:cur_len]], dtype=torch.long, device=device)
            lo = llm(input_ids=inc, past_key_values=llm_past, use_cache=True)
            llm_past = lo.past_key_values
            llm_cached_len = cur_len
            return lo.logits[0, -1, :common_vocab]

        for t in range(args.max_new_tokens):
            lg_f = slm_lg.float()
            log_p = F.log_softmax(lg_f, dim=-1)
            probs = log_p.exp()
            h_full = float(-(probs * log_p).sum().item())
            tk_p, tk_ids = torch.topk(probs, k=8)
            tk_ids_l = tk_ids.tolist()
            tk_p_l = [float(x) for x in tk_p.tolist()]
            yt = tk_ids_l[0]

            if h_full >= args.min_h:
                h_norm = F.normalize(slm_h, dim=-1).to(torch.float16).cpu().numpy()
                st = flag_tbl.extract_local_stats(t, h_full, tk_p_l, tk_ids_l, max_len=args.max_new_tokens)
                step_records.append({
                    "t": t,
                    "h_full": h_full,
                    "tk_ids": tk_ids_l,
                    "h_vec": h_norm,
                    "stats": st,
                })

            if use_collab_traj and h_full >= 0.85:
                llg = call_llm_inc()
                yt = tk_ids_l[int(torch.argmax(llg[tk_ids_l]).item())]

            gen_ids.append(yt)
            full_list.append(yt)
            if yt == eos_id:
                break
            nxt = torch.tensor([[yt]], dtype=torch.long, device=device)
            s_out = slm(input_ids=nxt, past_key_values=slm_past, use_cache=True)
            slm_past = s_out.past_key_values
            slm_lg = s_out.logits[0, -1, :common_vocab]
            slm_h = hook.h[0, -1, :].float()

        del slm_past, llm_past
        if not step_records:
            continue

        # 2) Single parallel LLM prefill over the complete trajectory
        seq_in = torch.tensor([full_list[:-1]], dtype=torch.long, device=device)
        l_out = llm(input_ids=seq_in, use_cache=False)
        l_logits_all = l_out.logits[0, prompt_len - 1 : prompt_len - 1 + len(gen_ids), :common_vocab]

        # 3) Select top-k highest-entropy + random uncertain steps for counterfactual completion
        by_h = sorted(step_records, key=lambda x: -x["h_full"])
        picked = by_h[: args.top_forks]
        rest = by_h[args.top_forks :]
        if rest and args.rand_forks > 0:
            picked = picked + rng.sample(rest, min(args.rand_forks, len(rest)))

        cf_requests = []
        req_map = {}
        step_eval_info = []

        for si, sr in enumerate(picked):
            t = sr["t"]
            tk = sr["tk_ids"]
            llg_f = l_logits_all[t].float()
            l_logp = F.log_softmax(llg_f, dim=-1)

            i2 = int(torch.argmax(llg_f[tk[:2]]).item())
            i4 = int(torch.argmax(llg_f[tk[:4]]).item())
            i8 = int(torch.argmax(llg_f[tk[:8]]).item())
            u0, u2, u4, u8 = tk[0], tk[i2], tk[i4], tk[i8]

            lp0 = float(l_logp[u0].item())
            adv2 = max(0.0, float(l_logp[u2].item()) - lp0)
            adv4 = max(0.0, float(l_logp[u4].item()) - lp0)
            adv8 = max(0.0, float(l_logp[u8].item()) - lp0)

            step_eval_info.append((sr, (u0, u2, u4, u8), (adv2, adv4, adv8)))
            if u8 != u0 or u4 != u0 or u2 != u0:
                prefix_base = full_list[: prompt_len + t]
                for utok in {u0, u2, u4, u8}:
                    key = (si, utok)
                    if key not in req_map:
                        req_map[key] = len(cf_requests)
                        cf_requests.append((prefix_base + [utok], full_list[prompt_len : prompt_len + t] + [utok]))

        del l_out, l_logits_all, seq_in

        cf_oks = []
        if cf_requests:
            completions = batched_slm_finish(
                slm,
                tok,
                [x[0] for x in cf_requests],
                device,
                max_new_tokens=args.cf_max_new,
                batch_size=args.cf_batch_size,
            )
            for (_, gen_pref), comp_ids in zip(cf_requests, completions):
                if eos_id in comp_ids:
                    comp_ids = comp_ids[: comp_ids.index(eos_id)]
                full_ans = tok.decode(gen_pref + comp_ids, skip_special_tokens=True)
                cf_oks.append(int(cu.is_gsm8k_correct(cu.extract_gsm8k_pred(full_ans), gold)))

        base_text_full = tok.decode([x for x in gen_ids if x != eos_id], skip_special_tokens=True)
        base_ok_full = int(cu.is_gsm8k_correct(cu.extract_gsm8k_pred(base_text_full), gold))

        for si, (sr, (u0, u2, u4, u8), (adv2, adv4, adv8)) in enumerate(step_eval_info):
            ok0 = cf_oks[req_map[(si, u0)]] if (si, u0) in req_map else base_ok_full
            if u0 == u2 == u4 == u8:
                d2 = d4 = d8 = 0
            else:
                ok2 = ok0 if u2 == u0 else cf_oks[req_map[(si, u2)]]
                ok4 = ok0 if u4 == u0 else cf_oks[req_map[(si, u4)]]
                ok8 = ok0 if u8 == u0 else cf_oks[req_map[(si, u8)]]
                d2, d4, d8 = ok2 - ok0, ok4 - ok0, ok8 - ok0

            h_list.append(sr["h_vec"])
            stats_list.append(sr["stats"])
            meta_list.append({
                "q_idx": q_idx,
                "rank": rank,
                "t": sr["t"],
                "collab": int(use_collab_traj),
                "ok0": ok0,
                "d2": d2,
                "d4": d4,
                "d8": d8,
                "dis2": int(u2 != u0),
                "dis4": int(u4 != u0),
                "dis8": int(u8 != u0),
                "adv2": round(adv2, 4),
                "adv4": round(adv4, 4),
                "adv8": round(adv8, 4),
            })

        if (done_cnt + 1) % 25 == 0 or (done_cnt + 1) == len(my_pairs):
            n_pos8 = sum(1 for m in meta_list if m["d8"] == 1)
            n_neg8 = sum(1 for m in meta_list if m["d8"] == -1)
            print(
                f"[W{args.worker_id}] {done_cnt + 1}/{len(my_pairs)} qs ({time.time() - t0:.1f}s) | "
                f"samples={len(meta_list)} | +1={n_pos8} | -1={n_neg8}",
                flush=True,
            )

    hook.remove()
    np.savez_compressed(
        shard_npz,
        h=np.stack(h_list, axis=0) if h_list else np.zeros((0, h_dim), dtype=np.float16),
        stats=np.array(stats_list, dtype=np.float32) if stats_list else np.zeros((0, 22), dtype=np.float32),
    )
    with open(shard_meta, "w", encoding="utf-8") as fm:
        for m in meta_list:
            fm.write(json.dumps(m) + "\n")
    print(f"[W{args.worker_id}] SAVED {len(meta_list)} samples (h_dim={h_dim}) in {time.time() - t0:.1f}s!", flush=True)


def main():
    p = argparse.ArgumentParser(description="Stage 1: Collect mixed-trajectory counterfactual VoI training shards.")
    p.add_argument("--slm_model", default="Qwen/Qwen2.5-0.5B-Instruct", help="HuggingFace ID or local path for Edge SLM.")
    p.add_argument("--llm_model", default="Qwen/Qwen2.5-7B-Instruct", help="HuggingFace ID or local path for Cloud LLM.")
    p.add_argument("--out_dir", default="outputs/pit_train_1800_0.5b_7b", help="Directory to store feature shards.")
    p.add_argument("--num_samples", type=int, default=1800, help="Number of GSM8K train questions (1800 for 0.5B+7B, 600 for 1.5B+32B).")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--min_h", type=float, default=0.25)
    p.add_argument("--top_forks", type=int, default=12)
    p.add_argument("--rand_forks", type=int, default=4)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--cf_max_new", type=int, default=384)
    p.add_argument("--cf_batch_size", type=int, default=64)
    p.add_argument("--worker_id", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=1)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    run_worker(args)


if __name__ == "__main__":
    main()
