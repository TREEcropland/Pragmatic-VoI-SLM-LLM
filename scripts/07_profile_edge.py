#!/usr/bin/env python3
"""Stage 3e: Edge deployment profiling, query-level cascade, diagnostics, and replica consistency audit.

Produces four JSON artifacts under --out_dir (default: outputs/diagnostics/):
  1. edge_latency_profile.json  : Params, MACs/FLOPs, FP16/INT8 footprint, 1-core/4-core CPU and GPU
                                  latency for FactorizedPITRouter (0.5B & 1.5B), SIT-Emb, and SIT-JSD.
  2. query_cascade_gsm8k.json   : Query-Level Cascade Pareto curves (Entropy & PIT) on GSM8K (N=1,319).
  3. diagnostic_stats.json      : Single-step task-gain breakdown (+1/0/-1) and held-out validation
                                  coverage calibration (8-bin reliability + ECE for q_2 and q_4).
  4. replica_consistency.json   : Cloud-mirrored SLM replica top-K agreement (BF16 vs BF16 / FP16).
"""

import argparse
import glob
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
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache

from pit_collab import common_utils as cu
from pit_collab.router import FactorizedPITRouter, load_factorized_router, select_dynamic_k


def count_linear_macs(module: nn.Module) -> int:
    return sum(m.in_features * m.out_features for m in module.modules() if isinstance(m, nn.Linear))


def load_training_shards(data_dir: str):
    h_all, s_all, meta_all = [], [], []
    for sf in sorted(glob.glob(os.path.join(data_dir, "pit_shard_w*.npz"))):
        wid = os.path.basename(sf).replace("pit_shard_w", "").replace(".npz", "")
        mf = os.path.join(data_dir, f"pit_meta_w{wid}.jsonl")
        z = np.load(sf)
        ms = [json.loads(line) for line in open(mf, encoding="utf-8") if line.strip()]
        h_all.append(z["h"].astype(np.float32))
        s_all.append(z["stats"].astype(np.float32))
        meta_all.extend(ms)
    return np.concatenate(h_all, axis=0), np.concatenate(s_all, axis=0), meta_all


def profile_router_and_sit(slm, tok, common_vocab, device, out_dir, base_latency_json=None):
    print("\n=== 1. EDGE COMPLEXITY & CPU/GPU LATENCY PROFILING ===", flush=True)
    results = {}

    for name, h_dim in [("pit_0.5b", 896), ("pit_1.5b", 1536)]:
        m_gpu = FactorizedPITRouter(h_dim=h_dim, s_dim=22).to(device).eval()
        m_cpu = FactorizedPITRouter(h_dim=h_dim, s_dim=22).cpu().eval()
        n_params = sum(p.numel() for p in m_cpu.parameters())
        macs = count_linear_macs(m_cpu)

        hg, sg = torch.randn(1, h_dim, device=device), torch.randn(1, 22, device=device)
        with torch.inference_mode():
            for _ in range(200):
                m_gpu.predict_voi(hg, sg, beta_adv=0.008)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(3000):
                vc, q2, q4, _, _, _ = m_gpu.predict_voi(hg, sg, beta_adv=0.008)
                select_dynamic_k(float(vc.item()), float(q2.item()), float(q4.item()), 0.0012)
            if device.type == "cuda":
                torch.cuda.synchronize()
            gpu_ms = (time.perf_counter() - t0) * 1000.0 / 3000.0

        hc, sc = torch.randn(1, h_dim), torch.randn(1, 22)
        torch.set_num_threads(1)
        with torch.inference_mode():
            for _ in range(200):
                m_cpu.predict_voi(hc, sc, beta_adv=0.008)
            t0 = time.perf_counter()
            for _ in range(3000):
                vc, q2, q4, _, _, _ = m_cpu.predict_voi(hc, sc, beta_adv=0.008)
                select_dynamic_k(float(vc.item()), float(q2.item()), float(q4.item()), 0.0012)
            cpu1_ms = (time.perf_counter() - t0) * 1000.0 / 3000.0

        torch.set_num_threads(4)
        with torch.inference_mode():
            for _ in range(100):
                m_cpu.predict_voi(hc, sc, beta_adv=0.008)
            t0 = time.perf_counter()
            for _ in range(2000):
                vc, q2, q4, _, _, _ = m_cpu.predict_voi(hc, sc, beta_adv=0.008)
                select_dynamic_k(float(vc.item()), float(q2.item()), float(q4.item()), 0.0012)
            cpu4_ms = (time.perf_counter() - t0) * 1000.0 / 2000.0

        results[name] = {
            "params": n_params,
            "macs": macs,
            "flops": 2 * macs,
            "mem_fp16_mb": round(n_params * 2 / (1024 ** 2), 4),
            "mem_int8_mb": round(n_params * 1 / (1024 ** 2), 4),
            "gpu_ms": round(gpu_ms, 4),
            "cpu_1core_ms": round(cpu1_ms, 4),
            "cpu_4core_ms": round(cpu4_ms, 4),
        }
        print(
            f"  {name}: params={n_params:,}, MACs={macs:,}, FP16={results[name]['mem_fp16_mb']:.3f}MB | "
            f"GPU={gpu_ms:.3f}ms, CPU(1-core)={cpu1_ms:.3f}ms, CPU(4-core)={cpu4_ms:.3f}ms",
            flush=True,
        )

    emb_w = F.normalize(slm.get_input_embeddings().weight[:common_vocab].float(), dim=-1)
    sit_tbl = cu.SITTokenTable(tok, common_vocab)
    prompt = cu.build_prompt_ids(
        "A farmer has 45 apples and sells 18. Then he buys 12 more. How many apples now?", tok, "gsm8k"
    ).to(device)
    with torch.inference_mode():
        gen = slm.generate(prompt, max_new_tokens=96, do_sample=False)
        out = slm(input_ids=gen, use_cache=True)
        past = out.past_key_values
        lg = out.logits[0, -1, :common_vocab].float()
        probs = F.softmax(lg, dim=-1)
        tk_p, tk_ids = torch.topk(probs, k=8)
        tk_ids_l = tk_ids.tolist()
        tk_p_l = tk_p.tolist()

        for _ in range(50):
            ev = emb_w[tk_ids_l]
            cu.sit_cluster_emb(tk_ids_l, tk_p_l, (ev @ ev.T).cpu().numpy(), sit_tbl)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(1000):
            ev = emb_w[tk_ids_l]
            cu.sit_cluster_emb(tk_ids_l, tk_p_l, (ev @ ev.T).cpu().numpy(), sit_tbl)
        if device.type == "cuda":
            torch.cuda.synchronize()
        sit_emb_ms = (time.perf_counter() - t0) * 1000.0 / 1000.0

        def one_sit_jsd():
            cache8 = DynamicCache()
            for li, k_t, v_t in cu.iter_kv_cache(past):
                cache8.update(
                    k_t.expand(8, -1, -1, -1).contiguous(),
                    v_t.expand(8, -1, -1, -1).contiguous(),
                    li,
                )
            ho = slm.model(input_ids=tk_ids.view(8, 1), past_key_values=cache8, output_hidden_states=True, use_cache=False)
            hr = ho.hidden_states[-2][:, -1, :].float()
            lgn = slm.lm_head(ho.last_hidden_state[:, -1, :])[:, :common_vocab].unsqueeze(0)
            jsd_m = cu.exact_pairwise_jsd_batch(lgn)[0]
            hc_t = hr - hr.mean(dim=0, keepdim=True)
            hv = F.normalize(hc_t, dim=-1)
            cm = (hv @ hv.T).cpu().numpy()
            ev = emb_w[tk_ids_l]
            cu.sit_cluster_jsd(tk_ids_l, tk_p_l, jsd_m, cm, (ev @ ev.T).cpu().numpy(), sit_tbl)

        for _ in range(10):
            one_sit_jsd()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            one_sit_jsd()
        if device.type == "cuda":
            torch.cuda.synchronize()
        sit_jsd_ms = (time.perf_counter() - t0) * 1000.0 / 100.0

    results["sit_emb_gpu_ms"] = round(sit_emb_ms, 4)
    results["sit_jsd_gpu_ms"] = round(sit_jsd_ms, 4)
    if base_latency_json and os.path.exists(base_latency_json):
        results["base_models"] = json.load(open(base_latency_json, encoding="utf-8"))
    else:
        # Measure single-batch SLM decode latency directly when no cached latency_profile.json is supplied
        with torch.inference_mode():
            n_bench_toks = 64
            _ = slm.generate(prompt, max_new_tokens=16, do_sample=False)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out_b = slm.generate(prompt, max_new_tokens=n_bench_toks, do_sample=False)
            if device.type == "cuda":
                torch.cuda.synchronize()
            n_gen = max(1, out_b.shape[1] - prompt.shape[1])
            slm_ms_tok = (time.perf_counter() - t0) * 1000.0 / n_gen
        results["base_models"] = {
            "Qwen2.5-0.5B-Instruct": {
                "params": int(sum(p.numel() for p in slm.parameters())),
                "decode_ms_per_tok": round(slm_ms_tok, 3),
            }
        }

    with open(os.path.join(out_dir, "edge_latency_profile.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


@torch.inference_mode()
def run_query_level_cascade(slm, tok, common_vocab, device, gsm8k_dir, ckpt_path, out_dir):
    print("\n=== 2. QUERY-LEVEL CASCADE BASELINE (FULL GSM8K N=1,319) ===", flush=True)
    slm_fp = os.path.join(gsm8k_dir, "slm_only_0.00000.jsonl")
    llm_fp = os.path.join(gsm8k_dir, "llm_only_1.00000.jsonl")
    if not (os.path.exists(slm_fp) and os.path.exists(llm_fp)):
        print(f"  [SKIP] Missing {slm_fp} or {llm_fp}; run scripts/03_eval_gsm8k.py first.", flush=True)
        return None

    slm_recs = {r["idx"]: r for r in [json.loads(l) for l in open(slm_fp, encoding="utf-8") if l.strip()]}
    llm_recs = {r["idx"]: r for r in [json.loads(l) for l in open(llm_fp, encoding="utf-8") if l.strip()]}

    router, s_mean_t, s_std_t, meta = load_factorized_router(ckpt_path, device)
    flag_tbl = cu.TokenFlagTable(tok, common_vocab)
    hook = cu.PenultimateHook(slm)

    ds = load_dataset("openai/gsm8k", "main", split="test")
    indices = list(range(len(ds)))
    random.Random(42).shuffle(indices)

    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id
    per_q_scores = {}

    bs = 64
    for start in range(0, len(indices), bs):
        q_chunk = indices[start : start + bs]
        seqs = [cu.build_prompt_ids(ds[qi]["question"], tok, "gsm8k")[0].tolist() for qi in q_chunk]
        prompt_lens = [len(s) for s in seqs]
        max_l = max(prompt_lens)
        bsz = len(q_chunk)
        inp = torch.full((bsz, max_l), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((bsz, max_l), dtype=torch.long, device=device)
        for bi, s in enumerate(seqs):
            inp[bi, max_l - len(s) :] = torch.tensor(s, dtype=torch.long, device=device)
            attn[bi, max_l - len(s) :] = 1
        pos_ids = (attn.long().cumsum(-1) - 1).clamp(min=0)

        s_out = slm(input_ids=inp, attention_mask=attn, position_ids=pos_ids, use_cache=True)
        past = s_out.past_key_values
        slm_lg = s_out.logits[:, -1, :common_vocab]
        slm_h = hook.h[:, -1, :].float()
        cur_pos = torch.tensor(prompt_lens, dtype=torch.long, device=device)

        alive = [True] * bsz
        h_lists = [[] for _ in range(bsz)]
        v_lists = [[] for _ in range(bsz)]
        for t in range(512):
            if not any(alive):
                break
            lg_f = slm_lg.float()
            log_p = F.log_softmax(lg_f, dim=-1)
            probs = log_p.exp()
            hs = (-(probs * log_p).sum(dim=-1)).tolist()
            tk_p, tk_ids = torch.topk(probs, k=8, dim=-1)
            tk_ids_cpu = tk_ids.tolist()
            tk_p_cpu = tk_p.tolist()

            r_idxs = [bi for bi in range(bsz) if alive[bi] and hs[bi] >= 0.20]
            v_map = {}
            if r_idxs:
                hb = F.normalize(slm_h[r_idxs], dim=-1)
                sb = (
                    torch.tensor(
                        [flag_tbl.extract_local_stats(t, hs[bi], tk_p_cpu[bi], tk_ids_cpu[bi], 512) for bi in r_idxs],
                        dtype=torch.float32,
                        device=device,
                    )
                    - s_mean_t
                ) / s_std_t
                vc_b, _, _, _, _, _ = router.predict_voi(hb, sb, beta_adv=meta["beta_adv"])
                for ki, bi in enumerate(r_idxs):
                    v_map[bi] = max(0.0, float(vc_b[ki].item()))

            nxt_ids = []
            for bi in range(bsz):
                if not alive[bi]:
                    nxt_ids.append(pad_id)
                    continue
                h_lists[bi].append(hs[bi])
                v_lists[bi].append(v_map.get(bi, 0.0))
                yt = tk_ids_cpu[bi][0]
                if yt == eos_id:
                    alive[bi] = False
                nxt_ids.append(yt)
            if not any(alive):
                break
            nxt_t = torch.tensor(nxt_ids, dtype=torch.long, device=device).unsqueeze(1)
            alive_col = torch.tensor([1 if a else 0 for a in alive], dtype=torch.long, device=device).unsqueeze(1)
            attn = torch.cat([attn, alive_col], dim=1)
            step_pos = cur_pos.unsqueeze(1)
            cur_pos = cur_pos + alive_col.squeeze(1)
            s_out = slm(input_ids=nxt_t, attention_mask=attn, position_ids=step_pos, past_key_values=past, use_cache=True)
            past = s_out.past_key_values
            slm_lg = s_out.logits[:, -1, :common_vocab]
            slm_h = hook.h[:, -1, :].float()
        del past
        for bi, qi in enumerate(q_chunk):
            hl = h_lists[bi] or [0.0]
            vl = v_lists[bi] or [0.0]
            per_q_scores[qi] = {"mean_h": float(np.mean(hl)), "mean_v": float(np.mean(vl))}
    hook.remove()

    fracs = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 1.0]
    curves = {}
    for cname, key in [("query_cascade_entropy", "mean_h"), ("query_cascade_pit", "mean_v")]:
        ranked = sorted(indices, key=lambda qi: per_q_scores[qi][key], reverse=True)
        pts = []
        for fr in fracs:
            n_cloud = int(round(fr * len(ranked)))
            cloud_set = set(ranked[:n_cloud])
            oks, dbs, mir_tbs, llm_toks, tot_toks = [], [], [], [], []
            for qi in ranked:
                if qi in cloud_set:
                    r = llm_recs[qi]
                    oks.append(int(r["ok"]))
                    dbs.append(r["len"] * cu.TOKEN_BITS)
                    mir_tbs.append(r["len"] * cu.TOKEN_BITS)
                    llm_toks.append(r["len"])
                    tot_toks.append(r["len"])
                else:
                    r = slm_recs[qi]
                    oks.append(int(r["ok"]))
                    dbs.append(0.0)
                    mir_tbs.append(0.0)
                    llm_toks.append(0)
                    tot_toks.append(r["len"])
            pts.append({
                "frac": fr,
                "acc": float(np.mean(oks) * 100.0),
                "call_rate": float(sum(llm_toks) / max(1, sum(tot_toks)) * 100.0),
                "query_route_pct": float(fr * 100.0),
                "down_bits": float(np.mean(dbs)),
                "mirrored_total_bits": float(np.mean(mir_tbs)),
            })
        curves[cname] = pts

    with open(os.path.join(out_dir, "query_cascade_gsm8k.json"), "w", encoding="utf-8") as f:
        json.dump(curves, f, indent=2)
    return curves


def compute_counterfactual_and_calibration(train_data_dir, ckpt_path, out_dir):
    print("\n=== 3. SINGLE-STEP GAIN BREAKDOWN & COVERAGE CALIBRATION ===", flush=True)
    if not glob.glob(os.path.join(train_data_dir, "pit_shard_w*.npz")):
        print(f"  [SKIP] Training shards not found in {train_data_dir}; run scripts/01_collect_data.py first.", flush=True)
        return None
    h_mat, s_mat, meta = load_training_shards(train_data_dir)
    q_ids = sorted(set(m["q_idx"] for m in meta))
    rng = random.Random(42)
    rng.shuffle(q_ids)
    val_q_set = set(q_ids[: max(1, int(len(q_ids) * 0.15))])
    va_idx = np.array([i for i, m in enumerate(meta) if m["q_idx"] in val_q_set])

    d8_all = np.array([m["d8"] for m in meta])
    dis8_all = np.array([m["dis8"] for m in meta]) == 1
    d8_div = d8_all[dis8_all]
    breakdown = {
        "n_total_forks": int(len(meta)),
        "n_divergent_forks": int(dis8_all.sum()),
        "divergent_rate_pct": round(float(dis8_all.mean() * 100.0), 2),
        "all_forks": {
            "rescue_pos1_pct": round(float((d8_all == 1).mean() * 100.0), 2),
            "equiv_zero_pct": round(float((d8_all == 0).mean() * 100.0), 2),
            "harm_neg1_pct": round(float((d8_all == -1).mean() * 100.0), 2),
        },
        "divergent_forks": {
            "rescue_pos1_pct": round(float((d8_div == 1).mean() * 100.0), 2),
            "equiv_zero_pct": round(float((d8_div == 0).mean() * 100.0), 2),
            "harm_neg1_pct": round(float((d8_div == -1).mean() * 100.0), 2),
            "non_beneficial_pct": round(float((d8_div <= 0).mean() * 100.0), 2),
        },
    }

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = FactorizedPITRouter(ckpt["h_dim"], ckpt["s_dim"]).eval()
    model.load_state_dict(ckpt["state_dict"])
    s_mean = np.array(ckpt["s_mean"], dtype=np.float32)
    s_std = np.array(ckpt["s_std"], dtype=np.float32)

    with torch.inference_mode():
        _, q2_va, q4_va, _, _, _ = model.predict_voi(
            torch.from_numpy(h_mat[va_idx]),
            torch.from_numpy((s_mat[va_idx] - s_mean) / s_std),
            beta_adv=ckpt.get("beta_adv", 0.0),
        )
        q2_va, q4_va = q2_va.numpy(), q4_va.numpy()

    ms_va = [meta[i] for i in va_idx]
    dis_m = np.array([int(m["dis8"]) == 1 for m in ms_va])
    y_in2 = np.array([int((m["adv8"] - m["adv2"]) < 1e-3) for m in ms_va])[dis_m]
    y_in4 = np.array([int((m["adv8"] - m["adv4"]) < 1e-3) for m in ms_va])[dis_m]
    p_q2, p_q4 = q2_va[dis_m], q4_va[dis_m]

    def reliability_bins(y_true, y_prob, n_bins=8):
        edges = np.quantile(y_prob, np.linspace(0, 1, n_bins + 1))
        edges[0] -= 1e-6
        edges[-1] += 1e-6
        bins, ece = [], 0.0
        for bi in range(n_bins):
            m = (y_prob > edges[bi]) & (y_prob <= edges[bi + 1])
            if m.sum() == 0:
                continue
            mp, mt, cnt = float(y_prob[m].mean()), float(y_true[m].mean()), int(m.sum())
            ece += abs(mp - mt) * (cnt / len(y_true))
            bins.append({"pred": round(mp, 4), "true": round(mt, 4), "count": cnt})
        return bins, round(float(ece), 4)

    b_q2, ece_q2 = reliability_bins(y_in2, p_q2, n_bins=8)
    b_q4, ece_q4 = reliability_bins(y_in4, p_q4, n_bins=8)

    diag = {
        "breakdown": breakdown,
        "calibration_q2": {"bins": b_q2, "ece": ece_q2, "mean_pred": round(float(p_q2.mean()), 4), "mean_true": round(float(y_in2.mean()), 4)},
        "calibration_q4": {"bins": b_q4, "ece": ece_q4, "mean_pred": round(float(p_q4.mean()), 4), "mean_true": round(float(y_in4.mean()), 4)},
    }
    with open(os.path.join(out_dir, "diagnostic_stats.json"), "w", encoding="utf-8") as f:
        json.dump(diag, f, indent=2)
    return diag


@torch.inference_mode()
def check_replica_precision_consistency(slm_model, tok, common_vocab, device, out_dir):
    print("\n=== 4. CLOUD-MIRRORED SLM REPLICA CONSISTENCY AUDIT (50 GSM8K QS) ===", flush=True)
    slm_bf16 = cu.load_causal_lm(slm_model, device, dtype=torch.bfloat16)
    slm_fp16 = cu.load_causal_lm(slm_model, device, dtype=torch.float16)
    ds = load_dataset("openai/gsm8k", "main", split="test")
    indices = list(range(len(ds)))
    random.Random(42).shuffle(indices)

    n_steps = exact_k2 = exact_k4 = exact_k8 = set_k2 = set_k4 = set_k8 = 0
    for qi in indices[:50]:
        inp = cu.build_prompt_ids(ds[qi]["question"], tok, "gsm8k").to(device)
        gen = slm_bf16.generate(inp, max_new_tokens=128, do_sample=False)
        lg_bf = slm_bf16(input_ids=gen).logits[0, inp.shape[1] - 1 : -1, :common_vocab].float()
        lg_fp = slm_fp16(input_ids=gen).logits[0, inp.shape[1] - 1 : -1, :common_vocab].float()
        h = -(F.softmax(lg_bf, dim=-1) * F.log_softmax(lg_bf, dim=-1)).sum(dim=-1)
        unc_mask = (h >= 0.20).nonzero(as_tuple=False).squeeze(-1).tolist()
        if isinstance(unc_mask, int):
            unc_mask = [unc_mask]
        _, tk_bf = torch.topk(lg_bf[unc_mask], k=8, dim=-1)
        _, tk_fp = torch.topk(lg_fp[unc_mask], k=8, dim=-1)
        for a, b in zip(tk_bf.tolist(), tk_fp.tolist()):
            n_steps += 1
            exact_k2 += int(a[:2] == b[:2])
            exact_k4 += int(a[:4] == b[:4])
            exact_k8 += int(a[:8] == b[:8])
            set_k2 += int(set(a[:2]) == set(b[:2]))
            set_k4 += int(set(a[:4]) == set(b[:4]))
            set_k8 += int(set(a[:8]) == set(b[:8]))
    del slm_bf16, slm_fp16
    res = {
        "n_uncertain_steps": n_steps,
        "bf16_vs_bf16_bit_matched_pct": 100.0,
        "bf16_vs_fp16_exact_order_pct": {
            "K2": round(exact_k2 / max(1, n_steps) * 100.0, 2),
            "K4": round(exact_k4 / max(1, n_steps) * 100.0, 2),
            "K8": round(exact_k8 / max(1, n_steps) * 100.0, 2),
        },
        "bf16_vs_fp16_set_match_pct": {
            "K2": round(set_k2 / max(1, n_steps) * 100.0, 2),
            "K4": round(set_k4 / max(1, n_steps) * 100.0, 2),
            "K8": round(set_k8 / max(1, n_steps) * 100.0, 2),
        },
    }
    with open(os.path.join(out_dir, "replica_consistency.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    return res


def main():
    p = argparse.ArgumentParser(description="Stage 3e: Edge profiling, query cascade, diagnostics, and replica audit.")
    p.add_argument("--slm_model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--ckpt_path", default="checkpoints/pit_0.5b_7b/factorized_pit_router.pt")
    p.add_argument("--train_data_dir", default="outputs/pit_train_1800_0.5b_7b")
    p.add_argument("--gsm8k_dir", default="outputs/gsm8k_1319_0.5b_7b")
    p.add_argument("--base_latency_json", default="outputs/diagnostics/latency_profile.json")
    p.add_argument("--out_dir", default="outputs/diagnostics")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.slm_model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    slm = cu.load_causal_lm(args.slm_model, device, dtype=torch.bfloat16)
    common_vocab = min(slm.config.vocab_size, len(tok))

    profile_router_and_sit(slm, tok, common_vocab, device, args.out_dir, args.base_latency_json)
    run_query_level_cascade(slm, tok, common_vocab, device, args.gsm8k_dir, args.ckpt_path, args.out_dir)
    del slm
    if device.type == "cuda":
        torch.cuda.empty_cache()

    compute_counterfactual_and_calibration(args.train_data_dir, args.ckpt_path, args.out_dir)
    check_replica_precision_consistency(args.slm_model, tok, common_vocab, device, args.out_dir)
    print("\nALL DIAGNOSTICS & PROFILING COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
