"""Unified causal collaborative token-generation engine for clean-link IoT evaluation.

Supports all three information tiers across GSM8K, MATH-500, and HumanEval:
  - Standalone bounds: slm_only, llm_only
  - Level-A CIT:       random_cit, entropy_takeover, s2t_fixed8, raw_dynk
  - Level-B SIT:       sit_emb_dynk, sit_jsd_dynk (KV-cache-accelerated 1-step JSD)
  - Level-C PIT:       ours_pit_dynk, trained_s2t_fixed8 (c_bit=0),
                       trained_openvocab (18-bit), direct_voi_dynk (no factorization)
  - Online control:    Algorithm 1 strictly sequential single-query primal-dual stream
"""

import json
import math
import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from . import common_utils as cu
from . import humaneval_utils as hu
from .router import select_dynamic_k, step_communication_cost


def _build_item_prompt_ids(item: Dict, tokenizer, dataset_type: str) -> List[int]:
    if dataset_type == "humaneval":
        return hu.build_humaneval_prompt_ids(item["prompt"], tokenizer)[0].tolist()
    return cu.build_prompt_ids(item["question"], tokenizer, dataset_type)[0].tolist()


def _grade_item(text: str, item: Dict, dataset_type: str) -> bool:
    if dataset_type == "gsm8k":
        return cu.is_gsm8k_correct(cu.extract_gsm8k_pred(text), cu.extract_gsm8k_gold(item["answer"]))
    if dataset_type == "math":
        return cu.is_math_correct(cu.extract_math_pred(text), item["answer"])
    if dataset_type == "humaneval":
        return hu.check_humaneval_pass(text, item["prompt"], item["test"], item["entry_point"])
    raise ValueError(f"Unsupported dataset_type={dataset_type}")


@torch.inference_mode()
def run_static_batched(
    items: List[Dict],
    model,
    tok,
    common_vocab: int,
    device: torch.device,
    mode: str,
    dataset_type: str = "gsm8k",
    max_new_tokens: int = 512,
    batch_size: int = 32,
) -> List[Dict]:
    """Deterministic greedy generation for standalone Edge SLM (slm_only) or Cloud LLM (llm_only)."""
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id
    records = []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        seqs = [_build_item_prompt_ids(it, tok, dataset_type) for it in chunk]
        max_l = max(len(s) for s in seqs)
        bsz = len(chunk)
        inp = torch.full((bsz, max_l), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((bsz, max_l), dtype=torch.long, device=device)
        for bi, s in enumerate(seqs):
            inp[bi, max_l - len(s) :] = torch.tensor(s, dtype=torch.long, device=device)
            attn[bi, max_l - len(s) :] = 1
        out = model.generate(
            input_ids=inp,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )
        for bi, it in enumerate(chunk):
            gen_ids = out[bi, max_l:].tolist()
            if eos_id in gen_ids:
                gen_ids = gen_ids[: gen_ids.index(eos_id)]
            text = tok.decode(gen_ids, skip_special_tokens=True)
            ok = _grade_item(text, it, dataset_type)
            seq_len = max(1, len(gen_ids))
            calls = seq_len if mode == "llm_only" else 0
            down_b = seq_len * cu.TOKEN_BITS if mode == "llm_only" else 0
            rec = {
                "idx": it["idx"],
                "ok": bool(ok),
                "len": seq_len,
                "calls": calls,
                "call_rate": calls / seq_len,
                "down_bits": down_b,
                "down_ch_bits": down_b,
                "up_inc_bits": 0,
                "up_cand_bits": 0,
                "mirrored_total_bits": down_b,
                "total_bits": down_b,
                "sit_skipped": 0,
                "k2": 0,
                "k4": 0,
                "k8": 0,
            }
            if "task_id" in it:
                rec["task_id"] = it["task_id"]
            records.append(rec)
        del inp, attn, out
    return records


@torch.inference_mode()
def run_collab_batched(
    items: List[Dict],
    method: str,
    param: float,
    slm,
    llm,
    tok,
    common_vocab: int,
    flag_tbl: cu.TokenFlagTable,
    hook: cu.PenultimateHook,
    device: torch.device,
    router=None,
    direct_router=None,
    s_mean_t: Optional[torch.Tensor] = None,
    s_std_t: Optional[torch.Tensor] = None,
    emb_w: Optional[torch.Tensor] = None,
    sit_tbl: Optional[cu.SITTokenTable] = None,
    beta_adv: float = 0.0,
    c_call: float = 1.0,
    c_bit: float = 0.50,
    dataset_type: str = "gsm8k",
    max_new_tokens: int = 512,
    min_h_gate: float = 0.20,
    batch_size: int = 32,
    seed: int = 42,
    out_fp: Optional[str] = None,
) -> List[Dict]:
    """Left-padding-safe batched SLM decoding with per-item incremental cloud LLM KV-cache."""
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id
    cost_map = {k: step_communication_cost(k, c_call=c_call, c_bit=c_bit) for k in (0, 2, 4, 8)}
    uses_router = method in ("ours_pit_dynk", "trained_s2t_fixed8", "trained_openvocab")
    uses_direct = method == "direct_voi_dynk"

    all_records = []
    fout = open(out_fp, "a", encoding="utf-8") if out_fp else None
    try:
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            bsz = len(chunk)
            seqs = [_build_item_prompt_ids(it, tok, dataset_type) for it in chunk]
            prompt_lens = [len(s) for s in seqs]
            max_l = max(prompt_lens)

            inp = torch.full((bsz, max_l), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((bsz, max_l), dtype=torch.long, device=device)
            for bi, s in enumerate(seqs):
                ln = len(s)
                inp[bi, max_l - ln :] = torch.tensor(s, dtype=torch.long, device=device)
                attn[bi, max_l - ln :] = 1
            pos_ids = (attn.long().cumsum(-1) - 1).clamp(min=0)

            s_out = slm(input_ids=inp, attention_mask=attn, position_ids=pos_ids, use_cache=True)
            slm_past = s_out.past_key_values
            slm_lg = s_out.logits[:, -1, :common_vocab]
            slm_h = hook.h[:, -1, :].float()
            cur_pos = torch.tensor(prompt_lens, dtype=torch.long, device=device)

            fulls = [list(s) for s in seqs]
            gen_ids = [[] for _ in range(bsz)]
            alive = [True] * bsz
            rngs = [np.random.default_rng(seed * 10000 + it["idx"]) for it in chunk]

            llm_pasts = [None] * bsz
            llm_cached_lens = [0] * bsz
            wire_synced_lens = list(prompt_lens)

            num_calls = [0] * bsz
            down_bits = [0] * bsz
            up_inc_bits = [0] * bsz
            up_cand_bits = [0] * bsz
            sit_skipped = [0] * bsz
            k_counts = [{2: 0, 4: 0, 8: 0} for _ in range(bsz)]

            def call_llm_one(bi: int) -> torch.Tensor:
                cur_len = len(fulls[bi])
                delta_wire = max(0, cur_len - wire_synced_lens[bi])
                up_inc_bits[bi] += delta_wire * cu.TOKEN_BITS
                inc = torch.tensor([fulls[bi][llm_cached_lens[bi] : cur_len]], dtype=torch.long, device=device)
                lo = llm(input_ids=inc, past_key_values=llm_pasts[bi], use_cache=True)
                llm_pasts[bi] = lo.past_key_values
                llm_cached_lens[bi] = cur_len
                return lo.logits[0, -1, :common_vocab]

            for t in range(max_new_tokens):
                if not any(alive):
                    break
                lg_f = slm_lg.float()
                log_p = F.log_softmax(lg_f, dim=-1)
                probs = log_p.exp()
                hs = (-(probs * log_p).sum(dim=-1)).tolist()
                tk_p, tk_ids = torch.topk(probs, k=8, dim=-1)
                tk_ids_cpu = tk_ids.tolist()
                tk_p_cpu = tk_p.tolist()

                # Batched edge router inference for alive items passing pre-gate H_t >= h_min
                router_preds = {}
                if uses_router or uses_direct:
                    r_idxs = [bi for bi in range(bsz) if alive[bi] and hs[bi] >= min_h_gate]
                    if r_idxs:
                        h_batch = F.normalize(slm_h[r_idxs], dim=-1)
                        st_list = [
                            flag_tbl.extract_local_stats(t, hs[bi], tk_p_cpu[bi], tk_ids_cpu[bi], max_len=max_new_tokens)
                            for bi in r_idxs
                        ]
                        s_batch = (torch.tensor(st_list, dtype=torch.float32, device=device) - s_mean_t) / s_std_t
                        if uses_router:
                            vc_b, q2_b, q4_b, _, _, _ = router.predict_voi(h_batch, s_batch, beta_adv=beta_adv)
                            for k_i, bi in enumerate(r_idxs):
                                router_preds[bi] = (float(vc_b[k_i].item()), float(q2_b[k_i].item()), float(q4_b[k_i].item()))
                        else:
                            v2_b, v4_b, v8_b = direct_router.predict_direct_voi(h_batch, s_batch)
                            for k_i, bi in enumerate(r_idxs):
                                router_preds[bi] = (float(v2_b[k_i].item()), float(v4_b[k_i].item()), float(v8_b[k_i].item()))

                # Batched KV-cached 8-candidate 1-step forward for SIT-JSD
                jsd_results = {}
                if method == "sit_jsd_dynk":
                    j_idxs = [bi for bi in range(bsz) if alive[bi] and hs[bi] >= param]
                    if j_idxs:
                        m_cnt = len(j_idxs)
                        rep_idx = torch.tensor([bi for bi in j_idxs for _ in range(8)], dtype=torch.long, device=device)
                        cand_tok = tk_ids[j_idxs].reshape(m_cnt * 8, 1)
                        cache_m = DynamicCache()
                        for li, layer in enumerate(slm_past.layers):
                            cache_m.update(
                                layer.keys.index_select(0, rep_idx),
                                layer.values.index_select(0, rep_idx),
                                li,
                            )
                        attn_m = torch.cat(
                            [attn.index_select(0, rep_idx), torch.ones((m_cnt * 8, 1), dtype=torch.long, device=device)],
                            dim=1,
                        )
                        pos_m = cur_pos.index_select(0, rep_idx).unsqueeze(1)
                        h_out = slm.model(
                            input_ids=cand_tok,
                            attention_mask=attn_m,
                            position_ids=pos_m,
                            past_key_values=cache_m,
                            output_hidden_states=True,
                            use_cache=False,
                        )
                        h_raw = h_out.hidden_states[-2][:, -1, :].float().view(m_cnt, 8, -1)
                        lg_next = slm.lm_head(h_out.last_hidden_state[:, -1, :])[:, :common_vocab].view(m_cnt, 8, -1)
                        jsd_mats = cu.exact_pairwise_jsd_batch(lg_next)
                        h_cen = h_raw - h_raw.mean(dim=1, keepdim=True)
                        hv_cen = F.normalize(h_cen, dim=-1)
                        cen_mats = torch.bmm(hv_cen, hv_cen.transpose(1, 2)).cpu().numpy()
                        for m_i, bi in enumerate(j_idxs):
                            jsd_results[bi] = (jsd_mats[m_i], cen_mats[m_i])
                        del cache_m, h_out, h_raw, lg_next, attn_m, pos_m

                nxt_ids = []
                for bi in range(bsz):
                    if not alive[bi]:
                        nxt_ids.append(pad_id)
                        continue
                    yt = tk_ids_cpu[bi][0]
                    h_full = hs[bi]

                    if method == "random_cit":
                        if rngs[bi].random() < param:
                            llm_lg = call_llm_one(bi)
                            yt = int(torch.argmax(llm_lg).item())
                            num_calls[bi] += 1
                            down_bits[bi] += cu.TOKEN_BITS
                            wire_synced_lens[bi] = len(fulls[bi]) + 1

                    elif method == "entropy_takeover":
                        if h_full >= param:
                            llm_lg = call_llm_one(bi)
                            yt = int(torch.argmax(llm_lg).item())
                            num_calls[bi] += 1
                            down_bits[bi] += cu.TOKEN_BITS
                            wire_synced_lens[bi] = len(fulls[bi]) + 1

                    elif method == "s2t_fixed8":
                        if h_full >= param:
                            cands = tk_ids_cpu[bi][:8]
                            llm_lg = call_llm_one(bi)
                            yt = cands[int(torch.argmax(llm_lg[cands]).item())]
                            num_calls[bi] += 1
                            down_bits[bi] += 3
                            up_cand_bits[bi] += 8 * cu.TOKEN_BITS
                            k_counts[bi][8] += 1
                            wire_synced_lens[bi] = len(fulls[bi]) + 1

                    elif method == "raw_dynk":
                        if h_full >= param:
                            k_act = cu.choose_adaptive_k_power2(tk_p_cpu[bi], mass_target=0.85, max_k=8)
                            cands = tk_ids_cpu[bi][:k_act]
                            llm_lg = call_llm_one(bi)
                            yt = cands[int(torch.argmax(llm_lg[cands]).item())]
                            num_calls[bi] += 1
                            down_bits[bi] += max(1, math.ceil(math.log2(k_act)))
                            up_cand_bits[bi] += k_act * cu.TOKEN_BITS + 2
                            k_counts[bi][2 if k_act <= 2 else (4 if k_act <= 4 else 8)] += 1
                            wire_synced_lens[bi] = len(fulls[bi]) + 1

                    elif method == "trained_openvocab":
                        if bi in router_preds:
                            vc, _, _ = router_preds[bi]
                            if (vc - param * 2.5) > 0.0:
                                llm_lg = call_llm_one(bi)
                                yt = int(torch.argmax(llm_lg).item())
                                num_calls[bi] += 1
                                down_bits[bi] += cu.TOKEN_BITS
                                wire_synced_lens[bi] = len(fulls[bi]) + 1

                    elif method == "trained_s2t_fixed8":
                        if bi in router_preds:
                            vc, _, _ = router_preds[bi]
                            if (vc - param * cost_map[8]) > 0.0:
                                cands = tk_ids_cpu[bi][:8]
                                llm_lg = call_llm_one(bi)
                                yt = cands[int(torch.argmax(llm_lg[cands]).item())]
                                num_calls[bi] += 1
                                down_bits[bi] += 3
                                up_cand_bits[bi] += 8 * cu.TOKEN_BITS
                                k_counts[bi][8] += 1
                                wire_synced_lens[bi] = len(fulls[bi]) + 1

                    elif method == "direct_voi_dynk":
                        if bi in router_preds:
                            v2, v4, v8 = router_preds[bi]
                            utils = {
                                0: 0.0,
                                2: v2 - param * cost_map[2],
                                4: v4 - param * cost_map[4],
                                8: v8 - param * cost_map[8],
                            }
                            k_act = max(utils, key=utils.get)
                            if k_act > 0:
                                cands = tk_ids_cpu[bi][:k_act]
                                llm_lg = call_llm_one(bi)
                                yt = cands[int(torch.argmax(llm_lg[cands]).item())]
                                num_calls[bi] += 1
                                down_bits[bi] += 1 if k_act == 2 else (2 if k_act == 4 else 3)
                                up_cand_bits[bi] += k_act * cu.TOKEN_BITS + 2
                                k_counts[bi][k_act] += 1
                                wire_synced_lens[bi] = len(fulls[bi]) + 1

                    elif method == "ours_pit_dynk":
                        if bi in router_preds:
                            vc, q2f, q4f = router_preds[bi]
                            k_act = select_dynamic_k(vc, q2f, q4f, lam=param, c_call=c_call, c_bit=c_bit)
                            if k_act > 0:
                                cands = tk_ids_cpu[bi][:k_act]
                                llm_lg = call_llm_one(bi)
                                yt = cands[int(torch.argmax(llm_lg[cands]).item())]
                                num_calls[bi] += 1
                                down_bits[bi] += 1 if k_act == 2 else (2 if k_act == 4 else 3)
                                up_cand_bits[bi] += k_act * cu.TOKEN_BITS + 2
                                k_counts[bi][k_act] += 1
                                wire_synced_lens[bi] = len(fulls[bi]) + 1

                    elif method in ("sit_emb_dynk", "sit_jsd_dynk"):
                        if h_full >= param:
                            ev = emb_w[tk_ids_cpu[bi]]
                            emb_mat = (ev @ ev.T).cpu().numpy()
                            if method == "sit_emb_dynk":
                                groups = cu.sit_cluster_emb(tk_ids_cpu[bi], tk_p_cpu[bi], emb_mat, sit_tbl, emb_th=0.55)
                            else:
                                jsd_mat, cen_mat = jsd_results[bi]
                                groups = cu.sit_cluster_jsd(tk_ids_cpu[bi], tk_p_cpu[bi], jsd_mat, cen_mat, emb_mat, sit_tbl)
                            raw_t8 = sum(p * math.log(p + 1e-12) for p in tk_p_cpu[bi])
                            sem_t8 = sum(g["prob"] * math.log(g["prob"] + 1e-12) for g in groups)
                            h_sem = h_full + raw_t8 - sem_t8
                            if len(groups) <= 1 or h_sem < param:
                                yt = tk_ids_cpu[bi][0]
                                sit_skipped[bi] += 1
                            else:
                                g_probs = [g["prob"] for g in groups]
                                k_act = cu.choose_adaptive_k_power2(g_probs, mass_target=0.85, max_k=len(groups))
                                cands = [groups[i]["rep_id"] for i in range(k_act)]
                                llm_lg = call_llm_one(bi)
                                yt = cands[int(torch.argmax(llm_lg[cands]).item())]
                                num_calls[bi] += 1
                                down_bits[bi] += max(1, math.ceil(math.log2(k_act)))
                                up_cand_bits[bi] += k_act * cu.TOKEN_BITS + 2
                                k_counts[bi][2 if k_act <= 2 else (4 if k_act <= 4 else 8)] += 1
                                wire_synced_lens[bi] = len(fulls[bi]) + 1
                    else:
                        raise ValueError(f"Unsupported collaborative method: {method}")

                    gen_ids[bi].append(yt)
                    fulls[bi].append(yt)
                    if yt == eos_id:
                        alive[bi] = False
                        llm_pasts[bi] = None
                    nxt_ids.append(yt)

                if not any(alive):
                    break
                nxt_t = torch.tensor(nxt_ids, dtype=torch.long, device=device).unsqueeze(1)
                alive_col = torch.tensor([1 if a else 0 for a in alive], dtype=torch.long, device=device).unsqueeze(1)
                attn = torch.cat([attn, alive_col], dim=1)
                step_pos = cur_pos.unsqueeze(1)
                cur_pos = cur_pos + alive_col.squeeze(1)
                s_out = slm(
                    input_ids=nxt_t,
                    attention_mask=attn,
                    position_ids=step_pos,
                    past_key_values=slm_past,
                    use_cache=True,
                )
                slm_past = s_out.past_key_values
                slm_lg = s_out.logits[:, -1, :common_vocab]
                slm_h = hook.h[:, -1, :].float()

            del slm_past, llm_pasts
            is_dyn = method in ("ours_pit_dynk", "direct_voi_dynk", "raw_dynk", "sit_emb_dynk", "sit_jsd_dynk")
            for bi, it in enumerate(chunk):
                g_clean = [x for x in gen_ids[bi] if x != eos_id]
                text = tok.decode(g_clean, skip_special_tokens=True)
                ok = _grade_item(text, it, dataset_type)
                seq_len = max(1, len(g_clean))
                mirrored_total = down_bits[bi] + up_inc_bits[bi] + (2 * num_calls[bi] if is_dyn else 0)
                rec = {
                    "idx": it["idx"],
                    "ok": bool(ok),
                    "len": seq_len,
                    "calls": num_calls[bi],
                    "call_rate": num_calls[bi] / seq_len,
                    "down_bits": down_bits[bi],
                    "down_ch_bits": down_bits[bi],
                    "up_inc_bits": up_inc_bits[bi],
                    "up_cand_bits": up_cand_bits[bi],
                    "mirrored_total_bits": mirrored_total,
                    "total_bits": down_bits[bi] + up_inc_bits[bi] + up_cand_bits[bi],
                    "sit_skipped": sit_skipped[bi],
                    "k2": k_counts[bi][2],
                    "k4": k_counts[bi][4],
                    "k8": k_counts[bi][8],
                }
                if "task_id" in it:
                    rec["task_id"] = it["task_id"]
                all_records.append(rec)
                if fout is not None:
                    fout.write(json.dumps(rec) + "\n")
            if fout is not None:
                fout.flush()
    finally:
        if fout is not None:
            fout.close()
    return all_records


@torch.inference_mode()
def run_online_dual_stream(
    tag: str,
    items: List[Dict],
    slm,
    llm,
    tok,
    common_vocab: int,
    flag_tbl: cu.TokenFlagTable,
    hook: cu.PenultimateHook,
    device: torch.device,
    router,
    s_mean_t: torch.Tensor,
    s_std_t: torch.Tensor,
    target_b: float,
    eta: float,
    lam_init: float,
    fixed_lam: bool = False,
    budget_schedule=None,
    beta_adv: float = 0.0,
    c_call: float = 1.0,
    c_bit: float = 0.50,
    min_h_gate: float = 0.20,
    out_fp: Optional[str] = None,
) -> List[Dict]:
    """Algorithm 1: Strictly sequential (batch size = 1) online primal-dual control stream."""
    eos_id = tok.eos_token_id
    lam_online = float(lam_init)
    cum_cost = 0.0
    cum_steps = 0

    if out_fp and os.path.exists(out_fp):
        existing = [json.loads(line) for line in open(out_fp, encoding="utf-8") if line.strip()]
        if len(existing) == len(items):
            print(f"[SKIP] {tag} already complete ({len(existing)}/{len(items)}).", flush=True)
            return existing
        os.remove(out_fp)

    fout = open(out_fp, "w", encoding="utf-8") if out_fp else None
    records = []
    t0 = time.time()

    try:
        for pos_i, it in enumerate(items):
            q_idx = it["idx"]
            ds_type = it["ds_type"]
            max_new = it["max_new"]

            cur_b = float(target_b)
            if budget_schedule is not None:
                for start_i, b_val in budget_schedule:
                    if pos_i >= start_i:
                        cur_b = float(b_val)

            prompt_ids = cu.build_prompt_ids(it["question"], tok, ds_type).to(device)
            prompt_len = prompt_ids.shape[1]

            full_list = prompt_ids[0].tolist()
            gen_ids = []
            num_calls = 0
            down_bits = 0
            up_inc_bits = 0
            up_cand_bits = 0
            q_cost = 0.0
            k_hist = {0: 0, 2: 0, 4: 0, 8: 0}
            lam_start = lam_online

            llm_past = None
            llm_cached_len = 0
            wire_synced_len = prompt_len

            def call_llm_logits() -> torch.Tensor:
                nonlocal llm_past, llm_cached_len, up_inc_bits
                cur_len = len(full_list)
                delta_wire = max(0, cur_len - wire_synced_len)
                up_inc_bits += delta_wire * cu.TOKEN_BITS
                inc = torch.tensor([full_list[llm_cached_len:cur_len]], dtype=torch.long, device=device)
                lo = llm(input_ids=inc, past_key_values=llm_past, use_cache=True)
                llm_past = lo.past_key_values
                llm_cached_len = cur_len
                return lo.logits[0, -1, :common_vocab]

            s_out = slm(input_ids=prompt_ids, use_cache=True)
            slm_past = s_out.past_key_values
            slm_lg = s_out.logits[0, -1, :common_vocab]
            slm_h = hook.h[0, -1, :].float()

            for t in range(max_new):
                lg_f = slm_lg.float()
                log_p = F.log_softmax(lg_f, dim=-1)
                probs = log_p.exp()
                h_full = float(-(probs * log_p).sum().item())
                tk_p, tk_ids = torch.topk(probs, k=8)
                tk_ids_l = tk_ids.tolist()
                tk_p_l = [float(x) for x in tk_p.tolist()]
                yt = tk_ids_l[0]

                k_act = 0
                if h_full >= min_h_gate:
                    st = flag_tbl.extract_local_stats(t, h_full, tk_p_l, tk_ids_l, max_len=max_new)
                    h_in = F.normalize(slm_h, dim=-1).unsqueeze(0)
                    s_in = (torch.tensor(st, dtype=torch.float32, device=device).unsqueeze(0) - s_mean_t) / s_std_t
                    vc, q2, q4, _, _, _ = router.predict_voi(h_in, s_in, beta_adv=beta_adv)
                    k_act = select_dynamic_k(
                        float(vc.item()),
                        float(q2.item()),
                        float(q4.item()),
                        lam=lam_online,
                        c_call=c_call,
                        c_bit=c_bit,
                    )

                k_hist[k_act] += 1
                step_cost = step_communication_cost(k_act, c_call=c_call, c_bit=c_bit)
                if k_act > 0:
                    cands = tk_ids_l[:k_act]
                    llm_lg = call_llm_logits()
                    yt = cands[int(torch.argmax(llm_lg[cands]).item())]
                    num_calls += 1
                    down_bits += 1 if k_act == 2 else (2 if k_act == 4 else 3)
                    up_cand_bits += k_act * cu.TOKEN_BITS + 2
                    wire_synced_len = len(full_list) + 1

                q_cost += step_cost
                cum_cost += step_cost
                cum_steps += 1
                if not fixed_lam:
                    lam_online = max(0.0, min(0.0800, lam_online + eta * (step_cost - cur_b)))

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
            g_clean = [x for x in gen_ids if x != eos_id]
            text = tok.decode(g_clean, skip_special_tokens=True)
            ok = _grade_item(text, it, ds_type)
            seq_len = max(1, len(g_clean))
            rec = {
                "pos": pos_i,
                "idx": q_idx,
                "ds_type": ds_type,
                "target_b": cur_b,
                "ok": bool(ok),
                "len": seq_len,
                "calls": num_calls,
                "call_rate": num_calls / seq_len,
                "down_bits": down_bits,
                "up_inc_bits": up_inc_bits,
                "up_cand_bits": up_cand_bits,
                "mirrored_total_bits": down_bits + up_inc_bits + 2 * num_calls,
                "total_bits": down_bits + up_inc_bits + up_cand_bits,
                "q_cost": round(q_cost, 4),
                "q_cost_per_tok": round(q_cost / seq_len, 5),
                "running_avg_cost": round(cum_cost / max(1, cum_steps), 5),
                "lam_start": round(lam_start, 6),
                "lam_end": round(lam_online, 6),
                "k2": k_hist[2],
                "k4": k_hist[4],
                "k8": k_hist[8],
            }
            records.append(rec)
            if fout is not None:
                fout.write(json.dumps(rec) + "\n")
                if (pos_i + 1) % 25 == 0 or pos_i == len(items) - 1:
                    fout.flush()
            if (pos_i + 1) % 200 == 0:
                acc_so_far = float(np.mean([r["ok"] for r in records]) * 100.0)
                print(
                    f"[{tag}] {pos_i + 1}/{len(items)} ({time.time() - t0:.0f}s) | "
                    f"Acc={acc_so_far:.1f}% | RunC={rec['running_avg_cost']:.4f} (B={cur_b:.2f}) | lam={lam_online:.5f}",
                    flush=True,
                )
    finally:
        if fout is not None:
            fout.close()

    acc_all = float(np.mean([r["ok"] for r in records]) * 100.0)
    real_c = records[-1]["running_avg_cost"]
    print(
        f"[DONE] {tag} in {time.time() - t0:.1f}s -> "
        f"N={len(records)}, Acc={acc_all:.2f}%, RunC={real_c:.4f}, FinalLam={lam_online:.5f}",
        flush=True,
    )
    return records
