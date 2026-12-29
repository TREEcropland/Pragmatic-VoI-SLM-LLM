#!/usr/bin/env python3
"""Stage 2: Train FactorizedPITRouter and DirectVoIRouter (ablation) on isolated GSM8K train shards.

Implements Section IV-B of the paper:
  - Strictly question-level 85% / 15% train / validation split (zero test overlap)
  - Branch A (Call-Value Head): joint BCE on rescue (+1), harm (-1), auxiliary disagreement (0.35),
    and Smooth-L1 on log1p cloud log-likelihood advantage (0.25)
  - Branch B (Monotonic Coverage Head): BCE on q_{t,4} and q_{t,2|4} trained on cloud-divergent steps
  - Validation-only calibration of beta_adv and latency benchmarking
"""

import argparse
import glob
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from pit_collab.router import DirectVoIRouter, FactorizedPITRouter


def simple_auroc(y_true, y_score) -> float:
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_true == 1
    neg = y_true == 0
    n_pos, n_neg = pos.sum(), neg.sum()
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    _, inv, cnts = np.unique(y_score, return_inverse=True, return_counts=True)
    if np.any(cnts > 1):
        for val_idx in np.where(cnts > 1)[0]:
            m = inv == val_idx
            ranks[m] = ranks[m].mean()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def load_shards(data_dir: str):
    h_all, s_all, meta_all = [], [], []
    shard_files = sorted(glob.glob(os.path.join(data_dir, "pit_shard_w*.npz")))
    if not shard_files:
        raise FileNotFoundError(f"No pit_shard_w*.npz shards found under {data_dir}")
    for sf in shard_files:
        wid = os.path.basename(sf).replace("pit_shard_w", "").replace(".npz", "")
        mf = os.path.join(data_dir, f"pit_meta_w{wid}.jsonl")
        z = np.load(sf)
        ms = [json.loads(line) for line in open(mf, encoding="utf-8") if line.strip()]
        h_all.append(z["h"].astype(np.float32))
        s_all.append(z["stats"].astype(np.float32))
        meta_all.extend(ms)
    return np.concatenate(h_all, axis=0), np.concatenate(s_all, axis=0), meta_all


def main():
    p = argparse.ArgumentParser(description="Stage 2: Train FactorizedPITRouter and DirectVoIRouter.")
    p.add_argument("--data_dir", default="outputs/pit_train_1800_0.5b_7b", help="Directory containing Stage 1 shards.")
    p.add_argument("--out_dir", default="checkpoints/pit_0.5b_7b", help="Output directory for trained router checkpoints.")
    p.add_argument("--val_frac", type=float, default=0.15)
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    h_mat, s_mat, meta = load_shards(args.data_dir)
    q_ids = sorted(set(m["q_idx"] for m in meta))
    rng = random.Random(args.seed)
    rng.shuffle(q_ids)
    n_val_q = max(1, int(len(q_ids) * args.val_frac))
    val_q_set = set(q_ids[:n_val_q])

    tr_idx = np.array([i for i, m in enumerate(meta) if m["q_idx"] not in val_q_set])
    va_idx = np.array([i for i, m in enumerate(meta) if m["q_idx"] in val_q_set])

    s_mean = s_mat[tr_idx].mean(axis=0)
    s_std = s_mat[tr_idx].std(axis=0) + 1e-6
    s_tr = (s_mat[tr_idx] - s_mean) / s_std
    s_va = (s_mat[va_idx] - s_mean) / s_std
    h_tr, h_va = h_mat[tr_idx], h_mat[va_idx]

    def extract_y(idxs):
        ms = [meta[i] for i in idxs]
        res_all = np.array([[int(m["d2"] == 1), int(m["d4"] == 1), int(m["d8"] == 1)] for m in ms], dtype=np.float32)
        harm_all = np.array([[int(m["d2"] == -1), int(m["d4"] == -1), int(m["d8"] == -1)] for m in ms], dtype=np.float32)
        dis8 = np.array([int(m["dis8"]) for m in ms], dtype=np.float32)
        adv8 = np.array([float(m["adv8"]) for m in ms], dtype=np.float32)
        in4 = np.array([int((m["adv8"] - m["adv4"]) < 1e-3) for m in ms], dtype=np.float32)
        in2 = np.array([int((m["adv8"] - m["adv2"]) < 1e-3) for m in ms], dtype=np.float32)
        d_all = np.array([[m["d2"], m["d4"], m["d8"]] for m in ms], dtype=np.float32)
        return dict(
            res_all=res_all,
            harm_all=harm_all,
            res8=res_all[:, 2],
            harm8=harm_all[:, 2],
            dis8=dis8,
            adv8=adv8,
            in4=in4,
            in2=in2,
            d_all=d_all,
        )

    y_tr = extract_y(tr_idx)
    y_va = extract_y(va_idx)
    dis_tr_m = y_tr["dis8"] > 0.5
    dis_va_m = y_va["dis8"] > 0.5

    print(f"Questions: total={len(q_ids)} | train={len(q_ids) - n_val_q} | val={n_val_q}")
    print(f"Samples:   train={len(tr_idx)} ({int(dis_tr_m.sum())} divergent, +1={int(y_tr['res8'].sum())}, -1={int(y_tr['harm8'].sum())})")
    print(f"           val  ={len(va_idx)} ({int(dis_va_m.sum())} divergent, +1={int(y_va['res8'].sum())}, -1={int(y_va['harm8'].sum())})")

    # 1. Train FactorizedPITRouter
    model = FactorizedPITRouter(h_mat.shape[1], s_mat.shape[1], hid=64, dropout=0.30).to(device)
    n_params_fact = sum(p.numel() for p in model.parameters())
    print(f"\nFactorizedPITRouter params: {n_params_fact:,} (h_dim={h_mat.shape[1]}, s_dim={s_mat.shape[1]})")

    opt_v = torch.optim.AdamW(
        list(model.v_h.parameters())
        + list(model.v_s.parameters())
        + list(model.v_trunk.parameters())
        + list(model.head_res8.parameters())
        + list(model.head_harm8.parameters())
        + list(model.head_dis8.parameters())
        + list(model.head_adv8.parameters()),
        lr=1e-3,
        weight_decay=2e-2,
    )
    sched_v = torch.optim.lr_scheduler.CosineAnnealingLR(opt_v, T_max=args.epochs)
    dl_v = DataLoader(
        TensorDataset(
            torch.from_numpy(h_tr),
            torch.from_numpy(s_tr),
            torch.from_numpy(y_tr["res8"]),
            torch.from_numpy(y_tr["harm8"]),
            torch.from_numpy(y_tr["dis8"]),
            torch.from_numpy(y_tr["adv8"]),
        ),
        batch_size=256,
        shuffle=True,
    )

    h_va_t = torch.from_numpy(h_va).to(device)
    s_va_t = torch.from_numpy(s_va).to(device)
    y_va_res = torch.from_numpy(y_va["res8"]).to(device)
    y_va_harm = torch.from_numpy(y_va["harm8"]).to(device)
    y_va_dis = torch.from_numpy(y_va["dis8"]).to(device)

    best_vl, best_v_state = float("inf"), None
    for _ in range(args.epochs):
        model.train()
        for bh, bs, bres, bharm, bdis, badv in dl_v:
            bh, bs = bh.to(device), bs.to(device)
            bres, bharm, bdis, badv = bres.to(device), bharm.to(device), bdis.to(device), badv.to(device)
            r8, h8, d8, a8 = model.forward_value(bh, bs)
            loss = (
                F.binary_cross_entropy_with_logits(r8, bres)
                + F.binary_cross_entropy_with_logits(h8, bharm)
                + 0.35 * F.binary_cross_entropy_with_logits(d8, bdis)
                + 0.25 * F.smooth_l1_loss(a8, torch.log1p(badv))
            )
            opt_v.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_v.step()
        sched_v.step()
        model.eval()
        with torch.no_grad():
            r8, h8, d8, _ = model.forward_value(h_va_t, s_va_t)
            vl = (
                F.binary_cross_entropy_with_logits(r8, y_va_res)
                + F.binary_cross_entropy_with_logits(h8, y_va_harm)
                + 0.35 * F.binary_cross_entropy_with_logits(d8, y_va_dis)
            ).item()
            if vl < best_vl:
                best_vl = vl
                best_v_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_v_state)

    # Branch B: Monotonic Conditional Coverage (q4, q2|4) on cloud-divergent steps
    opt_q = torch.optim.AdamW(
        list(model.q_h.parameters())
        + list(model.q_s.parameters())
        + list(model.q_trunk.parameters())
        + list(model.head_q4.parameters())
        + list(model.head_q2_given_4.parameters()),
        lr=1.5e-3,
        weight_decay=2e-2,
    )
    sched_q = torch.optim.lr_scheduler.CosineAnnealingLR(opt_q, T_max=args.epochs)
    dl_q = DataLoader(
        TensorDataset(
            torch.from_numpy(h_tr[dis_tr_m]),
            torch.from_numpy(s_tr[dis_tr_m]),
            torch.from_numpy(y_tr["in4"][dis_tr_m]),
            torch.from_numpy(y_tr["in2"][dis_tr_m]),
        ),
        batch_size=128,
        shuffle=True,
    )

    h_va_d = torch.from_numpy(h_va[dis_va_m]).to(device)
    s_va_d = torch.from_numpy(s_va[dis_va_m]).to(device)
    y_va_in4 = torch.from_numpy(y_va["in4"][dis_va_m]).to(device)
    y_va_in2 = torch.from_numpy(y_va["in2"][dis_va_m]).to(device)

    best_ql, best_q_state = float("inf"), None
    for _ in range(args.epochs):
        model.train()
        for bh, bs, bin4, bin2 in dl_q:
            bh, bs, bin4, bin2 = bh.to(device), bs.to(device), bin4.to(device), bin2.to(device)
            lg_q4, lg_q2_g4 = model.forward_coverage(bh, bs)
            loss_q4 = F.binary_cross_entropy_with_logits(lg_q4, bin4)
            m4 = bin4 > 0.5
            loss_q2 = F.binary_cross_entropy_with_logits(lg_q2_g4[m4], bin2[m4]) if m4.any() else 0.0
            loss = loss_q4 + loss_q2
            opt_q.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_q.step()
        sched_q.step()
        model.eval()
        with torch.no_grad():
            lg_q4, lg_q2_g4 = model.forward_coverage(h_va_d, s_va_d)
            m4 = y_va_in4 > 0.5
            ql = (
                F.binary_cross_entropy_with_logits(lg_q4, y_va_in4)
                + F.binary_cross_entropy_with_logits(lg_q2_g4[m4], y_va_in2[m4])
            ).item()
            if ql < best_ql:
                best_ql = ql
                best_q_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_q_state)

    # 2. Train DirectVoIRouter (Ablation without Eq. (12) factorization)
    direct = DirectVoIRouter(h_mat.shape[1], s_mat.shape[1], hid=80, dropout=0.30).to(device)
    n_params_dir = sum(p.numel() for p in direct.parameters())
    print(f"DirectVoIRouter params:     {n_params_dir:,}")

    opt_d = torch.optim.AdamW(direct.parameters(), lr=1e-3, weight_decay=2e-2)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.epochs)
    dl_d = DataLoader(
        TensorDataset(
            torch.from_numpy(h_tr),
            torch.from_numpy(s_tr),
            torch.from_numpy(y_tr["res_all"]),
            torch.from_numpy(y_tr["harm_all"]),
        ),
        batch_size=256,
        shuffle=True,
    )
    y_va_ra = torch.from_numpy(y_va["res_all"]).to(device)
    y_va_ha = torch.from_numpy(y_va["harm_all"]).to(device)

    best_dl, best_d_state = float("inf"), None
    for _ in range(args.epochs):
        direct.train()
        for bh, bs, bra, bha in dl_d:
            bh, bs, bra, bha = bh.to(device), bs.to(device), bra.to(device), bha.to(device)
            lr_out, lh_out = direct(bh, bs)
            loss = F.binary_cross_entropy_with_logits(lr_out, bra) + F.binary_cross_entropy_with_logits(lh_out, bha)
            opt_d.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(direct.parameters(), 1.0)
            opt_d.step()
        sched_d.step()
        direct.eval()
        with torch.no_grad():
            lr_out, lh_out = direct(h_va_t, s_va_t)
            dl_val = (
                F.binary_cross_entropy_with_logits(lr_out, y_va_ra)
                + F.binary_cross_entropy_with_logits(lh_out, y_va_ha)
            ).item()
            if dl_val < best_dl:
                best_dl = dl_val
                best_d_state = {k: v.detach().cpu().clone() for k, v in direct.state_dict().items()}
    direct.load_state_dict(best_d_state)

    # 3. Strictly validation-only calibration of beta_adv
    model.eval()
    direct.eval()
    with torch.no_grad():
        v_pure, q2, q4, p_res, p_harm, a8 = model.predict_voi(h_va_t, s_va_t, beta_adv=0.0)
        v_pure, q2, q4 = v_pure.cpu().numpy(), q2.cpu().numpy(), q4.cpu().numpy()
        p_res, p_harm, a8 = p_res.cpu().numpy(), p_harm.cpu().numpy(), a8.cpu().numpy()

    true_d = y_va["d_all"]
    h_raw = s_mat[va_idx, 0]

    auroc_res = simple_auroc(y_va["res8"], p_res)
    auroc_ent = simple_auroc(y_va["res8"], h_raw)
    auroc_harm = simple_auroc(y_va["harm8"], p_harm)
    auroc_voi = simple_auroc(y_va["res8"], v_pure)
    auroc_q2 = simple_auroc(y_va["in2"][dis_va_m], q2[dis_va_m])
    auroc_q4 = simple_auroc(y_va["in4"][dis_va_m], q4[dis_va_m])
    print(f"\n=== HELD-OUT {n_val_q}-QUESTION VAL METRICS (N_val={len(va_idx)}) ===")
    print(f"Branch A: AUROC(rescue_8)={auroc_res:.4f} vs RawEntropy={auroc_ent:.4f} | AUROC(harm_8)={auroc_harm:.4f} | AUROC(V_pure)={auroc_voi:.4f}")
    print(f"Branch B: AUROC(in2|dis8)={auroc_q2:.4f} | AUROC(in4|dis8)={auroc_q4:.4f}")

    best_beta, best_beta_score = 0.0, -1e9
    for beta in (0.0, 0.002, 0.005, 0.008, 0.012, 0.020):
        v_b = (p_res - p_harm) + beta * a8 * (1.0 - p_harm)
        gains = [float(true_d[np.argsort(-v_b)[: max(1, int(len(v_b) * pct / 100))], 2].sum()) for pct in (5, 10, 20, 35)]
        score = 0.30 * gains[0] + 0.30 * gains[1] + 0.25 * gains[2] + 0.15 * gains[3]
        if score > best_beta_score:
            best_beta_score = score
            best_beta = beta
    print(f"Selected beta_adv = {best_beta:.3f} (strictly on held-out validation split)")

    # Quick single-token latency benchmark
    h1 = torch.randn(1, h_mat.shape[1], device=device)
    s1 = torch.randn(1, s_mat.shape[1], device=device)
    with torch.inference_mode():
        for _ in range(100):
            model.predict_voi(h1, s1, beta_adv=best_beta)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(2000):
            model.predict_voi(h1, s1, beta_adv=best_beta)
        if device == "cuda":
            torch.cuda.synchronize()
        router_ms = (time.perf_counter() - t0) * 1000.0 / 2000.0

    c_call, c_bit = 1.0, 0.50
    torch.save(
        {
            "s_mean": s_mean.tolist(),
            "s_std": s_std.tolist(),
            "h_dim": int(h_mat.shape[1]),
            "s_dim": int(s_mat.shape[1]),
            "state_dict": model.state_dict(),
            "c_call": c_call,
            "c_bit": c_bit,
            "beta_adv": best_beta,
            "n_params": n_params_fact,
            "router_ms": router_ms,
        },
        os.path.join(args.out_dir, "factorized_pit_router.pt"),
    )
    torch.save(
        {
            "s_mean": s_mean.tolist(),
            "s_std": s_std.tolist(),
            "h_dim": int(h_mat.shape[1]),
            "s_dim": int(s_mat.shape[1]),
            "state_dict": direct.state_dict(),
            "c_call": c_call,
            "c_bit": c_bit,
            "n_params": n_params_dir,
        },
        os.path.join(args.out_dir, "direct_voi_router.pt"),
    )

    report = {
        "n_questions_total": len(q_ids),
        "n_questions_train": len(q_ids) - n_val_q,
        "n_questions_val": n_val_q,
        "n_samples_train": int(len(tr_idx)),
        "n_samples_val": int(len(va_idx)),
        "auroc_rescue8": auroc_res,
        "auroc_raw_entropy": auroc_ent,
        "auroc_harm8": auroc_harm,
        "auroc_voi_pure": auroc_voi,
        "auroc_q2": auroc_q2,
        "auroc_q4": auroc_q4,
        "beta_adv": best_beta,
        "n_params_factorized": n_params_fact,
        "n_params_direct": n_params_dir,
        "router_latency_ms": router_ms,
    }
    with open(os.path.join(args.out_dir, "train_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved checkpoints & report -> {args.out_dir}")


if __name__ == "__main__":
    main()
