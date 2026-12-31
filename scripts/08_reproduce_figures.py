#!/usr/bin/env python3
"""Stage 4: Data integrity verifier, paired McNemar tester, and IEEE publication figure generator.

Supports two execution modes:
  1. Offline instant reproduction (zero GPU, ~3 seconds) from committed summary JSON:
       python scripts/08_reproduce_figures.py \\
           --from-summary results/iotj_master_summary.json \\
           --out-dir outputs/figures
  2. Full 147-configuration raw-JSONL audit (127,684 end-to-end runs) + McNemar tests + figures:
       python scripts/08_reproduce_figures.py \\
           --root outputs \\
           --out-dir outputs/figures
"""

import argparse
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Unified Academic Color Palette (colorblind-friendly, print & grayscale safe)
# ---------------------------------------------------------------------------
C_TEXT = "#1A202C"
C_MUTED = "#4A5568"
C_SLATE_LIGHT = "#B8C4D0"
C_BORDER = "#CBD5E0"
C_DIVIDER = "#94A3B8"

C_CRIMSON = "#C53030"
C_CRIMSON_DARK = "#9B1C1C"
C_CRIMSON_TINT = "#FDEEEE"
C_CRIMSON_BAR = "#B8292F"

C_BLUE = "#1F77B4"
C_BLUE_BAR = "#4A90C4"
C_BLUE_DARK = "#14426B"
C_BLUE_TINT = "#EBF4FC"

C_AMBER = "#D96B0B"
C_AMBER_BAR = "#F0A24B"
C_AMBER_DARK = "#8C3810"
C_AMBER_TINT = "#FFF6EC"

C_GREEN = "#2C9448"
C_GREEN_DARK = "#1E6B33"
C_PLUM = "#7B5EA7"

DOUBLE_COL_W = 7.14  # Exact IEEEtran journal \textwidth (516 pt / 72.27)
SINGLE_COL_W = 3.49  # Exact IEEEtran journal \columnwidth (252 pt / 72.27)


def load_jsonl(fp: str):
    return [json.loads(line) for line in open(fp, encoding="utf-8") if line.strip()]


def verify_jsonl(fp: str, expected_n: int):
    assert os.path.exists(fp), f"Missing required file: {fp}"
    rs = load_jsonl(fp)
    idxs = [r["idx"] for r in rs]
    assert len(rs) == expected_n and len(set(idxs)) == expected_n, (
        f"Integrity fail on {fp}: len={len(rs)}, unique={len(set(idxs))}, expected={expected_n}"
    )
    return rs


def compute_stats(rs, is_dyn: bool = False):
    n = len(rs)
    acc = float(np.mean([r["ok"] for r in rs]) * 100.0)
    ci95 = float(1.96 * math.sqrt((acc / 100.0) * (1.0 - acc / 100.0) / max(1, n)) * 100.0)
    cr = float(np.mean([r["call_rate"] for r in rs]) * 100.0)
    calls = float(np.mean([r["calls"] for r in rs]))
    lens = float(np.mean([r["len"] for r in rs]))
    db = float(np.mean([r.get("down_bits", r.get("down_ch_bits", 0)) for r in rs]))
    up_inc = float(np.mean([r.get("up_inc_bits", 0) for r in rs]))
    up_cand = float(np.mean([r.get("up_cand_bits", 0) for r in rs]))
    if "mirrored_total_bits" in rs[0]:
        mir_tb = float(np.mean([r["mirrored_total_bits"] for r in rs]))
    else:
        mir_tb = float(
            np.mean(
                [
                    r.get("down_bits", r.get("down_ch_bits", 0))
                    + r.get("up_inc_bits", 0)
                    + (2 * r["calls"] if is_dyn else 0)
                    for r in rs
                ]
            )
        )
    priv_tb = float(np.mean([r.get("total_bits", 0) for r in rs]))
    k2 = float(np.mean([r.get("k2", 0) for r in rs]))
    k4 = float(np.mean([r.get("k4", 0) for r in rs]))
    k8 = float(np.mean([r.get("k8", 0) for r in rs]))
    sit_skip = float(np.mean([r.get("sit_skipped", 0) for r in rs]))
    tot_cost = sum(1.0 * r["calls"] + 0.5 * r.get("down_bits", r.get("down_ch_bits", 0)) for r in rs)
    tot_toks = max(1, sum(r["len"] for r in rs))
    avg_step_cost = float(tot_cost / tot_toks)
    return dict(
        n=n,
        acc=acc,
        ci95=ci95,
        cr=cr,
        call_rate=cr,
        calls=calls,
        len=lens,
        down_bits=db,
        up_inc_bits=up_inc,
        up_cand_bits=up_cand,
        mirrored_total_bits=mir_tb,
        private_total_bits=priv_tb,
        avg_step_cost=avg_step_cost,
        k2=k2,
        k4=k4,
        k8=k8,
        sit_skipped=sit_skip,
    )


def mcnemar_test(fp_a: str, fp_b: str):
    ra = {r["idx"]: int(bool(r["ok"])) for r in load_jsonl(fp_a)}
    rb = {r["idx"]: int(bool(r["ok"])) for r in load_jsonl(fp_b)}
    common = sorted(set(ra.keys()) & set(rb.keys()))
    n10 = sum(1 for i in common if ra[i] == 1 and rb[i] == 0)
    n01 = sum(1 for i in common if ra[i] == 0 and rb[i] == 1)
    n = len(common)
    acc_a = sum(ra[i] for i in common) / n * 100.0
    acc_b = sum(rb[i] for i in common) / n * 100.0
    if n10 + n01 == 0:
        return dict(n=n, acc_a=acc_a, acc_b=acc_b, diff=acc_a - acc_b, n10=n10, n01=n01, p=1.0)
    z = max(0.0, (abs(n10 - n01) - 1.0) / math.sqrt(n10 + n01))
    p = math.erfc(z / math.sqrt(2.0))
    return dict(n=n, acc_a=acc_a, acc_b=acc_b, diff=acc_a - acc_b, n10=n10, n01=n01, p=p)


def set_ieee_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.color": C_TEXT,
        "axes.edgecolor": C_TEXT,
        "axes.labelcolor": C_TEXT,
        "xtick.color": C_TEXT,
        "ytick.color": C_TEXT,
        "font.size": 8.5,
        "axes.titlesize": 8.8,
        "axes.titleweight": "bold",
        "axes.titlepad": 5.0,
        "axes.labelsize": 8.5,
        "axes.labelpad": 3.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.8,
        "axes.linewidth": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "lines.linewidth": 1.5,
        "lines.markersize": 4.4,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "xtick.major.width": 0.70,
        "ytick.major.width": 0.70,
        "xtick.major.pad": 3.0,
        "ytick.major.pad": 3.0,
        "patch.linewidth": 0.60,
        "hatch.linewidth": 0.45,
    })


def get_pareto_style(key: str):
    styles = {
        "ours_pit_dynk": dict(
            color=C_CRIMSON, marker="o", ls="-", lw=2.15, ms=5.0,
            markerfacecolor=C_CRIMSON, markeredgecolor="white", markeredgewidth=0.65, zorder=10,
        ),
        "trained_s2t_fixed8": dict(
            color=C_GREEN, marker="D", ls="--", lw=1.45, ms=4.1,
            markerfacecolor=C_GREEN, markeredgecolor="white", markeredgewidth=0.55, zorder=7,
        ),
        "direct_voi_dynk": dict(
            color=C_MUTED, marker="v", ls=":", lw=1.45, ms=4.5,
            markerfacecolor="white", markeredgecolor=C_MUTED, markeredgewidth=1.15, zorder=6,
        ),
        "sit_jsd_dynk": dict(
            color=C_BLUE, marker="^", ls="-.", lw=1.50, ms=4.4,
            markerfacecolor=C_BLUE, markeredgecolor="white", markeredgewidth=0.55, zorder=8,
        ),
        "sit_emb_dynk": dict(
            color=C_BLUE, marker="^", ls="-.", lw=1.50, ms=4.4,
            markerfacecolor="white", markeredgecolor=C_BLUE, markeredgewidth=1.15, zorder=8,
        ),
        "s2t_fixed8": dict(
            color=C_AMBER, marker="s", ls="-.", lw=1.45, ms=4.2,
            markerfacecolor="white", markeredgecolor=C_AMBER, markeredgewidth=1.15, zorder=6,
        ),
        "trained_openvocab": dict(
            color=C_PLUM, marker="P", ls="--", lw=1.35, ms=4.6,
            markerfacecolor=C_PLUM, markeredgecolor="white", markeredgewidth=0.45, zorder=5,
        ),
    }
    return dict(styles[key])


def draw_bound_lines(ax, slm_acc, llm_acc, slm_lbl, llm_lbl, x_text, slm_dy=-3.2, llm_dy=1.0):
    ax.axhline(llm_acc, color=C_GREEN, ls="--", lw=0.95, alpha=0.80, zorder=1)
    ax.text(x_text, llm_acc + llm_dy, llm_lbl, fontsize=7.6, color=C_GREEN_DARK, fontweight="bold", va="bottom", ha="left")
    ax.axhline(slm_acc, color=C_MUTED, ls=":", lw=0.95, alpha=0.85, zorder=1)
    ax.text(x_text, slm_acc + slm_dy, slm_lbl, fontsize=7.6, color=C_MUTED, va="top", ha="left")


def save_fig(fig, out_dir: str, stem: str):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"{stem}.{ext}"), dpi=300)
    plt.close(fig)


def causal_hann_smooth(arr, win: int = 100):
    x = np.asarray(arr, dtype=np.float64)
    w = np.hanning(win + 2)[1:-1]
    w = w / w.sum()
    n_eff = 1.0 / float(np.sum(w ** 2))
    mean = np.convolve(x, w[::-1], mode="valid")
    ex2 = np.convolve(x ** 2, w[::-1], mode="valid")
    sd = np.sqrt(np.maximum(ex2 - mean ** 2, 0.0))
    ci95 = 1.96 * sd / math.sqrt(n_eff)
    xs = np.arange(win, len(x) + 1)
    return xs, mean, ci95


def interp_iso_bits(pts, target_acc: float):
    pts_s = sorted(pts, key=lambda x: x["down_bits"])
    xs = [p["down_bits"] for p in pts_s]
    ys = [p["acc"] for p in pts_s]
    for i in range(len(ys) - 1):
        if ys[i] <= target_acc <= ys[i + 1]:
            t = (target_acc - ys[i]) / max(1e-9, ys[i + 1] - ys[i])
            return xs[i] + t * (xs[i + 1] - xs[i])
    return None


def plot_fig2_diagnostics(diag, gsm, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL_W, 2.58), dpi=300, gridspec_kw={"width_ratios": [1.00, 1.24]})

    ax = axes[0]
    bd = diag["breakdown"]["divergent_forks"]
    cats = ["Rescue\n($\\Delta_t(8)=+1$)", "Pragmatic Equifinality\n($\\Delta_t(8)=0$)", "Harmful\n($\\Delta_t(8)=-1$)"]
    vals = [bd["rescue_pos1_pct"], bd["equiv_zero_pct"], bd["harm_neg1_pct"]]
    cols = [C_GREEN, C_SLATE_LIGHT, C_CRIMSON]
    edge_cols = [C_GREEN_DARK, C_MUTED, C_CRIMSON_DARK]
    hatches = ["", "///", "\\\\\\"]
    for idx, (v, fc, ec, h) in enumerate(zip(vals, cols, edge_cols, hatches)):
        ax.bar(idx, v, width=0.48, color=fc, edgecolor="white", linewidth=0.0, hatch=h, zorder=2)
        ax.bar(idx, v, width=0.48, facecolor="none", edgecolor=ec, linewidth=0.75, zorder=3)
        ax.text(idx, v + 2.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_TEXT)

    by = 97.5
    ax.plot([1.0, 1.0, 2.0, 2.0], [92.8, by, by, 92.8], color=C_AMBER_DARK, lw=1.05, zorder=4)
    ax.plot([2.0, 2.0], [18.5, 92.8], color=C_AMBER_DARK, ls=":", lw=0.90, alpha=0.75, zorder=3)
    ax.text(
        1.50, by + 2.8, "89.97% non-beneficial", ha="center", va="bottom",
        fontsize=8.0, fontweight="bold", color=C_AMBER_DARK,
        bbox=dict(boxstyle="round,pad=0.22", fc=C_AMBER_TINT, ec=C_AMBER, lw=0.65),
    )
    ax.set_xticks(range(3))
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylabel("Cloud-Divergent Steps (%)")
    ax.set_title("(a) Single-Step Task Gain Distribution")
    ax.set_xlim(-0.52, 2.52)
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 25, 50, 75, 100])

    ax = axes[1]
    pts_o = sorted(gsm["ours_pit_dynk"], key=lambda x: x["down_bits"])
    x_pos = np.arange(len(pts_o))
    k2_s = np.array([p["k2"] for p in pts_o])
    k4_s = np.array([p["k4"] for p in pts_o])
    k8_s = np.array([p["k8"] for p in pts_o])
    tot_k = np.maximum(k2_s + k4_s + k8_s, 1e-6)
    p2, p4, p8 = k2_s / tot_k * 100.0, k4_s / tot_k * 100.0, k8_s / tot_k * 100.0

    w = 0.62
    b_k2 = ax.bar(x_pos, p2, width=w, color=C_BLUE_BAR, edgecolor="white", lw=0.65, label="$K_t=2$ (1b)", zorder=2)
    b_k4 = ax.bar(x_pos, p4, width=w, bottom=p2, color=C_AMBER_BAR, edgecolor="white", lw=0.65, hatch="///", label="$K_t=4$ (2b)", zorder=2)
    b_k8 = ax.bar(x_pos, p8, width=w, bottom=p2 + p4, color=C_CRIMSON_BAR, edgecolor="white", lw=0.65, label="$K_t=8$ (3b)", zorder=2)
    ax.bar(x_pos, np.full_like(p2, 100.0), width=w, facecolor="none", edgecolor=C_TEXT, lw=0.60, zorder=3)

    ax.plot([-0.34, 5.34], [79.0, 79.0], color=C_TEXT, ls="--", lw=0.90, zorder=4)
    ax.text(
        2.50, 57.5, "72–79% compressed to 1–2 bits", ha="center", va="center",
        fontsize=7.6, fontweight="bold", color=C_TEXT,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_MUTED, lw=0.65, alpha=0.94), zorder=5,
    )
    ax.text(7.0, p2[7] + p4[7] + p8[7] / 2.0, f"{p8[7]:.0f}%", ha="center", va="center", fontsize=7.6, fontweight="bold", color="white", zorder=5)

    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{p['down_bits']:.0f}" for p in pts_o], fontsize=8.0)
    ax.set_xlabel("Avg. Downlink Bits / Query")
    ax.set_ylabel("Active Cloud Calls (%)")
    ax.set_title("(b) Dynamic Candidate-Size $K_t$ Allocation")
    ax.set_xlim(-0.56, len(pts_o) - 0.44)
    ax.set_ylim(0, 120)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(
        [b_k8, b_k4, b_k2], ["$K_t=8$ (3b)", "$K_t=4$ (2b)", "$K_t=2$ (1b)"],
        loc="upper center", ncol=3, fontsize=7.6, columnspacing=0.90, handlelength=1.15,
        handletextpad=0.35, borderpad=0.26, frameon=True, framealpha=0.97, edgecolor=C_BORDER,
    )

    fig.tight_layout(pad=0.45, w_pad=1.4)
    save_fig(fig, out_dir, "fig2_mechanism_diagnostics")


def plot_fig3_gsm8k_pareto(gsm, out_dir):
    slm_acc = gsm["slm_only"][0]["acc"]
    llm_acc = gsm["llm_only"][0]["acc"]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL_W, 3.25), dpi=300, sharey=True)

    curve_specs = [
        ("ours_pit_dynk", "Ours: Factorized PIT (0–3b)"),
        ("trained_s2t_fixed8", "Trained-S2T ($K=8$, $c_{\\mathrm{bit}}=0$)"),
        ("direct_voi_dynk", "Direct-VoI (No Factorization)"),
        ("sit_jsd_dynk", "SIT-JSD + Dyn-$K$ (SIT, 1–3b)"),
        ("s2t_fixed8", "S2T Fixed $K=8$ (CIT, 3b)"),
    ]
    panel_specs = [
        ("down_bits", "Avg. Downlink Bits / Query (linear scale)", "(a) Accuracy vs. Downlink Bits", (0.0, 212.0), [0, 40, 80, 120, 160, 200]),
        ("call_rate", "Cloud LLM Call Rate (%)", "(b) Accuracy vs. Cloud Call Rate", (0.0, 27.2), [0, 5, 10, 15, 20, 25]),
    ]

    handles, labels = [], []
    for idx_p, (ax, (xkey, xlabel, title, xlim, xticks)) in enumerate(zip(axes, panel_specs)):
        draw_bound_lines(
            ax, slm_acc, llm_acc,
            f"Edge SLM 0.5B ({slm_acc:.1f}%)", f"Cloud LLM 7B ({llm_acc:.1f}%)",
            xlim[0] + 0.025 * (xlim[1] - xlim[0]), slm_dy=-1.2, llm_dy=0.9,
        )
        for mkey, lbl in curve_specs:
            pts = sorted(gsm[mkey], key=lambda x: x[xkey])
            h, = ax.plot([p[xkey] for p in pts], [p["acc"] for p in pts], label=lbl, **get_pareto_style(mkey))
            if idx_p == 0:
                handles.append(h)
                labels.append(lbl)
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.set_ylim(39.0, 97.5)
        ax.set_yticks([40, 50, 60, 70, 80, 90])
        ax.set_xlabel(xlabel)
        if idx_p == 0:
            ax.set_ylabel("GSM8K Test Accuracy (%)")
        ax.set_title(title)

    ax0 = axes[0]
    b_ours_85 = interp_iso_bits(gsm["ours_pit_dynk"], 85.0)
    b_s2t_85 = interp_iso_bits(gsm["s2t_fixed8"], 85.0)
    ax0.annotate("", xy=(b_ours_85 + 3.5, 85.0), xytext=(b_s2t_85 - 3.5, 85.0),
                 arrowprops=dict(arrowstyle="<->", color=C_CRIMSON_DARK, lw=1.15), zorder=5)
    ax0.text(134.0, 88.8, "$-41.6\\%$ bits vs. S2T @ 85%", ha="center", va="bottom",
             fontsize=7.3, fontweight="bold", color=C_CRIMSON_DARK, zorder=12)
    ax0.annotate(
        "+5.0% vs. SIT-JSD\n+6.0% vs. Direct-VoI",
        xy=(99.5, 85.67), xytext=(7.0, 84.5), ha="left", va="center",
        fontsize=7.2, fontweight="bold", color=C_CRIMSON_DARK, linespacing=1.12,
        bbox=dict(boxstyle="round,pad=0.22", fc=C_CRIMSON_TINT, ec=C_CRIMSON, lw=0.65),
        arrowprops=dict(arrowstyle="->", color=C_CRIMSON_DARK, lw=0.90, connectionstyle="arc3,rad=-0.10"),
    )

    ax1 = axes[1]
    ax1.annotate(
        "SIT-JSD plateaus\nat 80.7%", xy=(21.87, 80.0), xytext=(12.8, 57.5),
        ha="left", va="center", fontsize=7.6, fontweight="bold", color=C_BLUE_DARK,
        bbox=dict(boxstyle="round,pad=0.24", fc=C_BLUE_TINT, ec=C_BLUE, lw=0.65),
        arrowprops=dict(arrowstyle="->", color=C_BLUE_DARK, lw=0.90, connectionstyle="arc3,rad=0.14"),
    )

    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.515, 0.995), ncol=3,
        fontsize=7.9, columnspacing=1.25, handlelength=1.9, handletextpad=0.48,
        borderpad=0.35, labelspacing=0.30, frameon=True, framealpha=0.97, edgecolor=C_BORDER,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.845), pad=0.35, w_pad=0.85)
    save_fig(fig, out_dir, "fig3_gsm8k_cit_sit_pit_pareto")


def plot_fig4_online_throttling(dual_curves, out_dir):
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(SINGLE_COL_W, 3.38), dpi=300, sharex=True,
        gridspec_kw={"height_ratios": [1.55, 0.95], "hspace": 0.13},
    )
    win = 100
    c_on = dual_curves["clean_dual_throttle_online"]
    c_fx = dual_curves["clean_dual_throttle_fixed_ref"]
    q_on = np.asarray(c_on["q_cost_per_tok"], dtype=np.float64)
    q_fx = np.asarray(c_fx["q_cost_per_tok"], dtype=np.float64)
    lm_raw = np.asarray([v * 1000.0 for v in c_on["lam_end"]], dtype=np.float64)

    xs_t, m_on, ci_on = causal_hann_smooth(q_on, win=win)
    _, m_fx, ci_fx = causal_hann_smooth(q_fx, win=win)
    _, m_lm, _ = causal_hann_smooth(lm_raw, win=win)

    b_prof_full = np.asarray(c_on["target_b"], dtype=np.float64)
    xs_full = np.arange(1, len(b_prof_full) + 1)

    for ax_c in (ax_top, ax_bot):
        ax_c.axvspan(440, 880, color=C_CRIMSON_TINT, alpha=0.80, zorder=0)
        ax_c.axvline(440, color=C_DIVIDER, ls="--", lw=0.75, zorder=1)
        ax_c.axvline(880, color=C_DIVIDER, ls="--", lw=0.75, zorder=1)

    ax_top.fill_between(xs_t, m_fx - ci_fx, m_fx + ci_fx, color=C_MUTED, alpha=0.14, lw=0, zorder=2)
    ax_top.fill_between(xs_t, m_on - ci_on, m_on + ci_on, color=C_CRIMSON, alpha=0.16, lw=0, zorder=3)
    l_fx, = ax_top.plot(xs_t, m_fx, color=C_MUTED, ls="--", lw=1.55, label="Fixed-$\\lambda$ (Offline)", zorder=4)
    l_on, = ax_top.plot(xs_t, m_on, color=C_CRIMSON, ls="-", lw=2.00, label="Ours: Online Dual", zorder=6)
    l_tg, = ax_top.plot(xs_full, b_prof_full, color=C_TEXT, ls=":", lw=1.35, label="Target $\\bar{B}_t$", zorder=5)

    ax_top.text(270, 0.464, "Normal (0.35)", ha="center", va="top", fontsize=7.3, color=C_MUTED, fontweight="bold")
    ax_top.text(660, 0.464, "Throttled (0.15)", ha="center", va="top", fontsize=7.3, color=C_CRIMSON_DARK, fontweight="bold")
    ax_top.text(1100, 0.464, "Recovered (0.35)", ha="center", va="top", fontsize=7.3, color=C_MUTED, fontweight="bold")
    ax_top.text(270, 0.300, "mean 0.326", ha="center", va="top", fontsize=6.9, color=C_CRIMSON_DARK, fontweight="bold")
    ax_top.text(1100, 0.300, "mean 0.326", ha="center", va="top", fontsize=6.9, color=C_CRIMSON_DARK, fontweight="bold")
    ax_top.text(660, 0.405, "mean 0.367", ha="center", va="bottom", fontsize=6.9, color=C_MUTED, fontweight="bold")

    ax_top.annotate("", xy=(660, 0.158), xytext=(660, 0.362),
                    arrowprops=dict(arrowstyle="<->", color=C_CRIMSON_DARK, lw=1.15), zorder=7)
    ax_top.text(
        660, 0.258, "2.4$\\times$ budget\nviolation", ha="center", va="center",
        fontsize=7.4, fontweight="bold", color=C_CRIMSON_DARK, linespacing=1.08,
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_CRIMSON, lw=0.65), zorder=8,
    )
    ax_top.set_ylabel("Per-Step Cost")
    ax_top.set_ylim(0.105, 0.478)
    ax_top.set_yticks([0.15, 0.25, 0.35])
    ax_top.tick_params(axis="x", labelbottom=False)

    l_lm, = ax_bot.plot(xs_t, m_lm, color=C_BLUE, ls="-", lw=1.75, label="Dual Price $\\lambda_t$", zorder=4)
    ax_bot.fill_between(xs_t, 0, m_lm, color=C_BLUE, alpha=0.14, zorder=2)
    ax_bot.text(660, 2.15, "$\\lambda_t$ rises $4.3\\times$\nto clamp cost", ha="center", va="center",
                fontsize=7.3, color=C_BLUE_DARK, fontweight="bold", linespacing=1.08)
    ax_bot.set_xlabel("Query Index (GSM8K Stream, Causal Hann Window)")
    ax_bot.set_ylabel("$\\lambda_t$ ($\\times 10^{-3}$)")
    ax_bot.set_xlim(win, 1320)
    ax_bot.set_xticks([200, 440, 660, 880, 1100, 1300])
    ax_bot.set_ylim(0, 6.8)
    ax_bot.set_yticks([0, 3, 6])

    fig.legend(
        [l_on, l_fx, l_tg, l_lm], [l.get_label() for l in (l_on, l_fx, l_tg, l_lm)],
        loc="upper center", bbox_to_anchor=(0.525, 0.995), ncol=2,
        fontsize=7.5, columnspacing=1.0, handlelength=1.6, handletextpad=0.40,
        borderpad=0.28, labelspacing=0.24, frameon=True, framealpha=0.97, edgecolor=C_BORDER,
    )
    fig.subplots_adjust(left=0.17, right=0.975, top=0.845, bottom=0.13, hspace=0.13)
    save_fig(fig, out_dir, "fig4_online_throttling")


def plot_fig5_cross_benchmark(gsm, math500, he, sc32, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL_W, 3.32), dpi=300, gridspec_kw={"width_ratios": [1.06, 1.00]})

    ax = axes[0]
    bench_cfgs = [
        ("GSM8K\n(85% Acc)", gsm, 85.0),
        ("MATH-500\n(60% OOD)", math500, 60.0),
        ("HumanEval\n(72% OOD)", he, 72.0),
        ("1.5B+32B\n(92% Scale)", sc32, 92.0),
    ]
    b_ours = [interp_iso_bits(bdata["ours_pit_dynk"], tgt) for _, bdata, tgt in bench_cfgs]
    b_ts2t = [interp_iso_bits(bdata["trained_s2t_fixed8"], tgt) for _, bdata, tgt in bench_cfgs]
    b_s2t = [interp_iso_bits(bdata["s2t_fixed8"], tgt) for _, bdata, tgt in bench_cfgs]

    gx = np.arange(len(bench_cfgs))
    bw = 0.25
    bar_specs = [
        (gx - bw, b_ours, C_CRIMSON, C_CRIMSON_DARK, "", "Ours: Factorized PIT (0–3b)"),
        (gx, b_ts2t, C_GREEN, C_GREEN_DARK, "///", "Trained-S2T ($K=8$, 3b)"),
        (gx + bw, b_s2t, C_AMBER_BAR, C_AMBER_DARK, "\\\\\\", "S2T Fixed $K=8$ (CIT, 3b)"),
    ]
    bar_handles = []
    for xs_b, ys_b, fc, ec, h, lbl in bar_specs:
        hb = ax.bar(xs_b, ys_b, width=bw * 0.92, color=fc, edgecolor="white", lw=0.0, hatch=h, label=lbl, zorder=2)
        ax.bar(xs_b, ys_b, width=bw * 0.92, facecolor="none", edgecolor=ec, lw=0.70, zorder=3)
        bar_handles.append(hb)
        for xb, yb in zip(xs_b, ys_b):
            ax.text(xb, yb + 3.2, f"{yb:.0f}", ha="center", va="bottom",
                    fontsize=7.0, fontweight="bold" if fc == C_CRIMSON else "normal",
                    color=C_CRIMSON_DARK if fc == C_CRIMSON else C_TEXT)

    for i, (vo, vs) in enumerate(zip(b_ours, b_s2t)):
        pct = (1.0 - vo / vs) * 100.0
        top_y = max(vo, b_ts2t[i], vs) + 18.0
        ax.text(
            i, top_y, f"$-{pct:.0f}\\%$", ha="center", va="bottom",
            fontsize=7.5, fontweight="bold", color=C_CRIMSON_DARK,
            bbox=dict(boxstyle="round,pad=0.16", fc=C_CRIMSON_TINT, ec=C_CRIMSON, lw=0.55), zorder=5,
        )

    ax.text(
        0.02, 0.985, "SIT misses 3/4 targets;\n18b OpenVocab: 7.9–8.7$\\times$",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.7, color=C_MUTED, linespacing=1.15,
        bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec=C_BORDER, lw=0.6),
    )
    ax.set_xticks(gx)
    ax.set_xticklabels([lbl for lbl, _, _ in bench_cfgs], fontsize=7.6)
    ax.set_ylabel("Downlink Bits / Query at Target Acc.")
    ax.set_title("(a) Iso-Accuracy Bit Cost Across Benchmarks")
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(0, 292)
    ax.set_yticks([0, 50, 100, 150, 200, 250])
    ax.legend(
        [bar_handles[2], bar_handles[1], bar_handles[0]],
        ["S2T Fixed $K=8$ (CIT, 3b)", "Trained-S2T ($K=8$, 3b)", "Ours: Factorized PIT (0–3b)"],
        loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=6.7,
        handlelength=1.1, handletextpad=0.35, borderpad=0.24, labelspacing=0.22,
        frameon=True, framealpha=0.96, edgecolor=C_BORDER,
    )

    ax = axes[1]
    sllm = sc32["llm_only"][0]["acc"]
    ax.axhline(sllm, color=C_GREEN, ls="--", lw=0.95, alpha=0.80, zorder=1)
    ax.text(35.0, sllm + 0.35, f"Cloud LLM 32B ({sllm:.1f}%)", fontsize=7.5, color=C_GREEN_DARK, fontweight="bold", va="bottom", ha="left")

    sc_specs = [
        ("ours_pit_dynk", "Ours: Factorized PIT"),
        ("trained_s2t_fixed8", "Trained-S2T ($K=8$)"),
        ("sit_emb_dynk", "SIT-Emb (SIT)"),
        ("s2t_fixed8", "S2T Fixed $K=8$ (CIT)"),
        ("direct_voi_dynk", "Direct-VoI (Ablation)"),
    ]
    hs_b, ls_b = [], []
    for mkey, lbl in sc_specs:
        pts = sorted(sc32[mkey], key=lambda x: x["down_bits"])
        h, = ax.plot([p["down_bits"] for p in pts], [p["acc"] for p in pts], label=lbl, **get_pareto_style(mkey))
        hs_b.append(h)
        ls_b.append(lbl)

    b_o92 = interp_iso_bits(sc32["ours_pit_dynk"], 92.0)
    b_d92 = interp_iso_bits(sc32["direct_voi_dynk"], 92.0)
    ax.annotate("", xy=(b_o92 + 2.5, 92.0), xytext=(b_d92 - 2.5, 92.0),
                arrowprops=dict(arrowstyle="<->", color=C_CRIMSON_DARK, lw=1.10), zorder=4)
    ax.text((b_o92 + b_d92) / 2.0 + 4.0, 93.45, "$-46.4\\%$ bits vs. Direct-VoI",
            ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_CRIMSON_DARK)
    ax.annotate(
        "Direct-VoI lags ($-3.0\\%$)\n& regresses to 91.6%",
        xy=(197.6, 91.4), xytext=(116.0, 84.5), ha="left", va="center",
        fontsize=7.1, fontweight="bold", color=C_MUTED, linespacing=1.10,
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_MUTED, lw=0.6),
        arrowprops=dict(arrowstyle="->", color=C_MUTED, lw=0.85, connectionstyle="arc3,rad=0.14"),
    )
    ax.annotate(
        "SIT-Emb caps\nat 91.0%", xy=(77.7, 91.0), xytext=(36.0, 91.8),
        ha="left", va="center", fontsize=7.0, fontweight="bold", color=C_BLUE_DARK,
        linespacing=1.08, arrowprops=dict(arrowstyle="->", color=C_BLUE_DARK, lw=0.80),
    )

    ax.set_xlim(32, 212)
    ax.set_xticks([40, 80, 120, 160, 200])
    ax.set_ylim(79.5, 96.8)
    ax.set_yticks([80, 84, 88, 92, 96])
    ax.set_xlabel("Avg. Downlink Bits / Query (linear scale)")
    ax.set_ylabel("GSM8K Accuracy (%) — 1.5B + 32B")
    ax.set_title("(b) Cross-Scale High-Accuracy Regime (1.5B + 32B)")
    ax.legend(hs_b, ls_b, loc="lower right", fontsize=6.7, handlelength=1.6, handletextpad=0.40,
              borderpad=0.26, labelspacing=0.22, frameon=True, framealpha=0.96, edgecolor=C_BORDER)

    fig.tight_layout(pad=0.40, w_pad=0.95)
    save_fig(fig, out_dir, "fig5_cross_benchmark_generalization")


def pack_dual_curves(dual_raw):
    curves = {}
    for tag, rows in dual_raw.items():
        curves[tag] = {
            "running_avg_cost": [round(float(r["running_avg_cost"]), 5) for r in rows],
            "q_cost_per_tok": [round(float(r["q_cost_per_tok"]), 5) for r in rows],
        }
        if "target_b" in rows[0]:
            curves[tag]["target_b"] = [round(float(r["target_b"]), 4) for r in rows]
        if "lam_end" in rows[0]:
            curves[tag]["lam_end"] = [round(float(r["lam_end"]), 6) for r in rows]
    return curves


def main():
    parser = argparse.ArgumentParser(description="Verify all 147 clean-link configs and generate IEEE publication figures.")
    parser.add_argument("--root", default="outputs", help="Root directory containing the unified benchmark JSONL folders.")
    parser.add_argument("--out-dir", default="outputs/figures", help="Output directory for generated PDF/PNG figures and summary JSON.")
    parser.add_argument("--from-summary", default=None, help="Path to results/iotj_master_summary.json for instant offline figure reproduction.")
    args = parser.parse_args()

    set_ieee_style()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.from_summary:
        master = json.load(open(args.from_summary, encoding="utf-8"))
        plot_fig2_diagnostics(master["diagnostics"], master["gsm8k_1319"], args.out_dir)
        plot_fig3_gsm8k_pareto(master["gsm8k_1319"], args.out_dir)
        if "dual_curves" in master:
            plot_fig4_online_throttling(master["dual_curves"], args.out_dir)
        plot_fig5_cross_benchmark(
            master["gsm8k_1319"], master["math500_500"], master["humaneval_164"], master["scale32b_500"], args.out_dir
        )
        print(f"[OK] Offline figure reproduction complete (Figs. 2-5, PDF + 300-DPI PNG) -> {args.out_dir}")
        return

    g_dir = os.path.join(args.root, "gsm8k_1319_0.5b_7b")
    d_dir = os.path.join(args.root, "online_dual_0.5b_7b")
    m_dir = os.path.join(args.root, "math500_500_0.5b_7b")
    h_dir = os.path.join(args.root, "humaneval_164_0.5b_7b")
    s_dir = os.path.join(args.root, "scale_gsm8k_500_1.5b_32b")
    dg_dir = os.path.join(args.root, "diagnostics")

    print("=== 1. STRICT DATA INTEGRITY AUDIT ACROSS ALL 147 CLEAN-LINK CONFIGS ===")
    total_configs = 0
    total_evals = 0

    def load_and_register(fp: str, n_exp: int, is_dyn: bool = False):
        nonlocal total_configs, total_evals
        rs = verify_jsonl(fp, n_exp)
        total_configs += 1
        total_evals += n_exp
        return compute_stats(rs, is_dyn=is_dyn), rs

    # A. Full GSM8K (N=1,319, 0.5B + 7B) — 66 configs
    gsm = {
        "slm_only": [load_and_register(os.path.join(g_dir, "slm_only_0.00000.jsonl"), 1319)[0]],
        "llm_only": [load_and_register(os.path.join(g_dir, "llm_only_1.00000.jsonl"), 1319)[0]],
        "random_cit": [load_and_register(os.path.join(g_dir, f"random_cit_{p:.5f}.jsonl"), 1319)[0] for p in (0.03, 0.08, 0.16, 0.28)],
        "entropy_takeover": [load_and_register(os.path.join(g_dir, f"entropy_takeover_{p:.5f}.jsonl"), 1319)[0] for p in (1.50, 1.15, 0.85, 0.55, 0.30)],
        "s2t_fixed8": [load_and_register(os.path.join(g_dir, f"s2t_fixed8_{p:.5f}.jsonl"), 1319)[0] for p in (1.50, 1.15, 0.85, 0.55, 0.30)],
        "raw_dynk": [load_and_register(os.path.join(g_dir, f"raw_dynk_{p:.5f}.jsonl"), 1319, is_dyn=True)[0] for p in (1.50, 1.15, 0.85, 0.55, 0.30)],
        "sit_emb_dynk": [load_and_register(os.path.join(g_dir, f"sit_emb_dynk_{p:.5f}.jsonl"), 1319, is_dyn=True)[0] for p in (1.50, 1.15, 0.85, 0.55, 0.30)],
        "sit_jsd_dynk": [load_and_register(os.path.join(g_dir, f"sit_jsd_dynk_{p:.5f}.jsonl"), 1319, is_dyn=True)[0] for p in (1.50, 1.15, 0.85, 0.55, 0.30)],
        "trained_openvocab": [load_and_register(os.path.join(g_dir, f"trained_openvocab_{p:.5f}.jsonl"), 1319)[0] for p in (0.0180, 0.0120, 0.0075, 0.0040, 0.0015, 0.0005)],
        "trained_s2t_fixed8": [load_and_register(os.path.join(g_dir, f"trained_s2t_fixed8_{p:.5f}.jsonl"), 1319)[0] for p in (0.0180, 0.0120, 0.0075, 0.0040, 0.0015, 0.0005)],
        "direct_voi_dynk": [load_and_register(os.path.join(g_dir, f"direct_voi_dynk_{p:.5f}.jsonl"), 1319, is_dyn=True)[0] for p in (0.0085, 0.0058, 0.0038, 0.0020, 0.0005)],
        "ours_pit_dynk": [load_and_register(os.path.join(g_dir, f"ours_pit_dynk_{p:.5f}.jsonl"), 1319, is_dyn=True)[0] for p in (0.0220, 0.0155, 0.0105, 0.0065, 0.0035, 0.0012, 0.0005, 0.0002)],
    }
    for k, ps in [
        ("random_cit", [0.03, 0.08, 0.16, 0.28]),
        ("entropy_takeover", [1.50, 1.15, 0.85, 0.55, 0.30]),
        ("s2t_fixed8", [1.50, 1.15, 0.85, 0.55, 0.30]),
        ("raw_dynk", [1.50, 1.15, 0.85, 0.55, 0.30]),
        ("sit_emb_dynk", [1.50, 1.15, 0.85, 0.55, 0.30]),
        ("sit_jsd_dynk", [1.50, 1.15, 0.85, 0.55, 0.30]),
        ("trained_openvocab", [0.0180, 0.0120, 0.0075, 0.0040, 0.0015, 0.0005]),
        ("trained_s2t_fixed8", [0.0180, 0.0120, 0.0075, 0.0040, 0.0015, 0.0005]),
        ("direct_voi_dynk", [0.0085, 0.0058, 0.0038, 0.0020, 0.0005]),
        ("ours_pit_dynk", [0.0220, 0.0155, 0.0105, 0.0065, 0.0035, 0.0012, 0.0005, 0.0002]),
    ]:
        for pt, pv in zip(gsm[k], ps):
            pt["param"] = pv

    wsweep = {"hi": [], "mid": []}
    for reg in ("hi", "mid"):
        for cb in (0.00, 0.25, 0.50, 1.00, 2.00):
            st, _ = load_and_register(os.path.join(g_dir, f"wsweep_{reg}_cb{cb:.2f}.jsonl"), 1319, is_dyn=True)
            st["c_bit"] = cb
            wsweep[reg].append(st)

    # B. Sequential Online Primal-Dual Streams (Algorithm 1) — 8 configs
    dual, dual_raw = {}, {}
    for tag, n_exp in [
        ("clean_dual_gsm8k_b012", 1319),
        ("clean_dual_gsm8k_b025", 1319),
        ("clean_dual_gsm8k_b040", 1319),
        ("clean_dual_gsm8k_b025_eta1e5", 1319),
        ("clean_dual_gsm8k_b025_eta2e4", 1319),
        ("clean_dual_throttle_online", 1319),
        ("clean_dual_domain_drift_online", 1300),
        ("clean_dual_domain_drift_fixed", 1300),
    ]:
        st, rs = load_and_register(os.path.join(d_dir, f"{tag}.jsonl"), n_exp, is_dyn=True)
        st["final_running_cost"] = rs[-1]["running_avg_cost"]
        st["final_lam"] = rs[-1]["lam_end"]
        dual[tag] = st
        dual_raw[tag] = rs

    ours_12_map = {r["idx"]: r for r in load_jsonl(os.path.join(g_dir, "ours_pit_dynk_0.00120.jsonl"))}
    th_fixed_rows = []
    cc, cs = 0.0, 0
    for r_on in dual_raw["clean_dual_throttle_online"]:
        r = ours_12_map[r_on["idx"]]
        qc = 1.0 * r["calls"] + 0.5 * r["down_bits"]
        cc += qc
        cs += r["len"]
        th_fixed_rows.append({"idx": r["idx"], "ok": r["ok"], "q_cost_per_tok": qc / r["len"], "running_avg_cost": cc / cs})
    dual_raw["clean_dual_throttle_fixed_ref"] = th_fixed_rows

    # C. MATH-500 OOD (N=500, 0.5B + 7B) — 24 configs
    math500 = {
        "slm_only": [load_and_register(os.path.join(m_dir, "slm_only.jsonl"), 500)[0]],
        "llm_only": [load_and_register(os.path.join(m_dir, "llm_only.jsonl"), 500)[0]],
        "s2t_fixed8": [load_and_register(os.path.join(m_dir, f"s2t_fixed8_{p:.2f}.jsonl"), 500)[0] for p in (1.20, 0.85, 0.55, 0.30)],
        "sit_emb_dynk": [load_and_register(os.path.join(m_dir, f"sit_emb_dynk_{p:.2f}.jsonl"), 500, is_dyn=True)[0] for p in (1.20, 0.85, 0.55, 0.30)],
        "trained_openvocab": [load_and_register(os.path.join(m_dir, f"trained_openvocab_{p:.5f}.jsonl"), 500)[0] for p in (0.0040, 0.0015)],
        "trained_s2t_fixed8": [load_and_register(os.path.join(m_dir, f"trained_s2t_{p:.5f}.jsonl"), 500)[0] for p in (0.0125, 0.0075, 0.0040, 0.0015, 0.0005)],
        "ours_pit_dynk": [load_and_register(os.path.join(m_dir, f"ours_pit_{p:.5f}.jsonl"), 500, is_dyn=True)[0] for p in (0.0165, 0.0110, 0.0065, 0.0035, 0.0012, 0.0005, 0.0002)],
    }

    # D. HumanEval OOD (N=164, 0.5B + 7B) — 19 configs
    he = {
        "slm_only": [load_and_register(os.path.join(h_dir, "slm_only.jsonl"), 164)[0]],
        "llm_only": [load_and_register(os.path.join(h_dir, "llm_only.jsonl"), 164)[0]],
        "s2t_fixed8": [load_and_register(os.path.join(h_dir, f"s2t_fixed8_{p:.2f}.jsonl"), 164)[0] for p in (1.20, 0.85, 0.55, 0.30)],
        "sit_emb_dynk": [load_and_register(os.path.join(h_dir, f"sit_emb_dynk_{p:.2f}.jsonl"), 164, is_dyn=True)[0] for p in (1.20, 0.85, 0.55, 0.30)],
        "trained_s2t_fixed8": [load_and_register(os.path.join(h_dir, f"trained_s2t_{p:.5f}.jsonl"), 164)[0] for p in (0.0085, 0.0040, 0.0015, 0.0005)],
        "ours_pit_dynk": [load_and_register(os.path.join(h_dir, f"ours_pit_{p:.5f}.jsonl"), 164, is_dyn=True)[0] for p in (0.0090, 0.0045, 0.0020, 0.0008, 0.0002)],
    }

    # E. Cross-Scale Qwen2.5-1.5B + 32B (GSM8K N=500) — 30 configs
    sc32 = {
        "slm_only": [load_and_register(os.path.join(s_dir, "slm_only.jsonl"), 500)[0]],
        "llm_only": [load_and_register(os.path.join(s_dir, "llm_only.jsonl"), 500)[0]],
        "s2t_fixed8": [load_and_register(os.path.join(s_dir, f"s2t_fixed8_{p:.2f}.jsonl"), 500)[0] for p in (1.20, 0.85, 0.55, 0.30)],
        "sit_emb_dynk": [load_and_register(os.path.join(s_dir, f"sit_emb_dynk_{p:.2f}.jsonl"), 500, is_dyn=True)[0] for p in (1.20, 0.85, 0.55, 0.30)],
        "trained_openvocab": [load_and_register(os.path.join(s_dir, f"trained_openvocab_{p:.5f}.jsonl"), 500)[0] for p in (0.0045, 0.0018)],
        "direct_voi_dynk": [load_and_register(os.path.join(s_dir, f"direct_voi_{p:.5f}.jsonl"), 500, is_dyn=True)[0] for p in (0.0110, 0.0065, 0.0035, 0.0015, 0.0005, 0.00015, 0.00001)],
        "trained_s2t_fixed8": [load_and_register(os.path.join(s_dir, f"trained_s2t_{p:.5f}.jsonl"), 500)[0] for p in (0.0110, 0.0075, 0.0045, 0.0018)],
        "ours_pit_dynk": [load_and_register(os.path.join(s_dir, f"ours_pit_{p:.5f}.jsonl"), 500, is_dyn=True)[0] for p in (0.0145, 0.0110, 0.0080, 0.0055, 0.0032, 0.0012, 0.0004)],
    }

    print(f"[ALL VERIFIED] {total_configs} clean-link configs, {total_evals:,} unique end-to-end evaluations!\n")

    diag = json.load(open(os.path.join(dg_dir, "diagnostic_stats.json"), encoding="utf-8"))
    qcas = json.load(open(os.path.join(dg_dir, "query_cascade_gsm8k.json"), encoding="utf-8"))
    edge_lat = json.load(open(os.path.join(dg_dir, "edge_latency_profile.json"), encoding="utf-8"))
    rep_cons = json.load(open(os.path.join(dg_dir, "replica_consistency.json"), encoding="utf-8"))

    # Paired two-sided McNemar significance tests
    mc_tests = [
        ("GSM8K (N=1319): Ours@0.0065 (38.4b) vs SIT-JSD@0.85 (41.7b)", os.path.join(g_dir, "ours_pit_dynk_0.00650.jsonl"), os.path.join(g_dir, "sit_jsd_dynk_0.85000.jsonl")),
        ("GSM8K (N=1319): Ours@0.0065 (38.4b) vs SIT-Emb@0.85 (41.6b)", os.path.join(g_dir, "ours_pit_dynk_0.00650.jsonl"), os.path.join(g_dir, "sit_emb_dynk_0.85000.jsonl")),
        ("GSM8K (N=1319): Ours@0.0065 (38.4b) vs S2T@1.15 (50.2b)", os.path.join(g_dir, "ours_pit_dynk_0.00650.jsonl"), os.path.join(g_dir, "s2t_fixed8_1.15000.jsonl")),
        ("GSM8K (N=1319): Ours@0.0012 (104.1b) vs S2T@0.55 (139.6b)", os.path.join(g_dir, "ours_pit_dynk_0.00120.jsonl"), os.path.join(g_dir, "s2t_fixed8_0.55000.jsonl")),
        ("GSM8K (N=1319): Ours@0.0012 (104.1b) vs Trained-S2T@0.0015 (131.4b)", os.path.join(g_dir, "ours_pit_dynk_0.00120.jsonl"), os.path.join(g_dir, "trained_s2t_fixed8_0.00150.jsonl")),
        ("GSM8K (N=1319): Ours@0.0012 (104.1b) vs SIT-JSD@0.30 (76.6b, higher CR 21.9%)", os.path.join(g_dir, "ours_pit_dynk_0.00120.jsonl"), os.path.join(g_dir, "sit_jsd_dynk_0.30000.jsonl")),
        ("GSM8K (N=1319): Ours@0.0002 (174.2b) vs S2T@0.30 (190.2b)", os.path.join(g_dir, "ours_pit_dynk_0.00020.jsonl"), os.path.join(g_dir, "s2t_fixed8_0.30000.jsonl")),
        ("GSM8K (N=1319): Trained-S2T@0.0005 (200b) vs S2T@0.30 (190b)", os.path.join(g_dir, "trained_s2t_fixed8_0.00050.jsonl"), os.path.join(g_dir, "s2t_fixed8_0.30000.jsonl")),
        ("GSM8K (N=1319): Ours@0.0012 (104b) vs Direct-VoI@0.0020 (89.5b)", os.path.join(g_dir, "ours_pit_dynk_0.00120.jsonl"), os.path.join(g_dir, "direct_voi_dynk_0.00200.jsonl")),
        ("GSM8K (N=1319): Ours@0.0012 (104b) vs Trained-OpenVocab@0.0015 (780b)", os.path.join(g_dir, "ours_pit_dynk_0.00120.jsonl"), os.path.join(g_dir, "trained_openvocab_0.00150.jsonl")),
        ("MATH-500 OOD (N=500): Ours@0.0035 (94.4b) vs S2T@0.85 (133.6b)", os.path.join(m_dir, "ours_pit_0.00350.jsonl"), os.path.join(m_dir, "s2t_fixed8_0.85.jsonl")),
        ("MATH-500 OOD (N=500): Ours@0.0012 (166b) vs SIT-Emb@0.30 (130b, higher CR)", os.path.join(m_dir, "ours_pit_0.00120.jsonl"), os.path.join(m_dir, "sit_emb_dynk_0.30.jsonl")),
        ("HumanEval OOD (N=164): Ours@0.0008 (61.6b) vs Trained-S2T@0.0015 (61.2b)", os.path.join(h_dir, "ours_pit_0.00080.jsonl"), os.path.join(h_dir, "trained_s2t_0.00150.jsonl")),
        ("HumanEval OOD (N=164): Ours@0.0002 (78.0b) vs SIT-Emb@0.30 (32.2b)", os.path.join(h_dir, "ours_pit_0.00020.jsonl"), os.path.join(h_dir, "sit_emb_dynk_0.30.jsonl")),
        ("1.5B+32B GSM8K (N=500): Ours@0.0012 (118.9b) vs Direct-VoI@0.0005 (111.4b)", os.path.join(s_dir, "ours_pit_0.00120.jsonl"), os.path.join(s_dir, "direct_voi_0.00050.jsonl")),
        ("1.5B+32B GSM8K (N=500): Ours@0.0032 (68.5b) vs Direct-VoI@0.0015 (18.6b)", os.path.join(s_dir, "ours_pit_0.00320.jsonl"), os.path.join(s_dir, "direct_voi_0.00150.jsonl")),
        ("1.5B+32B GSM8K (N=500): Ours@0.0012 (118.9b) vs SIT-Emb@0.30 (77.7b, plateau)", os.path.join(s_dir, "ours_pit_0.00120.jsonl"), os.path.join(s_dir, "sit_emb_dynk_0.30.jsonl")),
        ("1.5B+32B GSM8K (N=500): Ours@0.0032 (68.5b) vs SIT-Emb@0.55 (61.8b, higher CR)", os.path.join(s_dir, "ours_pit_0.00320.jsonl"), os.path.join(s_dir, "sit_emb_dynk_0.55.jsonl")),
    ]
    mc_out = {}
    print("=== 2. PAIRED TWO-SIDED MCNEMAR SIGNIFICANCE TESTS ===")
    for lbl, fa, fb in mc_tests:
        r = mcnemar_test(fa, fb)
        mc_out[lbl] = r
        print(f"  {lbl:74s} | {r['acc_a']:5.2f}% vs {r['acc_b']:5.2f}% ({r['diff']:+6.2f}) | p={r['p']:.3e}")

    e2e_lat = {}
    base_models = edge_lat.get("base_models", {})
    if "Qwen2.5-0.5B-Instruct" in base_models and "Qwen2.5-7B-Instruct" in base_models:
        slm_ms = base_models["Qwen2.5-0.5B-Instruct"]["decode_ms_per_tok"]
        llm_ms = base_models["Qwen2.5-7B-Instruct"]["decode_ms_per_tok"]
        pit_cpu_ms = edge_lat["pit_0.5b"]["cpu_1core_ms"]
        sit_jsd_ms = edge_lat["sit_jsd_gpu_ms"]
        for name, st, r_ms_per_unc in [
            ("Edge SLM Only (0.5B)", gsm["slm_only"][0], 0.0),
            ("Ours: Factorized PIT (lambda=0.0065, 72.5%)", gsm["ours_pit_dynk"][3], pit_cpu_ms),
            ("Ours: Factorized PIT (lambda=0.0012, 85.7%)", gsm["ours_pit_dynk"][5], pit_cpu_ms),
            ("SIT-JSD + Dyn-K (tau=0.30, 80.7%)", gsm["sit_jsd_dynk"][4], sit_jsd_ms),
            ("S2T Fixed K=8 (tau=0.55, 81.9%)", gsm["s2t_fixed8"][3], 0.0),
            ("S2T Fixed K=8 (tau=0.30, 86.7%)", gsm["s2t_fixed8"][4], 0.0),
            ("Entropy Takeover (tau=0.30, 87.6%)", gsm["entropy_takeover"][4], 0.0),
            ("Cloud LLM Only (7B, 92.0%)", gsm["llm_only"][0], 0.0),
        ]:
            row = {"acc": round(st["acc"], 2), "calls": round(st["calls"], 1), "len": round(st["len"], 1)}
            for rtt in (20, 50, 100):
                if "Cloud LLM Only" in name:
                    sec = (rtt + st["len"] * llm_ms) / 1000.0
                else:
                    sec = (st["len"] * slm_ms + 0.25 * st["len"] * r_ms_per_unc + st["calls"] * (rtt + llm_ms)) / 1000.0
                row[f"rtt_{rtt}ms_s"] = round(sec, 2)
            e2e_lat[name] = row
    else:
        print("[NOTE] Skipping E2E latency projection (Qwen2.5-0.5B/7B decode_ms_per_tok not present in edge_latency_profile.json).")

    dual_curves = pack_dual_curves(dual_raw)
    plot_fig2_diagnostics(diag, gsm, args.out_dir)
    plot_fig3_gsm8k_pareto(gsm, args.out_dir)
    plot_fig4_online_throttling(dual_curves, args.out_dir)
    plot_fig5_cross_benchmark(gsm, math500, he, sc32, args.out_dir)

    master = {
        "total_configs": total_configs,
        "total_evals": total_evals,
        "gsm8k_1319": gsm,
        "weight_sweep": wsweep,
        "online_dual": dual,
        "dual_curves": dual_curves,
        "math500_500": math500,
        "humaneval_164": he,
        "scale32b_500": sc32,
        "edge_latency": edge_lat,
        "e2e_wallclock_latency": e2e_lat,
        "diagnostics": diag,
        "query_cascade": qcas,
        "replica_consistency": rep_cons,
        "mcnemar": mc_out,
    }
    out_json = os.path.join(args.out_dir, "iotj_master_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)
    print(f"\n[OK] Verified {total_configs} configs & saved figures + summary -> {args.out_dir}")


if __name__ == "__main__":
    main()
