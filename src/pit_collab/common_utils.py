"""Shared utilities for feature extraction, SIT clustering, hooks, and benchmark grading.

Contains:
  - 22-dimensional local summary feature extractor (TokenFlagTable)
  - Penultimate hidden-state forward hook (PenultimateHook)
  - Level-B SIT clustering utilities (SITTokenTable, SIT-Emb, SIT-JSD)
  - GSM8K numeric grader and MATH-500 LaTeX + SymPy equivalence grader
"""

import math
import re
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F

SYSTEM_PROMPT_GSM8K = (
    "You are a careful math solver. Solve the problem step by step concisely, "
    "and put the final numeric answer inside \\boxed{}."
)

SYSTEM_PROMPT_MATH = (
    "You are a careful math solver. Solve the problem step by step concisely, "
    "and put your final answer inside \\boxed{}."
)

TOKEN_BITS = 18  # ceil(log2(151936)) for Qwen2.5 shared vocabulary

FEATURE_NAMES_22 = [
    "h_full",
    "h_top8",
    "p0",
    "p1",
    "p2",
    "p3",
    "p7",
    "cum2",
    "cum4",
    "cum8",
    "margin_12",
    "ratio_12",
    "margin_24",
    "margin_48",
    "pos_norm",
    "is_dig1",
    "is_op1",
    "is_prot1",
    "dig_in2",
    "dig_in4",
    "dig_in8",
    "op_in4",
]

PROTECTED_WORDS = {
    "not", "no", "n't", "never", "none", "neither", "nor",
    "true", "false", "yes", "all", "any", "each", "only",
    "less", "more", "greater", "smaller", "fewer", "before", "after",
    "increase", "decrease", "add", "subtract", "multiply", "divide",
    "plus", "minus", "times", "half", "double", "twice", "triple",
    "min", "max", "and", "or",
}

PROTECTED_WORDS_SIT = PROTECTED_WORDS | {
    "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "good", "bad", "high", "low", "left", "right", "up", "down", "old", "new", "big", "small",
    "long", "short", "fast", "slow", "early", "late", "start", "end", "win", "lose", "buy", "sell",
    "gain", "loss", "in", "out", "over", "under",
}

PROTECTED_CHAR_RE = re.compile(r"[0-9+\-*/=<>%^$\\.,;:()\[\]{}]")
DIGIT_RE = re.compile(r"[0-9]")
OP_RE = re.compile(r"[+\-*/=<>%^$]")


def is_protected_str(tok_str: str) -> bool:
    s = tok_str.strip().lower()
    if not s:
        return False
    return bool(PROTECTED_CHAR_RE.search(s)) or (s in PROTECTED_WORDS)


class TokenFlagTable:
    """Precomputes lexical token flags (is_dig, is_op, is_prot) once at startup
    and extracts the 22-dimensional local summary vector s_t (Section IV-B).
    """

    def __init__(self, tokenizer, vocab_size: int):
        is_dig = np.zeros(vocab_size, dtype=np.float32)
        is_op = np.zeros(vocab_size, dtype=np.float32)
        is_prot = np.zeros(vocab_size, dtype=np.float32)
        for tid in range(vocab_size):
            s = tokenizer.decode([tid])
            if DIGIT_RE.search(s):
                is_dig[tid] = 1.0
            if OP_RE.search(s):
                is_op[tid] = 1.0
            if is_protected_str(s):
                is_prot[tid] = 1.0
        self.is_dig = is_dig
        self.is_op = is_op
        self.is_prot = is_prot

    def extract_local_stats(
        self,
        t: int,
        h_full: float,
        tk_p_list: List[float],
        tk_ids_list: List[int],
        max_len: int = 512,
    ) -> List[float]:
        """Extract the 22-dimensional causal summary vector s_t."""
        p0, p1, p2, p3, p4, p5, p6, p7 = (
            float(tk_p_list[0]), float(tk_p_list[1]), float(tk_p_list[2]), float(tk_p_list[3]),
            float(tk_p_list[4]), float(tk_p_list[5]), float(tk_p_list[6]), float(tk_p_list[7]),
        )
        p = (p0, p1, p2, p3, p4, p5, p6, p7)
        s8 = p0 + p1 + p2 + p3 + p4 + p5 + p6 + p7 + 1e-12
        h_top8 = -sum((x / s8) * math.log((x / s8) + 1e-12) for x in p)
        cum2 = p0 + p1
        cum4 = cum2 + p2 + p3
        cum8 = s8 - 1e-12
        margin_12 = p0 - p1
        ratio_12 = p1 / (p0 + 1e-6)
        margin_24 = cum4 - cum2
        margin_48 = cum8 - cum4
        pos_norm = min(1.0, t / float(max_len))

        d_arr = self.is_dig
        o_arr = self.is_op
        pr_arr = self.is_prot
        t0, t1, t2, t3, t4, t5, t6, t7 = tk_ids_list
        is_dig1 = float(d_arr[t0])
        is_op1 = float(o_arr[t0])
        is_prot1 = float(pr_arr[t0])
        dig_in2 = 1.0 if (d_arr[t0] > 0.5 or d_arr[t1] > 0.5) else 0.0
        dig_in4 = 1.0 if (dig_in2 > 0.5 or d_arr[t2] > 0.5 or d_arr[t3] > 0.5) else 0.0
        dig_in8 = 1.0 if (
            dig_in4 > 0.5 or d_arr[t4] > 0.5 or d_arr[t5] > 0.5 or d_arr[t6] > 0.5 or d_arr[t7] > 0.5
        ) else 0.0
        op_in4 = 1.0 if (o_arr[t0] > 0.5 or o_arr[t1] > 0.5 or o_arr[t2] > 0.5 or o_arr[t3] > 0.5) else 0.0

        return [
            h_full, h_top8,
            p0, p1, p2, p3, p7,
            cum2, cum4, cum8,
            margin_12, ratio_12, margin_24, margin_48,
            pos_norm,
            is_dig1, is_op1, is_prot1,
            dig_in2, dig_in4, dig_in8, op_in4,
        ]


class SITTokenTable:
    """Precomputed normalized strings and protection guardrails for Level-B SIT baselines."""

    def __init__(self, tokenizer, vocab_size: int):
        self.norm_str = [""] * vocab_size
        self.is_prot = np.zeros(vocab_size, dtype=bool)
        for tid in range(vocab_size):
            s = tokenizer.decode([tid]).strip().lower()
            self.norm_str[tid] = s
            if not s or bool(PROTECTED_CHAR_RE.search(s)) or (s in PROTECTED_WORDS_SIT):
                self.is_prot[tid] = True


def exact_pairwise_jsd_batch(logits_8m: torch.Tensor) -> np.ndarray:
    """Compute exact full-vocabulary pairwise JSD for M items x 8 candidates."""
    m_count = logits_8m.shape[0]
    i_idx, j_idx = torch.triu_indices(8, 8, offset=1, device=logits_8m.device)
    ii_np = i_idx.cpu().numpy()
    jj_np = j_idx.cpu().numpy()
    out = np.zeros((m_count, 8, 8), dtype=np.float32)
    for m_i in range(m_count):
        log_p = F.log_softmax(logits_8m[m_i].float(), dim=-1)
        p = log_p.exp()
        h = -(p * log_p).sum(dim=-1)
        mix = 0.5 * (p[i_idx] + p[j_idx])
        hm = -(mix * torch.log(mix.clamp_min(1e-30))).sum(dim=-1)
        jsd_vals = (hm - 0.5 * (h[i_idx] + h[j_idx])).clamp_min(0.0).cpu().numpy()
        out[m_i, ii_np, jj_np] = jsd_vals
        out[m_i, jj_np, ii_np] = jsd_vals
    return out


def sit_cluster_emb(tk_ids, tk_probs, emb_mat, sit_tbl: SITTokenTable, emb_th: float = 0.55):
    """Level-B SIT-Emb baseline: static embedding cosine + surface canonicalization + guardrail."""
    groups = []
    for i in range(len(tk_ids)):
        tid = tk_ids[i]
        pi = bool(sit_tbl.is_prot[tid])
        ni = sit_tbl.norm_str[tid]
        placed = False
        for g in groups:
            r = g["rep_idx"]
            nr = sit_tbl.norm_str[tk_ids[r]]
            surface_same = (ni == nr and ni != "")
            sem_same = (not pi) and (not g["prot"]) and (emb_mat[r, i] >= emb_th)
            if surface_same or sem_same:
                g["prob"] += tk_probs[i]
                g["members"].append(i)
                placed = True
                break
        if not placed:
            groups.append({"rep_idx": i, "rep_id": tid, "prot": pi, "prob": float(tk_probs[i]), "members": [i]})
    groups.sort(key=lambda x: x["prob"], reverse=True)
    return groups


def sit_cluster_jsd(
    tk_ids,
    tk_probs,
    jsd_mat,
    cen_mat,
    emb_mat,
    sit_tbl: SITTokenTable,
    jsd_th: float = 0.08,
    cen_th: float = 0.60,
    emb_th: float = 0.45,
):
    """Level-B SIT-JSD baseline: 1-step continuation JSD + centered hidden cosine + embedding + guardrail."""
    groups = []
    for i in range(len(tk_ids)):
        tid = tk_ids[i]
        pi = bool(sit_tbl.is_prot[tid])
        ni = sit_tbl.norm_str[tid]
        placed = False
        for g in groups:
            r = g["rep_idx"]
            nr = sit_tbl.norm_str[tk_ids[r]]
            surface_same = (ni == nr and ni != "")
            sem_same = (
                (not pi)
                and (not g["prot"])
                and (jsd_mat[r, i] <= jsd_th)
                and (cen_mat[r, i] >= cen_th)
                and (emb_mat[r, i] >= emb_th)
            )
            if surface_same or sem_same:
                g["prob"] += tk_probs[i]
                g["members"].append(i)
                placed = True
                break
        if not placed:
            groups.append({"rep_idx": i, "rep_id": tid, "prot": pi, "prob": float(tk_probs[i]), "members": [i]})
    groups.sort(key=lambda x: x["prob"], reverse=True)
    return groups


def choose_adaptive_k_power2(sorted_probs, mass_target: float = 0.85, max_k: int = 8) -> int:
    """Choose smallest power-of-two K in {2, 4, 8} covering mass_target of candidate probability."""
    n = min(len(sorted_probs), max_k)
    if n <= 1:
        return 1
    tot = sum(sorted_probs[:n]) + 1e-12
    for k in (2, 4, 8):
        if k >= n:
            return n
        if sum(sorted_probs[:k]) >= mass_target * tot:
            return k
    return n


class PenultimateHook:
    """Captures slm.model.layers[-2] output with zero extra SLM forward passes."""

    def __init__(self, slm):
        self.h = None
        self._handle = slm.model.layers[-2].register_forward_hook(self._fn)

    def _fn(self, mod, inp, out):
        self.h = out[0] if isinstance(out, tuple) else out

    def remove(self):
        self._handle.remove()


def load_causal_lm(model_name_or_path: str, device: torch.device, dtype: torch.dtype = torch.bfloat16):
    """Load an AutoModelForCausalLM portably across transformers 4.x/5.x and CUDA/CPU."""
    import transformers
    from transformers import AutoModelForCausalLM

    ver_parts = []
    for tok in transformers.__version__.split(".")[:2]:
        digits = "".join(ch for ch in tok if ch.isdigit())
        ver_parts.append(int(digits) if digits else 0)
    use_dtype_kw = tuple(ver_parts) >= (4, 56)

    kwargs = {"dtype": dtype} if use_dtype_kw else {"torch_dtype": dtype}
    if device.type == "cuda":
        kwargs["device_map"] = {"": device.index or 0}
        model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **kwargs).to(device)
    return model.eval()


def iter_kv_cache(past_key_values):
    """Yield (layer_idx, key_tensor, value_tensor) across transformers 4.x, 5.x, and tuple caches."""
    if hasattr(past_key_values, "layers"):
        for li, layer in enumerate(past_key_values.layers):
            yield li, layer.keys, layer.values
    elif hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        for li, (k, v) in enumerate(zip(past_key_values.key_cache, past_key_values.value_cache)):
            yield li, k, v
    else:
        for li, (k, v) in enumerate(past_key_values):
            yield li, k, v


def build_prompt_ids(question: str, tokenizer, dataset_type: str = "gsm8k") -> torch.Tensor:
    sys_p = SYSTEM_PROMPT_GSM8K if dataset_type == "gsm8k" else SYSTEM_PROMPT_MATH
    msgs = [
        {"role": "system", "content": sys_p},
        {"role": "user", "content": f"Question: {question}"},
    ]
    enc = tokenizer.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )
    return enc.input_ids if hasattr(enc, "input_ids") else enc


# ==================== GSM8K GRADER ====================


def normalize_num(s) -> Optional[float]:
    if s is None:
        return None
    s = str(s).strip().replace(",", "").replace("$", "").replace("%", "").rstrip(".")
    if "/" in s and s.count("/") == 1:
        a, b = s.split("/")
        try:
            return float(a) / float(b)
        except Exception:
            pass
    try:
        return float(s)
    except Exception:
        return None


def extract_last_boxed(text: str) -> Optional[str]:
    """Brace-balanced extractor for the last \\boxed{...} or \\fbox{...}."""
    idx = text.rfind("\\boxed")
    if idx < 0:
        idx = text.rfind("\\fbox")
    if idx < 0:
        return None
    i = idx
    while i < len(text) and text[i] != "{":
        i += 1
    if i >= len(text):
        return None
    depth = 0
    start = i + 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[start:j].strip()
    return None


def extract_gsm8k_gold(ans: str) -> Optional[float]:
    return normalize_num(ans.split("####")[-1] if "####" in ans else ans)


def extract_gsm8k_pred(text: str) -> Optional[float]:
    bx = extract_last_boxed(text)
    if bx is not None:
        v = normalize_num(bx)
        if v is not None:
            return v
    if "####" in text:
        v = normalize_num(text.split("####")[-1].splitlines()[0])
        if v is not None:
            return v
    nums = re.findall(r"-?\d+(?:,\d+)*(?:\.\d+)?", text)
    return normalize_num(nums[-1]) if nums else None


def is_gsm8k_correct(pred: Optional[float], gold: Optional[float]) -> bool:
    return pred is not None and gold is not None and abs(pred - gold) <= 1e-4


# ==================== MATH-500 LATEX + SYMPY GRADER ====================


def _fix_fracs(s: str) -> str:
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*\{", r"\\frac{\1}{", s)
    s = re.sub(r"\\frac\s*\{([^}]+)\}\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    return s


def _fix_sqrt(s: str) -> str:
    return re.sub(r"\\sqrt\s*([0-9a-zA-Z])", r"\\sqrt{\1}", s)


def normalize_math_str(s: str) -> str:
    if s is None:
        return ""
    s = str(s).strip().strip("$").strip()
    if s.startswith("\\(") and s.endswith("\\)"):
        s = s[2:-2].strip()
    if s.startswith("\\[") and s.endswith("\\]"):
        s = s[2:-2].strip()
    s = s.rstrip(".")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\cfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "").replace("\\ ", "")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("\\%", "%").replace("\\$", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("\\circ", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = _fix_fracs(s)
    s = _fix_sqrt(s)
    s = re.sub(r"\s+", "", s)
    if "=" in s and not any(c in s for c in ("(", "[", ",")):
        parts = s.split("=")
        if len(parts) == 2 and len(parts[0]) <= 3:
            s = parts[1]
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    return s


def _latex_to_sympy_str(s: str) -> str:
    out = s
    for _ in range(12):
        prev = out
        out = re.sub(r"\\sqrt\[([^\]]+)\]\{([^{}]+)\}", r"((\2)**(1/(\1)))", out)
        out = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", out)
        out = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", out)
        if out == prev:
            break
    out = out.replace("\\pi", "pi").replace("\\infty", "oo")
    out = out.replace("\\sin", "sin").replace("\\cos", "cos").replace("\\tan", "tan")
    out = out.replace("\\ln", "log").replace("\\log", "log")
    out = out.replace("^", "**").replace("{", "(").replace("}", ")")
    out = out.replace("%", "/100")
    return out


def _try_sympy_equal(a: str, b: str) -> bool:
    try:
        import sympy as sp
        from sympy.parsing.sympy_parser import (
            convert_xor,
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )

        trans = standard_transformations + (implicit_multiplication_application, convert_xor)
        ea = parse_expr(_latex_to_sympy_str(a), transformations=trans)
        eb = parse_expr(_latex_to_sympy_str(b), transformations=trans)
        if sp.simplify(ea - eb) == 0:
            return True
        try:
            if abs(complex(ea.evalf()) - complex(eb.evalf())) <= 1e-4:
                return True
        except Exception:
            pass
    except Exception:
        pass
    return False


def _split_top_level_commas(s: str) -> List[str]:
    parts, cur = [], []
    depth = 0
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def extract_math_pred(text: str) -> str:
    bx = extract_last_boxed(text)
    if bx is not None:
        return bx
    m = re.findall(r"(?:final answer is|answer is|therefore[, ]+)(.+)", text, flags=re.I)
    if m:
        lines = [ln.strip() for ln in m[-1].strip().splitlines() if ln.strip()]
        if lines:
            return lines[0]
    nums = re.findall(r"-?\d+(?:,\d+)*(?:\.\d+)?", text)
    return nums[-1] if nums else ""


def is_math_correct(pred_raw: str, gold_raw: str) -> bool:
    a = normalize_math_str(pred_raw)
    b = normalize_math_str(gold_raw)
    if not a or not b:
        return False
    if a == b:
        return True
    if len(a) >= 2 and len(b) >= 2 and a[0] == b[0] and a[-1] == b[-1] and a[0] in "([":
        pa = _split_top_level_commas(a[1:-1])
        pb = _split_top_level_commas(b[1:-1])
        if len(pa) == len(pb) and len(pa) > 1:
            return all(is_math_correct(x, y) for x, y in zip(pa, pb))
    na = normalize_num(a)
    nb = normalize_num(b)
    if na is not None and nb is not None:
        return abs(na - nb) <= 1e-4
    if len(a) <= 120 and len(b) <= 120:
        return _try_sympy_equal(a, b)
    return False
