"""Structure-preserving dual-branch edge router and dynamic-bit decision rule.

Implements:
  - FactorizedPITRouter: Dual-branch lightweight MLP estimating call value V_t
    and monotonic conditional coverage probabilities 0 < q_{t,2} < q_{t,4} < 1
    (Section IV-B, Eq. (12)-(14)).
  - DirectVoIRouter: Unfactorized ablation predicting (P(rescue_K), P(harm_K))
    independently for K in {2, 4, 8}.
  - select_dynamic_k: O(1) closed-form per-step decision rule (Eq. (13), P_1')
    with smallest-K tie-breaking (Remark 1).
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FactorizedPITRouter(nn.Module):
    """Lightweight dual-branch edge router for factorized pragmatic VoI control.

    Parameter footprint:
      - 104,774 params (~0.20 MB in FP16) for Qwen2.5-0.5B (h_dim=896, s_dim=22)
      - 168,774 params (~0.32 MB in FP16) for Qwen2.5-1.5B (h_dim=1536, s_dim=22)

    Structural factorization: VoI_t(K) ~= V_t * q_{t,K}, with:
      - Branch A (Call Value): V_t = P(rescue_8) - P(harm_8)
        (+ optional validation-calibrated bounded advantage tie-breaker beta_adv)
      - Branch B (Monotonic Coverage): q_{t,4} = sigmoid(z_4),
        q_{t,2} = q_{t,4} * sigmoid(z_{2|4}), guaranteeing 0 < q_{t,2} < q_{t,4} < 1.
    """

    def __init__(self, h_dim: int = 896, s_dim: int = 22, hid: int = 64, dropout: float = 0.30):
        super().__init__()
        self.v_h = nn.Sequential(
            nn.LayerNorm(h_dim),
            nn.Dropout(dropout),
            nn.Linear(h_dim, hid),
            nn.GELU(),
            nn.Dropout(dropout * 0.8),
        )
        self.v_s = nn.Sequential(nn.Linear(s_dim, hid), nn.GELU())
        self.v_trunk = nn.Sequential(
            nn.Linear(hid * 2, hid),
            nn.GELU(),
            nn.Dropout(dropout * 0.8),
        )
        self.head_res8 = nn.Linear(hid, 1)
        self.head_harm8 = nn.Linear(hid, 1)
        self.head_dis8 = nn.Linear(hid, 1)
        self.head_adv8 = nn.Linear(hid, 1)

        self.q_h = nn.Sequential(
            nn.LayerNorm(h_dim),
            nn.Dropout(dropout),
            nn.Linear(h_dim, 32),
            nn.GELU(),
        )
        self.q_s = nn.Sequential(nn.Linear(s_dim, 48), nn.GELU())
        self.q_trunk = nn.Sequential(
            nn.Linear(80, 48),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.head_q4 = nn.Linear(48, 1)
        self.head_q2_given_4 = nn.Linear(48, 1)

    def forward_value(
        self, h: torch.Tensor, s: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.v_trunk(torch.cat([self.v_h(h), self.v_s(s)], dim=-1))
        return (
            self.head_res8(z).squeeze(-1),
            self.head_harm8(z).squeeze(-1),
            self.head_dis8(z).squeeze(-1),
            F.softplus(self.head_adv8(z)).squeeze(-1),
        )

    def forward_coverage(self, h: torch.Tensor, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.q_trunk(torch.cat([self.q_h(h), self.q_s(s)], dim=-1))
        return self.head_q4(z).squeeze(-1), self.head_q2_given_4(z).squeeze(-1)

    def predict_voi(
        self, h: torch.Tensor, s: torch.Tensor, beta_adv: float = 0.0
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        r8, h8, _, a8 = self.forward_value(h, s)
        p_res = torch.sigmoid(r8)
        p_harm = torch.sigmoid(h8)
        v_call = (p_res - p_harm) + beta_adv * a8 * (1.0 - p_harm)
        lg_q4, lg_q2_g4 = self.forward_coverage(h, s)
        q4 = torch.sigmoid(lg_q4)
        q2 = q4 * torch.sigmoid(lg_q2_g4)
        return v_call, q2, q4, p_res, p_harm, a8


class DirectVoIRouter(nn.Module):
    """Unfactorized ablation baseline predicting VoI_t(K) directly for K in {2, 4, 8}."""

    def __init__(self, h_dim: int = 896, s_dim: int = 22, hid: int = 80, dropout: float = 0.30):
        super().__init__()
        self.enc_h = nn.Sequential(
            nn.LayerNorm(h_dim),
            nn.Dropout(dropout),
            nn.Linear(h_dim, hid),
            nn.GELU(),
            nn.Dropout(dropout * 0.8),
        )
        self.enc_s = nn.Sequential(nn.Linear(s_dim, hid), nn.GELU())
        self.trunk = nn.Sequential(
            nn.Linear(hid * 2, hid),
            nn.GELU(),
            nn.Dropout(dropout * 0.8),
        )
        self.head_res = nn.Linear(hid, 3)   # K = 2, 4, 8
        self.head_harm = nn.Linear(hid, 3)  # K = 2, 4, 8

    def forward(self, h: torch.Tensor, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.trunk(torch.cat([self.enc_h(h), self.enc_s(s)], dim=-1))
        return self.head_res(z), self.head_harm(z)

    def predict_direct_voi(
        self, h: torch.Tensor, s: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lr, lh = self.forward(h, s)
        voi = torch.sigmoid(lr) - torch.sigmoid(lh)  # [B, 3] for K = 2, 4, 8
        return voi[:, 0], voi[:, 1], voi[:, 2]


def step_communication_cost(k: int, c_call: float = 1.0, c_bit: float = 0.50) -> float:
    """Scalarized per-step communication cost C(K) = c_call * I(K>0) + c_bit * b(K)."""
    if k == 0:
        return 0.0
    if k == 2:
        bits = 1.0
    elif k == 4:
        bits = 2.0
    elif k == 8:
        bits = 3.0
    else:
        raise ValueError(f"Unsupported candidate size K={k}; expected one of {{0, 2, 4, 8}}.")
    return float(c_call + c_bit * bits)


def select_dynamic_k(
    v_call: float,
    q2: float,
    q4: float,
    lam: float,
    c_call: float = 1.0,
    c_bit: float = 0.50,
) -> int:
    """Closed-form O(1) dynamic-bit decision rule (P_1', Eq. (13)) over K in {0, 2, 4, 8}.

    Maximizes { V_t * q_{t,K} - lam * C(K) } with q_{t,0} = 0 and q_{t,8} = 1,
    breaking ties strictly in favor of the smallest K (Remark 1).
    """
    best_k = 0
    best_u = 0.0
    for k, qk, bits in ((2, q2, 1.0), (4, q4, 2.0), (8, 1.0, 3.0)):
        u = v_call * qk - lam * (c_call + c_bit * bits)
        if u > best_u:
            best_u = u
            best_k = k
    return best_k


def load_factorized_router(ckpt_path: str, device: torch.device):
    """Load a FactorizedPITRouter checkpoint along with normalization tensors and metadata."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    router = FactorizedPITRouter(h_dim=int(ckpt["h_dim"]), s_dim=int(ckpt["s_dim"])).to(device).eval()
    router.load_state_dict(ckpt["state_dict"], strict=True)
    s_mean_t = torch.tensor(ckpt["s_mean"], dtype=torch.float32, device=device).unsqueeze(0)
    s_std_t = torch.tensor(ckpt["s_std"], dtype=torch.float32, device=device).unsqueeze(0)
    meta = {
        "h_dim": int(ckpt["h_dim"]),
        "s_dim": int(ckpt["s_dim"]),
        "c_call": float(ckpt.get("c_call", 1.0)),
        "c_bit": float(ckpt.get("c_bit", 0.50)),
        "beta_adv": float(ckpt.get("beta_adv", 0.0)),
        "n_params": int(ckpt.get("n_params", sum(p.numel() for p in router.parameters()))),
    }
    return router, s_mean_t, s_std_t, meta


def load_direct_router(ckpt_path: str, device: torch.device):
    """Load a DirectVoIRouter ablation checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    router = DirectVoIRouter(h_dim=int(ckpt["h_dim"]), s_dim=int(ckpt["s_dim"])).to(device).eval()
    router.load_state_dict(ckpt["state_dict"], strict=True)
    s_mean_t = torch.tensor(ckpt["s_mean"], dtype=torch.float32, device=device).unsqueeze(0)
    s_std_t = torch.tensor(ckpt["s_std"], dtype=torch.float32, device=device).unsqueeze(0)
    return router, s_mean_t, s_std_t
