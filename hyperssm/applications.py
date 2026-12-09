"""Models for the physical applications: a single quaternion channel whose transition is a learned function of the
input, and the baselines it is compared with (a selective complex diagonal SSM, a stack of them, and an LSTM).

Each HyperSSM here has 4 numbers of state, and its parameters are physical quantities: a gyroscope's calibration,
the rotations of real qubit gates, a protein backbone's bond geometry.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .quaternion import ordered_product, qexp
from .scan import affine_scan


def length_mask(x, L):
    """(B, T) float mask of the valid steps of right-padded sequences."""
    return (torch.arange(x.shape[1], device=x.device)[None] < L[:, None]).float()


# ================================================================================================ HyperSSM

class GyroHyperSSM(nn.Module):
    """One quaternion channel, transition exp(W ω_k + b): 12 parameters, a learned calibration of the sensor (scale,
    misalignment and bias). The output is the ordered product a_1 ⊗ ⋯ ⊗ a_T (body-frame composition). (The HyperSSM
    recurrence multiplies on the left; reading out the conjugate, a fixed linear map, gives this order.)"""

    def __init__(self):
        super().__init__()
        self.W = nn.Parameter(0.01 * torch.randn(3, 3))
        self.b = nn.Parameter(torch.zeros(3))

    def forward(self, x, L):
        v = (x @ self.W.T + self.b) * length_mask(x, L).unsqueeze(-1)
        return ordered_product(qexp(v))


class GateHyperSSM(nn.Module):
    """One quaternion channel, one learned transition per gate (q_t = exp(v_{g_t}) q_{t−1}); readout linear in the
    sign-invariant q qᵀ, which is exactly the Born rule for the Bloch vector."""

    def __init__(self, n_gates, d_out=3):
        super().__init__()
        self.v = nn.Parameter(torch.randn(n_gates, 3))
        iu = torch.triu_indices(4, 4)
        self.register_buffer("i0", iu[0])
        self.register_buffer("i1", iu[1])
        self.head = nn.Linear(10, d_out)

    def gates(self):
        """The learned gates as unit quaternions (n_gates, 4)."""
        return qexp(self.v.detach())

    def forward(self, tok, L):
        valid = (tok >= 0).float().unsqueeze(-1)
        q = ordered_product(qexp(self.v[tok.clamp(min=0)] * valid), reverse=True)
        return self.head((q.unsqueeze(-1) * q.unsqueeze(-2))[:, self.i0, self.i1])


class BackboneHyperSSM(nn.Module):
    """One quaternion channel over a protein backbone. A torsion token turns the frame by exp(α w_type), a rotation by
    its angle α about a learned axis; a bond token is a learned constant rotation: v = W (type ⊗ [1, α]), 48 parameters.
    The output is the ordered product along the chain, a_1 ⊗ ⋯ ⊗ a_T."""

    def __init__(self, n_types=8, torsion_types=(1, 3, 5), bond_types=(0, 2, 4, 6, 7)):
        super().__init__()
        W = torch.zeros(n_types, 2, 3)
        u = F.normalize(torch.randn(n_types, 3), dim=-1)
        W[list(torsion_types), 1] = 0.5 * u[list(torsion_types)]          # torsions: rotations by their angle
        W[list(bond_types), 0] = 0.3 * torch.randn(len(bond_types), 3)    # bonds: random small rotations
        self.W = nn.Parameter(W)

    def forward(self, types, ang, L):
        valid = (types >= 0).float().unsqueeze(-1)
        Wt = self.W[types.clamp(min=0)]                                    # (B, T, 2, 3)
        v = (Wt[:, :, 0] + ang[..., None] * Wt[:, :, 1]) * valid
        return ordered_product(qexp(v))


# ================================================================================================ baselines

class SelectiveCDiagonal(nn.Module):
    """Selective complex diagonal SSM (Mamba-style, commuting transitions):
    h_k = exp(Δ_k(−α + iθ_k)) ⊙ h_{k−1} + Δ_k B x_k, with Δ_k, θ_k input-dependent; MLP readout of h_T.
    K complex channels = 2K numbers of state. Output normalized (a unit quaternion) if normalize=True.

    b_before_alpha: create B before log α (the parameter order of the protein notebook; it only changes which random
    numbers each parameter draws for a given seed)."""

    def __init__(self, d_in, K=64, hidden=128, d_out=4, normalize=True, b_before_alpha=False):
        super().__init__()
        self.K, self.normalize = K, normalize
        self.dt = nn.Linear(d_in, K)
        self.theta = nn.Linear(d_in, K)
        if b_before_alpha:
            self.B = nn.Linear(d_in, 2 * K)
        self.log_alpha = nn.Parameter(torch.log(torch.rand(K) * 0.1 + 1e-3))
        if not b_before_alpha:
            self.B = nn.Linear(d_in, 2 * K)
        self.head = nn.Sequential(nn.Linear(2 * K, hidden), nn.GELU(), nn.Linear(hidden, d_out))

    def forward(self, x, L, chunk=32):
        """x: (B, T, d_in) features, right-padded; L: lengths (padding gets Δ = 0: no decay, no input)."""
        mask = length_mask(x, L)
        outs = []
        for i in range(0, x.shape[0], chunk):                  # chunked: the closed form is O(T·K) memory
            xb, m = x[i:i + chunk], mask[i:i + chunk].unsqueeze(-1)
            d = F.softplus(self.dt(xb)) * m
            log_a = torch.complex(-d * self.log_alpha.exp(), d * self.theta(xb))
            Bx = torch.view_as_complex(self.B(xb).view(*xb.shape[:2], self.K, 2).contiguous()) * d
            S = torch.cumsum(log_a, 1)                         # h_T = Σ_k exp(S_T − S_k) Δ_k B x_k
            h = (torch.exp(S[:, -1:] - S) * Bx).sum(1)
            outs.append(self.head(torch.cat([h.real, h.imag], -1)))
        out = torch.cat(outs)
        return F.normalize(out, dim=-1) if self.normalize else out


class CLayer(nn.Module):
    """One selective complex diagonal layer (Mamba-style) with a residual MLP, computed by an affine scan."""

    def __init__(self, d, K=32):
        super().__init__()
        self.K = K
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.dt, self.theta, self.B = nn.Linear(d, K), nn.Linear(d, K), nn.Linear(d, 2 * K)
        self.log_alpha = nn.Parameter(torch.log(torch.rand(K) * 0.05 + 1e-3))
        self.out = nn.Linear(2 * K, d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x, mask):
        u = self.norm1(x)
        dlt = F.softplus(self.dt(u)) * mask
        a = torch.exp(torch.complex(-dlt * self.log_alpha.exp(), dlt * self.theta(u)))
        b = torch.view_as_complex(self.B(u).view(*u.shape[:2], self.K, 2).contiguous()) * dlt
        h = affine_scan(a, b)
        x = x + self.out(torch.cat([h.real, h.imag], -1))
        return x + self.mlp(self.norm2(x))


class TokenCStack(nn.Module):
    """A stack of selective complex diagonal layers over tokens (−1 = padding); linear readout at the last step."""

    def __init__(self, n_tokens, d_out, d=64, layers=3):
        super().__init__()
        self.emb = nn.Embedding(n_tokens + 1, d)
        self.layers = nn.ModuleList(CLayer(d) for _ in range(layers))
        self.head = nn.Linear(d, d_out)

    def forward(self, tok, L):
        mask = (tok >= 0).float().unsqueeze(-1)
        x = self.emb(torch.where(tok >= 0, tok + 1, 0))
        for layer in self.layers:
            x = layer(x, mask)
        return self.head(x[torch.arange(len(L)), L - 1])


class LSTMReadout(nn.Module):
    """LSTM over features (B, T, d_in), linear readout at the last valid step; normalized if normalize=True."""

    def __init__(self, d_in, d_out, hidden=128, normalize=True):
        super().__init__()
        self.normalize = normalize
        self.lstm = nn.LSTM(d_in, hidden, batch_first=True)
        self.head = nn.Linear(hidden, d_out)

    def forward(self, x, L):
        out, _ = self.lstm(x)
        y = self.head(out[torch.arange(len(L)), L - 1])
        return F.normalize(y, dim=-1) if self.normalize else y


class TokenLSTM(nn.Module):
    """LSTM over tokens (−1 = padding) through a learned embedding."""

    def __init__(self, n_tokens, d_out, emb=32, hidden=128):
        super().__init__()
        self.emb = nn.Embedding(n_tokens + 1, emb)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True)
        self.head = nn.Linear(hidden, d_out)

    def forward(self, tok, L):
        out, _ = self.lstm(self.emb(torch.where(tok >= 0, tok + 1, 0)))
        return self.head(out[torch.arange(len(L)), L - 1])
