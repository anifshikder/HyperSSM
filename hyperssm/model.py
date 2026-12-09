"""HyperSSM: channels over a chosen number system (ℝ±, ℂ, ℍ, or a dense M_n(ℂ) block), stacked, each layer reading the
one below through its characters, with a linear readout.

* ``Algebra``: how a generator becomes a transition, how elements multiply, which characters χ(q) a layer above or
  the readout may read, and an optional finite lattice to snap to (``hard`` mode).
* ``HyperLayer``: one recurrence q_t = r_t exp(v_t) q_{t−1} + b_t, computed by a parallel scan. The generator is
  bilinear in the input token and in [1, χ(layer below at t−1)]. Decay r_t and input term b_t are optional; without
  them (the tracking regime) the layer is an exact product of transitions.
* ``HyperSSM``: a stack of layers and a linear readout on χ of the top layer (or χ_top ⊗ [1, χ_below]).

``hard`` mode projects every transition onto its algebra's lattice (exact ±1, n-th roots of unity), so a snapped
model is an exact finite-group representation and is correct at every length. ``straight_through=True`` uses the
projected values in the forward pass and the continuous ones in the backward pass.
"""
import math

import torch
import torch.nn as nn

from .quaternion import qexp_stable, qmul
from .scan import affine_scan, prefix_scan


# ================================================================================================ algebras

class Algebra:
    name, gdim, wdim = "", 0, 0

    def __init__(self, lattice=None):
        self.lattice = lattice

    def identity(self, shape, device):
        raise NotImplementedError

    def transition(self, g, hard):          # unit element from generator g (…, gdim)
        raise NotImplementedError

    def write(self, w, hard):               # input term b from raw parameters (…, wdim)
        raise NotImplementedError

    def mul(self, a, b):
        raise NotImplementedError

    def scale(self, a, r):
        return a * r[..., None]

    def chi_dim(self, degree=1):
        raise NotImplementedError

    def chi(self, q, degree=1):             # characters (…, chi_dim)
        raise NotImplementedError


class Real(Algebra):
    """ℝ±: one real number per channel. Transition tanh(g) ∈ (−1, 1); lattice: exactly ±1."""
    name, gdim, wdim = "ℝ±", 1, 1

    def identity(self, shape, device):
        return torch.ones(*shape, 1, device=device)

    def transition(self, g, hard):
        return torch.sign(g) + (g == 0) if hard else torch.tanh(g)

    def write(self, w, hard):
        return w.round().clamp(-1, 1) if hard else w

    def mul(self, a, b):
        return a * b

    def chi_dim(self, degree=1):
        return degree

    def chi(self, q, degree=1):
        return torch.cat([q ** k for k in range(1, degree + 1)], -1)


class Complex(Algebra):
    """ℂ: one complex number per channel. Transition e^{iθ}; lattice: n-th roots of unity."""
    name, gdim, wdim = "ℂ", 1, 2

    def identity(self, shape, device):
        return torch.ones(*shape, 1, dtype=torch.cfloat, device=device)

    def _round(self, ang):
        if not self.lattice:
            return ang
        step = 2 * math.pi / self.lattice
        return torch.round(ang / step) * step

    def angle(self, g, hard):
        return self._round(g) if hard else g

    def transition(self, g, hard):
        return torch.polar(torch.ones_like(g), self.angle(g, hard))

    def write(self, w, hard):
        b = torch.complex(w[..., :1], w[..., 1:])
        if hard:
            b = torch.polar(b.abs().round().clamp(max=1), self._round(torch.angle(b)))
        return b

    def mul(self, a, b):
        return a * b

    def scale(self, a, r):
        return a * r[..., None].to(a.dtype)

    def chi_dim(self, degree=1):
        return 2 * degree

    def chi(self, q, degree=1):
        return torch.cat([torch.cat([(q ** k).real, (q ** k).imag], -1) for k in range(1, degree + 1)], -1)


class Quaternion(Algebra):
    """ℍ: one unit quaternion per channel. Transition exp(v), v a pure quaternion (SU(2)).

    chi="chars": the sign-invariant characters q qᵀ (10 numbers; the readout ignores q ↦ −q);
    chi="raw":   q itself (4 numbers; for groups such as Q8 that contain −1);
    chi="both":  [q, q qᵀ] (14 numbers).
    """
    name, gdim, wdim = "ℍ", 3, 4
    TRIU = torch.triu_indices(4, 4)

    def __init__(self, lattice=None, chi="chars"):
        super().__init__(lattice)
        assert chi in ("chars", "raw", "both")
        self.chi_mode = chi

    def identity(self, shape, device):
        e = torch.zeros(*shape, 4, device=device)
        e[..., 0] = 1
        return e

    def transition(self, g, hard):
        return qexp_stable(g)

    def write(self, w, hard):
        return w

    def mul(self, a, b):
        return qmul(a, b)

    def chi_dim(self, degree=1):
        return {"chars": 10, "raw": 4, "both": 14}[self.chi_mode]

    def chi(self, q, degree=1):
        if self.chi_mode == "raw":
            return q
        i, j = self.TRIU.to(q.device)
        qq = (q.unsqueeze(-1) * q.unsqueeze(-2))[..., i, j]
        return qq if self.chi_mode == "chars" else torch.cat([q, qq], -1)


class MatComplex(Algebra):
    """M_n(ℂ): a dense complex n×n block acting on a vector state h ∈ ℂⁿ (h_0 = e_1). Transitions are general complex
    matrices (not unitary: maps such as "× 0" are allowed); characters are the normalized state h/|h|."""

    def __init__(self, n=16, lattice=None):
        super().__init__(lattice)
        self.n, self.name = n, f"M{n}(ℂ)"

    def chi_dim(self, degree=1):
        return 2 * self.n

    def chi(self, q, degree=1):
        h = q / (q.abs().pow(2).sum(-1, keepdim=True).sqrt() + 1e-30)
        return torch.cat([h.real, h.imag], -1)


ALGEBRAS = {"R": Real, "C": Complex, "H": Quaternion}


# ================================================================================================ layers

def _pair_tokens(x, vocab):
    """(previous, current) token pairs; previous token 0 = none."""
    prev = torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], 1)
    return prev * vocab + x


class HyperLayer(nn.Module):
    """K channels over one algebra. Tables are indexed by the input token (or by the (previous, current) token pair,
    conv="pair") and contracted with z = [1, χ(layer below at t−1)]."""

    def __init__(self, vocab, algebra, K=1, conv="none", couple_dim=0, decay=False, input_term=False):
        super().__init__()
        self.alg, self.K, self.conv, self.vocab = algebra, K, conv, vocab
        self.decay, self.input_term = decay, input_term
        V = vocab * vocab if conv == "pair" else vocab
        C = 1 + couple_dim
        g = torch.randn(V, C, K, algebra.gdim)
        if isinstance(algebra, Complex):
            g[:, 0] = torch.rand(V, K, 1) * 2 * math.pi              # angles: cover the circle
        if isinstance(algebra, Real):
            g = g * 1.5
        self.E = nn.Parameter(g)
        self.R = nn.Parameter(torch.randn(V, C, K)) if decay else None
        self.W = nn.Parameter(torch.randn(V, C, K, algebra.wdim) * 0.5) if input_term else None

    def tokens(self, x):
        return _pair_tokens(x, self.vocab) if self.conv == "pair" else x

    def forward(self, x, z, hard, st=False):
        tok, live = self.tokens(x), (x > 0)
        B, T = x.shape
        alg = self.alg
        mix = lambda soft, exact: exact if hard else (soft + (exact - soft).detach() if st else soft)
        g = torch.einsum("btc,btckg->btkg", z, self.E[tok])
        a = mix(alg.transition(g, False), alg.transition(g, True))
        ident = alg.identity((B, T, self.K), x.device)
        a = torch.where(live[..., None, None], a, ident)                    # padding = identity
        if not (self.decay or self.input_term):                             # tracking regime
            if isinstance(alg, Complex):                                     # exact phase accumulation
                ang = mix(g, alg.angle(g, True)) * live[..., None, None]
                return torch.polar(torch.ones_like(ang), torch.cumsum(ang, 1))
            if isinstance(alg, Real):
                return torch.cumprod(a, 1)
            return prefix_scan(a, alg.mul)
        if self.decay:
            r = torch.sigmoid(torch.einsum("btc,btck->btk", z, self.R[tok]))
            r = mix(r, r.round())
            a = torch.where(live[..., None, None], alg.scale(a, r), ident)
        if self.input_term:
            w = torch.einsum("btc,btckw->btkw", z, self.W[tok])
            b = mix(alg.write(w, False), alg.write(w, True))
            b = b * live[..., None, None].to(b.dtype)
        else:
            b = torch.zeros_like(ident)
        b = torch.cat([alg.mul(a[:, :1], ident[:, :1]) + b[:, :1], b[:, 1:]], 1)   # start from the identity
        return affine_scan(a, b, alg.mul)


class MatrixLayer(nn.Module):
    """One M_n(ℂ) channel: h_t = A(u_t) h_{t−1}, A from a table over the token (or the (previous, current) pair).
    Prefix products are rescaled at every scan step; the readout is scale-invariant, so this is exact."""

    def __init__(self, vocab, alg, conv="pair", init=0.3):
        super().__init__()
        self.alg, self.vocab, self.conv = alg, vocab, conv
        n = alg.n
        V = vocab * vocab if conv == "pair" else vocab
        A = torch.eye(n, dtype=torch.cfloat).repeat(V, 1, 1) + init * torch.randn(V, n, n, dtype=torch.cfloat) / math.sqrt(n)
        self.A = nn.Parameter(torch.view_as_real(A))

    def forward(self, x, z, hard, st=False):
        tok = _pair_tokens(x, self.vocab) if self.conv == "pair" else x
        n = self.alg.n
        A = torch.view_as_complex(self.A)[tok]
        A = torch.where((x > 0)[..., None, None], A, torch.eye(n, dtype=torch.cfloat, device=x.device))
        T, d = A.shape[1], 1
        while d < T:
            P = A[:, d:] @ A[:, :-d]
            P = P / (P.abs().pow(2).sum((-1, -2), keepdim=True).sqrt() + 1e-30)
            A = torch.cat([A[:, :d], P], 1)
            d *= 2
        return A[..., :, 0].unsqueeze(2)                                     # (B, T, 1, n): P_t e_1


# ================================================================================================ the stack

class HyperSSM(nn.Module):
    """A stack of HyperLayers with a linear readout.

    layers: list of dicts, one per layer, bottom first, with keys
        alg ("R", "C", "H" or "M"), K (channels, default 1), conv ("none" or "pair"), decay, input_term,
        lattice (ℂ: n of the n-th roots of unity), couple_degree (degree of χ read from the layer below),
        chi (ℍ: "chars", "raw" or "both"), n (M: block size).
    readout: "top" (χ of the top layer) or "tensor" (χ_top ⊗ [1, χ_below]).
    """

    def __init__(self, vocab, classes, layers, readout="top", readout_degree=1, straight_through=False):
        super().__init__()
        self.specs, self.readout, self.rdeg, self.st = layers, readout, readout_degree, straight_through
        self.algs, mods, prev_alg, prev_K = [], [], None, None
        for spec in layers:
            if spec["alg"] == "M":                                           # dense complex block (no coupling input)
                alg = MatComplex(n=spec.get("n", 16))
                mods.append(MatrixLayer(vocab, alg, spec.get("conv", "pair")))
                self.algs.append(alg)
                prev_alg, prev_K = alg, 1
                continue
            kw = {"chi": spec.get("chi", "chars")} if spec["alg"] == "H" else {}
            alg = ALGEBRAS[spec["alg"]](lattice=spec.get("lattice"), **kw)
            cdim = prev_K * prev_alg.chi_dim(spec.get("couple_degree", 1)) if prev_alg is not None else 0
            mods.append(HyperLayer(vocab, alg, spec.get("K", 1), spec.get("conv", "none"), cdim,
                                   spec.get("decay", False), spec.get("input_term", False)))
            self.algs.append(alg)
            prev_alg, prev_K = alg, spec.get("K", 1)
        self.layers = nn.ModuleList(mods)
        fdim = layers[-1].get("K", 1) * self.algs[-1].chi_dim(readout_degree)
        if readout == "tensor":
            fdim *= 1 + layers[-2].get("K", 1) * self.algs[-2].chi_dim(1)
        self.head = nn.Linear(fdim, classes)
        self.register_buffer("hard_flag", torch.zeros(()))

    @property
    def hard(self):
        return bool(self.hard_flag > 0)

    @hard.setter
    def hard(self, v):
        self.hard_flag.fill_(1.0 if v else 0.0)

    def chi(self, i, q, degree=1):
        return self.algs[i].chi(q, degree).flatten(2)

    def states(self, x, hard=None):
        """States of every layer, bottom first: a list of (B, T, K, state dim)."""
        hard = self.hard if hard is None else hard
        qs, (B, T) = [], x.shape
        one = torch.ones(B, T, 1, device=x.device)
        for i, layer in enumerate(self.layers):
            if i == 0:
                z = one
            else:
                d = self.specs[i].get("couple_degree", 1)
                c = self.chi(i - 1, qs[-1], d)
                c0 = self.chi(i - 1, self.algs[i - 1].identity((B, 1, self.specs[i - 1].get("K", 1)), x.device), d)
                z = torch.cat([one, torch.cat([c0, c[:, :-1]], 1)], -1)    # layer below at t−1
            qs.append(layer(x, z, hard, self.st))
        return qs

    def forward(self, x):
        qs = self.states(x)
        f = self.chi(len(qs) - 1, qs[-1], self.rdeg)
        if self.readout == "tensor":
            lo = self.chi(len(qs) - 2, qs[-2], 1)
            f = (f.unsqueeze(-1) * torch.cat([torch.ones_like(lo[..., :1]), lo], -1).unsqueeze(-2)).flatten(2)
        return self.head(f)

    @property
    def algebra(self):
        return " → ".join(a.name + (f"×{s.get('K', 1)}" if s.get("K", 1) > 1 else "") for a, s in zip(self.algs, self.specs))

    @property
    def state_size(self):
        """Real numbers of state: 1 per ℝ channel, 2 per ℂ, 4 per ℍ, 2n per M_n(ℂ)."""
        per = {"R": 1, "C": 2, "H": 4}
        return sum(per[s["alg"]] * s.get("K", 1) if s["alg"] != "M" else 2 * s.get("n", 16) for s in self.specs)
