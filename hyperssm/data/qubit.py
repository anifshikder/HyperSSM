"""Single-qubit circuits. Gates are unit quaternions (SU(2)); the measurement statistics are given by the Bloch vector
r = (⟨X⟩, ⟨Y⟩, ⟨Z⟩) of U|0⟩, P(±) = (1 ± r_i)/2 in each basis."""
import math

import numpy as np
import torch

from ..quaternion import ordered_product, q_axis_angle, qmul_np

IDEAL = {                                                   # Bloch-sphere rotations (global phases are irrelevant)
    "H": q_axis_angle([1, 0, 1], math.pi),                 # π about (x + z)/√2
    "S": q_axis_angle([0, 0, 1], math.pi / 2),             # π/2 about z
    "T": q_axis_angle([0, 0, 1], math.pi / 4),             # π/4 about z
}
GATESETS = {"clifford": ["H", "S"], "clifford_T": ["H", "S", "T"]}


def imperfect(gates, over_rotation=0.02, axis_tilt_deg=2.0, seed=123):
    """Each gate over-rotates by a fixed relative error (±over_rotation) about an axis tilted by axis_tilt_deg,
    drawn once per gate."""
    rng = np.random.default_rng(seed)
    out = {}
    for g in gates:
        q = IDEAL[g]
        ang = 2 * math.acos(np.clip(q[0], -1, 1))
        axis = q[1:] / np.linalg.norm(q[1:])
        tilt = np.cross(axis, rng.normal(size=3))
        tilt /= np.linalg.norm(tilt)
        axis2 = np.cos(math.radians(axis_tilt_deg)) * axis + np.sin(math.radians(axis_tilt_deg)) * tilt
        out[g] = q_axis_angle(axis2, ang * (1 + over_rotation * rng.choice([-1, 1])))
    return out


def bloch_np(q):
    """Bloch vector of U|0⟩ for the rotation q (…, 4): R(q) applied to ẑ."""
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)


def bloch(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)


def circuits(gates, true_q, lengths, n, rng):
    """Random circuits (tokens (n, T), −1 = padding; lengths; Bloch vectors after the true gates, applied in turn)."""
    L = np.full(n, lengths) if np.isscalar(lengths) else rng.integers(lengths[0], lengths[1] + 1, n)
    T = int(L.max())
    tok = rng.integers(0, len(gates), (n, T))
    tok[np.arange(T)[None] >= L[:, None]] = -1
    Q = np.tile([1.0, 0, 0, 0], (n, 1))
    G = np.stack([true_q[g] for g in gates])
    for t in range(T):
        live = tok[:, t] >= 0
        Q[live] = qmul_np(G[tok[live, t]], Q[live])                      # later gates multiply on the left
    return torch.from_numpy(tok), torch.from_numpy(L), torch.from_numpy(bloch_np(Q).astype(np.float32))


def simulator(gates, q_used):
    """No learning: simulate the circuit with the given gates (the ideal ones, as the reference)."""
    G = torch.tensor(np.stack([q_used[g] for g in gates]), dtype=torch.float32)

    def f(tok, L):
        valid = (tok >= 0).float().unsqueeze(-1)
        ident = torch.tensor([1.0, 0, 0, 0], device=tok.device)
        a = G.to(tok.device)[tok.clamp(min=0)] * valid + (1 - valid) * ident
        return bloch(ordered_product(a, reverse=True))
    return f


def rotation_angle_deg(q):
    return math.degrees(2 * math.acos(min(1.0, abs(float(q[0])))))


def axis_angle_deg(q1, q2):
    """Angle between two gates' rotation axes (degrees, sign-invariant)."""
    def axis(q):
        v = np.asarray(q[1:], float)
        return v / np.linalg.norm(v) * (1 if q[0] >= 0 else -1)
    return math.degrees(math.acos(min(1.0, abs(float(np.dot(axis(q1), axis(q2)))))))
