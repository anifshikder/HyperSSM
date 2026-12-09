"""Quaternions: products, the exponential map, ordered products, and rotation conversions.

Convention: a quaternion is stored as (w, x, y, z), with w the real part. Torch functions act on the last dimension
and broadcast; functions ending in ``_np`` are their NumPy counterparts.
"""
import math

import numpy as np
import torch

# ----------------------------------------------------------------------------------------------- torch


def qmul(p, q):
    """Hamilton product p ⊗ q."""
    pw, px, py, pz = p.unbind(-1)
    qw, qx, qy, qz = q.unbind(-1)
    return torch.stack([pw * qw - px * qx - py * qy - pz * qz,
                        pw * qx + px * qw + py * qz - pz * qy,
                        pw * qy - px * qz + py * qw + pz * qx,
                        pw * qz + px * qy - py * qx + pz * qw], -1)


def qexp(v):
    """exp of the pure quaternion v (…, 3): the unit quaternion [cos|v|, sin|v| v/|v|], a rotation by 2|v|."""
    th = v.norm(dim=-1, keepdim=True)
    return torch.cat([torch.cos(th), torch.sinc(th / math.pi) * v], -1)


def qexp_stable(v, eps=1e-12):
    """Same map as :func:`qexp`, with |v| computed as sqrt(|v|² + eps) (the form used by the HyperSSM layers)."""
    n = torch.sqrt((v * v).sum(-1, keepdim=True) + eps)
    return torch.cat([torch.cos(n), torch.sin(n) / n * v], -1)


def identity_like(a, n):
    """n identity quaternions with the batch shape and dtype of a (B, T, 4)."""
    e = a.new_zeros(a.shape[0], n, 4)
    e[..., 0] = 1
    return e


def ordered_product(a, reverse=False):
    """Ordered product of a sequence of quaternions a (B, T, 4), as a log-depth tree (the parallel scan's reduction).

    reverse=False: a_1 ⊗ a_2 ⊗ ⋯ ⊗ a_T (frames composed along a chain, body-frame integration).
    reverse=True:  a_T ⊗ ⋯ ⊗ a_2 ⊗ a_1 (the HyperSSM recurrence q_t = a_t q_{t−1}; gates applied in turn).
    """
    T = a.shape[1]
    T2 = 1 << max(0, (T - 1).bit_length())
    if T2 > T:
        a = torch.cat([a, identity_like(a, T2 - T)], 1)
    while a.shape[1] > 1:
        a = qmul(a[:, 1::2], a[:, 0::2]) if reverse else qmul(a[:, 0::2], a[:, 1::2])
    return a[:, 0]


def angle_deg(qp, qt):
    """Rotation angle (degrees) between two unit quaternions, sign-invariant (q and −q are the same rotation)."""
    return torch.rad2deg(2 * torch.arccos(torch.clamp((qp * qt).sum(-1).abs(), max=1.0)))


# ----------------------------------------------------------------------------------------------- numpy


def qmul_np(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def conj_np(q):
    return q * np.array([1, -1, -1, -1])


def q_axis_angle(axis, angle):
    """Unit quaternion of the rotation by `angle` (radians) about `axis`."""
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    return np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) * axis])


def quat_from_v(v):
    """exp(v) for one generator v (3,)."""
    n = np.linalg.norm(v)
    return np.r_[np.cos(n), np.sin(n) / max(n, 1e-12) * v]


def rotmat(q):
    """3×3 rotation matrix of a quaternion (normalized first)."""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def rot_angle_axis(R):
    """Rotation angle (degrees) and unit axis of a rotation matrix."""
    ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    w, V = np.linalg.eig(R)
    ax = np.real(V[:, np.argmin(abs(w - 1))])
    return ang, ax / np.linalg.norm(ax)


def rot_dist(A, B):
    """Angle (degrees) of the rotation taking B to A."""
    return np.degrees(np.arccos(np.clip((np.trace(A.T @ B) - 1) / 2, -1, 1)))


def rot_to_v(R):
    """A generator v with exp(v) a unit quaternion of the rotation R (sign chosen with w ≥ 0; robust at 180°)."""
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    q = np.array([w, x, y, z])
    q = q if q[0] >= 0 else -q
    return q[1:] / max(np.linalg.norm(q[1:]), 1e-12) * np.arccos(np.clip(q[0], -1, 1))


def rot_to_quat(R):
    """Rotation matrices (…, 3, 3) → unit quaternions (…, 4), w first (Shepperd's method, vectorized)."""
    m = R
    t = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    q = np.stack([1 + t, 1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2],
                  1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2], 1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2]], -1)
    k = np.argmax(q, -1)
    out = np.zeros(m.shape[:-2] + (4,))
    for i in range(4):
        sel = k == i
        mm = m[sel]
        s = np.sqrt(np.maximum(q[sel, i], 1e-12)) * 2
        if i == 0:
            out[sel] = np.stack([s / 4, (mm[:, 2, 1] - mm[:, 1, 2]) / s, (mm[:, 0, 2] - mm[:, 2, 0]) / s,
                                 (mm[:, 1, 0] - mm[:, 0, 1]) / s], -1)
        if i == 1:
            out[sel] = np.stack([(mm[:, 2, 1] - mm[:, 1, 2]) / s, s / 4, (mm[:, 0, 1] + mm[:, 1, 0]) / s,
                                 (mm[:, 0, 2] + mm[:, 2, 0]) / s], -1)
        if i == 2:
            out[sel] = np.stack([(mm[:, 0, 2] - mm[:, 2, 0]) / s, (mm[:, 0, 1] + mm[:, 1, 0]) / s, s / 4,
                                 (mm[:, 1, 2] + mm[:, 2, 1]) / s], -1)
        if i == 3:
            out[sel] = np.stack([(mm[:, 1, 0] - mm[:, 0, 1]) / s, (mm[:, 0, 2] + mm[:, 2, 0]) / s,
                                 (mm[:, 1, 2] + mm[:, 2, 1]) / s, s / 4], -1)
    return out / np.linalg.norm(out, axis=-1, keepdims=True)
