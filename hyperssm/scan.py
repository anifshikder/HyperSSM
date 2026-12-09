"""Parallel scans (Hillis–Steele, O(log T) steps) over any associative product."""
import torch


def prefix_scan(a, mul):
    """Inclusive scan along dim 1: P_t = a_t · … · a_1."""
    T, d = a.shape[1], 1
    while d < T:
        a = torch.cat([a[:, :d], mul(a[:, d:], a[:, :-d])], 1)
        d *= 2
    return a


def affine_scan(a, b, mul=torch.mul):
    """h_t = a_t · h_{t−1} + b_t with h_0 = 0, as a parallel scan over affine maps."""
    T, d = a.shape[1], 1
    while d < T:
        a, b = (torch.cat([a[:, :d], mul(a[:, d:], a[:, :-d])], 1),
                torch.cat([b[:, :d], mul(a[:, d:], b[:, :-d]) + b[:, d:]], 1))
        d *= 2
    return b
