"""Protein backbones from high-resolution crystal structures (Protein Data Bank).

The task: the orientation of residue j's frame relative to residue i's (the frames AlphaFold uses: origin at Cα, axes
from the N, Cα and C atoms), from the torsion angles between them. A window from residue i to i + n becomes 6n + 1
tokens: for each step a bond, ψ, a bond, ω, a bond, φ, and a final bond. Token types: 0 first bond, 1 ψ, 2 bond, 3 ω,
4 bond, 5 φ, 6 bond between residues, 7 last bond. Each token carries its angle (0 for bonds).
"""
import glob
import json
import math
import os
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from ..quaternion import rot_to_quat

N_TYPES = 8


def download(pdb_dir, n_proteins=600, max_resolution=1.8, seed=0):
    """Sample n_proteins single-protein X-ray entries (≤ max_resolution Å, 150–800 residues) from the RCSB search and
    download them to pdb_dir."""
    os.makedirs(pdb_dir, exist_ok=True)
    node = lambda attr, op, value: {"type": "terminal", "service": "text",
                                    "parameters": {"attribute": attr, "operator": op, "value": value}}
    query = {"query": {"type": "group", "logical_operator": "and", "nodes": [
        node("rcsb_entry_info.resolution_combined", "less_or_equal", max_resolution),
        node("exptl.method", "exact_match", "X-RAY DIFFRACTION"),
        node("rcsb_entry_info.polymer_entity_count_protein", "equals", 1),
        node("rcsb_entry_info.deposited_polymer_monomer_count", "range", {"from": 150, "to": 800})]},
        "return_type": "entry",
        "request_options": {"paginate": {"start": 0, "rows": 10000}, "results_content_type": ["experimental"]}}
    req = urllib.request.Request("https://search.rcsb.org/rcsbsearch/v2/query", data=json.dumps(query).encode(),
                                 headers={"Content-Type": "application/json"})
    ids = [r["identifier"] for r in json.load(urllib.request.urlopen(req))["result_set"]]
    ids = sorted(np.random.default_rng(seed).choice(ids, size=min(n_proteins, len(ids)), replace=False))

    def fetch(pid):
        path = os.path.join(pdb_dir, pid + ".pdb")
        if not os.path.exists(path):
            try:
                urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pid}.pdb", path)
            except Exception:
                return None
        return path
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(fetch, ids))


def parse_backbone(path, min_len=20):
    """Contiguous backbone segments (N, Cα, C coordinates) of the first model; alternate locations ' ' or 'A'.
    A segment ends wherever the peptide bond C(i)–N(i+1) is missing or longer than 1.7 Å."""
    chains = {}
    for line in open(path, errors="ignore"):
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("ATOM"):
            continue
        name, alt = line[12:16].strip(), line[16]
        if name not in ("N", "CA", "C") or alt not in (" ", "A"):
            continue
        key = (line[22:26], line[26])
        chains.setdefault(line[21], {}).setdefault(key, {})[name] = (float(line[30:38]), float(line[38:46]),
                                                                    float(line[46:54]))
    segs = []
    for res in chains.values():
        X = np.array([[r["N"], r["CA"], r["C"]] for r in res.values() if len(r) == 3])
        if len(X) < min_len:
            continue
        gap = np.linalg.norm(X[1:, 0] - X[:-1, 2], axis=1) > 1.7
        for s in np.split(X, np.where(gap)[0] + 1):
            if len(s) >= min_len:
                segs.append(s)
    return segs


def frames(X):
    """Residue frames (AlphaFold convention): columns e1 = Cα→C, e2 in the N–Cα–C plane, e3 = e1 × e2."""
    N, CA, C = X[:, 0], X[:, 1], X[:, 2]
    e1 = C - CA
    e1 /= np.linalg.norm(e1, axis=-1, keepdims=True)
    u = N - CA
    e2 = u - (u * e1).sum(-1, keepdims=True) * e1
    e2 /= np.linalg.norm(e2, axis=-1, keepdims=True)
    return np.stack([e1, e2, np.cross(e1, e2)], -1)


def dihedral(a, b, c, d):
    b0, b1, b2 = a - b, c - b, d - c
    b1n = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
    v = b0 - (b0 * b1n).sum(-1, keepdims=True) * b1n
    w = b2 - (b2 * b1n).sum(-1, keepdims=True) * b1n
    return np.arctan2((np.cross(b1n, v) * w).sum(-1), (v * w).sum(-1))


def torsions(X):
    """For each step k → k+1: (ψ_k, ω_k, φ_{k+1})."""
    N, CA, C = X[:, 0], X[:, 1], X[:, 2]
    psi = dihedral(N[:-1], CA[:-1], C[:-1], N[1:])
    omega = dihedral(CA[:-1], C[:-1], N[1:], CA[1:])
    phi = dihedral(C[:-1], N[1:], CA[1:], C[1:])
    return np.stack([psi, omega, phi], -1).astype(np.float32)


def window_tokens(tor):
    """tor: (n, 3) torsions for n steps → types (6n + 1,), angles (6n + 1,)."""
    types, ang = [], []
    for k in range(len(tor)):
        types += [0 if k == 0 else 6, 1, 2, 3, 4, 5]
        ang += [0.0, tor[k, 0], 0.0, tor[k, 1], 0.0, tor[k, 2]]
    types.append(7)
    ang.append(0.0)
    return np.array(types), np.array(ang, np.float32)


def features(types, ang):
    """Generic token features for the baselines: one-hot type, angle, cos, sin (zeros for padding)."""
    valid = (types >= 0).float().unsqueeze(-1)
    oh = F.one_hot(types.clamp(min=0), N_TYPES).float()
    return torch.cat([oh, ang[..., None], torch.cos(ang)[..., None], torch.sin(ang)[..., None]], -1) * valid


class Backbones:
    """Backbone segments of every structure file in pdb_dir, split by entry into train / validation / test."""

    def __init__(self, pdb_dir, split=(0.8, 0.1, 0.1), seed=0):
        files = sorted(glob.glob(os.path.join(pdb_dir, "*.pdb")))
        self.entries = {}
        for f in files:
            segs = parse_backbone(f)
            if segs:
                self.entries[os.path.basename(f)[:-4]] = [dict(X=s, R=frames(s), tor=torsions(s)) for s in segs]
        names = sorted(self.entries)
        random.Random(seed).shuffle(names)
        n_tr = int(split[0] * len(names))
        n_va = max(1, int(split[1] * len(names)))
        self.split = {"train": names[:n_tr], "val": names[n_tr:n_tr + n_va], "test": names[n_tr + n_va:]}

    def segments(self, split):
        return [s for n in self.split[split] for s in self.entries[n]]

    def summary(self):
        for k in self.split:
            segs = self.segments(k)
            print(f"{k}: {len(self.split[k])} entries, {len(segs)} segments, {sum(len(s['X']) for s in segs)} residues")

    def longest(self, split):
        return max(len(s["X"]) for s in self.segments(split))

    def windows(self, split, n_res, count, rng):
        """count windows of n_res steps (an int, or a (lo, hi) range) from random segments of the split.
        Returns types (B, T) with −1 padding, angles (B, T), lengths, target quaternions (B, 4) and the windows'
        (segment, start, steps) for the no-learning references."""
        segs = self.segments(split)
        lo, hi = (n_res, n_res) if np.isscalar(n_res) else n_res
        T_, A_, Q_, starts, tries = [], [], [], [], 0
        while len(T_) < count and tries < 100 * count:
            tries += 1
            s = segs[rng.integers(len(segs))]
            n = int(rng.integers(lo, hi + 1))
            if len(s["X"]) < n + 1:
                continue
            i = int(rng.integers(0, len(s["X"]) - n))
            R = s["R"][i].T @ s["R"][i + n]                                     # residue i+n in frame i
            t, a = window_tokens(s["tor"][i:i + n])
            T_.append(t)
            A_.append(a)
            Q_.append(rot_to_quat(R))
            starts.append((s, i, n))
        if not T_:
            raise ValueError(f"no segment of the {split} split is longer than {hi} residues")
        L = np.array([len(t) for t in T_])
        types = np.full((len(T_), L.max()), -1)
        ang = np.zeros((len(T_), L.max()), np.float32)
        for b, (t, a) in enumerate(zip(T_, A_)):
            types[b, :len(t)] = t
            ang[b, :len(a)] = a
        return (torch.from_numpy(types), torch.from_numpy(ang), torch.from_numpy(L),
                torch.from_numpy(np.array(Q_, np.float32)), starts)


# ---- reference without learning: rebuild the backbone with ideal geometry (Engh & Huber 1991) ----
BOND = dict(N_CA=1.458, CA_C=1.525, C_N=1.329)
ANGLE = dict(N_CA_C=math.radians(111.2), CA_C_N=math.radians(116.2), C_N_CA=math.radians(121.7))


def _place(a, b, c, length, angle, torsion):
    """NeRF: position of d with |cd| = length, ∠bcd = angle, dihedral(a, b, c, d) = torsion (batched)."""
    bc = c - b
    bc /= np.linalg.norm(bc, axis=-1, keepdims=True)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    m = np.stack([bc, np.cross(n, bc), n], -1)
    d2 = np.stack([-length * np.cos(angle) * np.ones_like(torsion), length * np.sin(angle) * np.cos(torsion),
                   length * np.sin(angle) * np.sin(torsion)], -1)
    return c + np.einsum("bij,bj->bi", m, d2)


def ideal_frames(tor):
    """tor: (B, n, 3) → ideal-geometry frames (B, n + 1, 3, 3) of the rebuilt residues."""
    B, n, _ = tor.shape
    N = np.zeros((B, 3))
    CA = np.tile([BOND["N_CA"], 0, 0], (B, 1)).astype(float)
    C = CA + BOND["CA_C"] * np.stack([-np.cos(ANGLE["N_CA_C"]) * np.ones(B), np.sin(ANGLE["N_CA_C"]) * np.ones(B),
                                      np.zeros(B)], -1)
    atoms = [(N, CA, C)]
    for k in range(n):
        Nn = _place(N, CA, C, BOND["C_N"], ANGLE["CA_C_N"], tor[:, k, 0])
        CAn = _place(CA, C, Nn, BOND["N_CA"], ANGLE["C_N_CA"], tor[:, k, 1])
        Cn = _place(C, Nn, CAn, BOND["CA_C"], ANGLE["N_CA_C"], tor[:, k, 2])
        N, CA, C = Nn, CAn, Cn
        atoms.append((N, CA, C))
    X = np.stack([np.stack(a, 1) for a in atoms], 1)                         # (B, n+1, 3 atoms, 3)
    return frames(X.reshape(-1, 3, 3)).reshape(B, n + 1, 3, 3)


def ideal_prediction(starts, wrong_order=False):
    """Orientation predicted by ideal geometry (or with the per-residue rotations multiplied in reverse order)."""
    n = starts[0][2]
    tor = np.stack([s["tor"][i:i + n] for s, i, _ in starts]).astype(float)
    R = ideal_frames(tor)
    if not wrong_order:
        Rel = np.einsum("bji,bjk->bik", R[:, 0], R[:, -1])
    else:
        steps = np.einsum("bnji,bnjk->bnik", R[:, :-1], R[:, 1:])
        Rel = np.tile(np.eye(3), (len(starts), 1, 1))
        for k in range(n - 1, -1, -1):
            Rel = Rel @ steps[:, k]
    return torch.from_numpy(rot_to_quat(Rel).astype(np.float32))
