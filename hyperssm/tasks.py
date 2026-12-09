"""State-tracking tasks.

* FSA tasks of Terzić et al. (NeurIPS 2025): parity, even pairs, cycle navigation, modular arithmetic (same tokens,
  targets and vocabularies as their ``fl_tasks``).
* Group word problems over Q8, D8, A5 and S5. Task "G_n" uses n tokens: two standard generators plus n − 2 random
  non-identity elements (fixed seed 12345 + n); with n = |G| every element (identity included) is a token. The target
  is the composition π_T = g_T ∘ … ∘ g_1.

Every generator ``gen(B, lmin, lmax, rng)`` returns zero-padded tokens (B, lmax), final targets (B,) and lengths (B,).
Group generators also set ``gen.last_all`` (B, lmax), the target after every prefix.
"""
import itertools
from dataclasses import dataclass
from functools import lru_cache

import numpy as np


def _lengths(B, lmin, lmax, rng):
    return rng.integers(lmin, lmax + 1, B)


# ================================================================================================ FSA tasks

def gen_parity(B, lmin, lmax, rng):
    L = _lengths(B, lmin, lmax, rng)
    x = rng.integers(1, 3, (B, lmax))
    x[np.arange(lmax)[None] >= L[:, None]] = 0
    return x, np.where(((x == 2).sum(1) % 2) == 0, 1, 2), L


def gen_even_pairs(B, lmin, lmax, rng):
    L = _lengths(B, lmin, lmax, rng)
    x = rng.integers(1, 3, (B, lmax))
    x[np.arange(lmax)[None] >= L[:, None]] = 0
    return x, np.where(x[:, 0] == x[np.arange(B), L - 1], 1, 2), L


def gen_cycle_nav(B, lmin, lmax, rng):
    L = _lengths(B, lmin, lmax, rng)
    x = rng.integers(1, 4, (B, lmax))                                       # 1 stay, 2 +1, 3 −1
    x[np.arange(lmax)[None] >= L[:, None]] = 0
    pos = (x == 2).sum(1) - (x == 3).sum(1)
    return x, 4 + pos % 5, L


def gen_mod_arith(B, lmin, lmax, rng):
    lmax_even = lmax + (lmax % 2)
    X = np.zeros((B, lmax_even), dtype=np.int64)
    Y = np.zeros(B, dtype=np.int64)
    Ls = np.zeros(B, dtype=np.int64)
    for b in range(B):
        n = int(rng.integers(lmin, lmax + 1))
        n += n % 2
        res = [0] * n
        for i in range(0, n, 2):
            res[i] = int(rng.integers(5, 10))
        for i in range(1, n - 1, 2):
            res[i] = int(rng.integers(1, 4))
        res[-1] = 4
        values, ops = [res[0] - 5], []
        for i in range(1, n - 2, 2):
            op, num = res[i], res[i + 1] - 5
            if op == 3:
                values[-1] *= num
            else:
                values.append(num)
                ops.append(op)
        tot = values[0]
        for j, op in enumerate(ops):
            tot = tot + values[j + 1] if op == 1 else tot - values[j + 1]
        X[b, :n] = res
        Y[b] = tot % 5 + 5
        Ls[b] = n
    return X, Y, Ls


FSA = {"parity": (gen_parity, 3, 3), "even_pairs": (gen_even_pairs, 3, 3),
       "cycle_nav": (gen_cycle_nav, 9, 9), "mod_arith": (gen_mod_arith, 10, 10)}


# ================================================================================================ groups

def perm_sign(p):
    return (-1) ** sum(p[i] > p[j] for i in range(len(p)) for j in range(i + 1, len(p)))


def perm_order(p):
    q, k = tuple(p), 1
    while q != tuple(range(len(p))):
        q, k = tuple(p[i] for i in q), k + 1
    return k


def _perm_compose(g, h):                       # (g ∘ h)(i) = g(h(i))
    return tuple(g[h[i]] for i in range(len(h)))


def _quat_compose(p, q):                       # Hamilton product of integer quaternions
    pw, px, py, pz = p
    qw, qx, qy, qz = q
    return (pw * qw - px * qx - py * qy - pz * qz, pw * qx + px * qw + py * qz - pz * qy,
            pw * qy - px * qz + py * qw + pz * qx, pw * qz + px * qy - py * qx + pz * qw)


@dataclass
class Group:
    name: str
    elems: list            # group elements (permutations or integer quaternions)
    idx: dict              # element -> index
    mul: np.ndarray        # mul[g, h] = index of g ∘ h
    ident: int             # index of the identity
    std_gens: list         # two standard generators (elements)

    @property
    def order(self):
        return len(self.elems)

    def sign(self):
        """Parity of each element (permutation groups only)."""
        return np.array([perm_sign(p) for p in self.elems])


def _perm_group(name):
    elems = [p for p in itertools.permutations(range(5)) if name == "S5" or perm_sign(p) == 1]
    idx = {p: i for i, p in enumerate(elems)}
    mul = np.array([[idx[_perm_compose(g, h)] for h in elems] for g in elems])
    gens = {"A5": [(1, 2, 0, 3, 4), (1, 2, 3, 4, 0)],          # (0 1 2), (0 1 2 3 4)
            "S5": [(1, 0, 2, 3, 4), (1, 2, 3, 4, 0)]}[name]     # (0 1),   (0 1 2 3 4)
    return Group(name, elems, idx, mul, idx[tuple(range(5))], gens)


def _closure_group(name, gens, compose, ident):
    elems, seen, frontier = [ident], {ident}, [ident]
    while frontier:
        new = []
        for h in frontier:
            for g in gens:
                p = compose(g, h)
                if p not in seen:
                    seen.add(p)
                    elems.append(p)
                    new.append(p)
        frontier = new
    idx = {p: i for i, p in enumerate(elems)}
    mul = np.array([[idx[compose(g, h)] for h in elems] for g in elems])
    return Group(name, elems, idx, mul, idx[ident], list(gens))


@lru_cache(maxsize=None)
def group(name):
    """Q8 = {±1, ±i, ±j, ±k} (generators i, j); D8 = symmetries of a square on vertices 0–3 (rotation (0 1 2 3),
    reflection (1 3)); A5 and S5 on 5 points."""
    if name in ("A5", "S5"):
        return _perm_group(name)
    if name == "Q8":
        return _closure_group("Q8", [(0, 1, 0, 0), (0, 0, 1, 0)], _quat_compose, (1, 0, 0, 0))
    if name == "D8":
        return _closure_group("D8", [(1, 2, 3, 0), (0, 3, 2, 1)], _perm_compose, (0, 1, 2, 3))
    raise ValueError(name)


def group_generators(task):
    """Indices of the token elements of task "G_n"."""
    gname, n = task.split("_")
    n, G = int(n), group(gname)
    if n >= G.order:
        return list(range(G.order))
    gens = [G.idx[p] for p in G.std_gens]
    rest = [i for i in range(G.order) if i not in gens and i != G.ident]
    gens += list(np.random.default_rng(12345 + n).choice(rest, n - 2, replace=False))
    return gens


def word_problem(task):
    """Generator for the word problem "G_n"; returns (gen, vocab size, number of classes)."""
    G = group(task.split("_")[0])
    gens = np.array(group_generators(task))

    def gen(B, lmin, lmax, rng):
        L = _lengths(B, lmin, lmax, rng)
        tok = rng.integers(1, len(gens) + 1, (B, lmax))
        tok[np.arange(lmax)[None] >= L[:, None]] = 0
        cur = np.full(B, G.ident)
        ys = np.zeros((B, lmax), dtype=np.int64)
        for t in range(lmax):
            cur = np.where(t < L, G.mul[gens[np.maximum(tok[:, t] - 1, 0)], cur], cur)   # π_t = g_t ∘ π_{t−1}
            ys[:, t] = cur
        gen.last_all = ys
        return tok, cur, L

    return gen, len(gens) + 1, G.order


def task_spec(task):
    """(generator, vocab size, number of classes) for any task name."""
    if task in FSA:
        return FSA[task]
    return word_problem(task)


def prefix_targets(task, x):
    """Target after every prefix of the token array x (B, T); 0-tokens leave the state unchanged."""
    G = group(task.split("_")[0])
    gens = np.array(group_generators(task))
    cur = np.full(len(x), G.ident)
    tgt = np.zeros(x.shape, dtype=np.int64)
    for t in range(x.shape[1]):
        cur = np.where(x[:, t] > 0, G.mul[gens[np.maximum(x[:, t] - 1, 0)], cur], cur)
        tgt[:, t] = cur
    return tgt
