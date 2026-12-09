"""The two-layer S5 construction of the paper, set by hand: a sign channel beneath a quaternion channel (five numbers
of state), exact on S5 with 32 generators at lengths 900–1000.

S5 = A5 ⋊ C2. Write each element as g = t n with t in {e, (0 1)} and n in A5. Reading s sends t to the representative
t' of the coset of s t, and n to (t'⁻¹ s t) n: a left multiplication in A5 chosen by s and by the sign below. A5 is the
rotation group of the icosahedron, so the quaternion channel multiplies by lifts of these rotations into the binary
icosahedral group.
"""
import itertools
import math

import numpy as np
import torch

from hyperssm import presets, tasks
from hyperssm.quaternion import qmul
from hyperssm.training import final_logits

PHI = (1 + 5 ** 0.5) / 2


def binary_icosahedral():
    """The 120 unit quaternions of 2I."""
    qs = set()
    for i in range(4):
        for s in (1, -1):
            v = [0.0] * 4
            v[i] = s
            qs.add(tuple(v))
    for signs in itertools.product((0.5, -0.5), repeat=4):
        qs.add(signs)
    base = (PHI / 2, 0.5, 1 / (2 * PHI), 0.0)
    even = [p for p in itertools.permutations(range(4))
            if sum(p[i] > p[j] for i in range(4) for j in range(i + 1, 4)) % 2 == 0]
    for p in even:
        for signs in itertools.product((1, -1), repeat=3):
            v = [0.0] * 4
            vals = [base[0] * signs[0], base[1] * signs[1], base[2] * signs[2], 0.0]
            for k in range(4):
                v[p[k]] = vals[k]
            qs.add(tuple(v))
    Q = np.array(sorted(qs))
    assert len(Q) == 120
    return Q


def qm(a, b):
    return qmul(torch.tensor(a), torch.tensor(b)).numpy()


def qpow(q, k):
    r = np.array([1.0, 0, 0, 0])
    for _ in range(k):
        r = qm(q, r)
    return r


def rot_key(q):
    q = q if (q[0] > 1e-9 or (abs(q[0]) < 1e-9 and tuple(np.sign(q[1:]).tolist()) >= (0, 0, 0))) else -q
    return tuple(np.round(q, 6))


def a5_into_2i(A5):
    """A homomorphism A5 → 2I/{±1}: lifts (up to sign) of every element, as quaternions."""
    a, b = A5.idx[(1, 2, 0, 3, 4)], A5.idx[(1, 2, 3, 4, 0)]
    Q = binary_icosahedral()
    order = lambda q: next(k for k in range(1, 11) if abs(qpow(q, k)[0]) > 1 - 1e-9)
    for x in [q for q in Q if order(q) == 3]:
        for y in [q for q in Q if order(q) == 5]:
            img, frontier, ok = {A5.ident: np.array([1.0, 0, 0, 0])}, [A5.ident], True
            while frontier and ok:
                g = frontier.pop()
                for gen, q in ((a, x), (b, y)):
                    h, qh = A5.mul[gen, g], qm(q, img[g])
                    if h in img:
                        if rot_key(img[h]) != rot_key(qh):
                            ok = False
                            break
                    else:
                        img[h] = qh
                        frontier.append(h)
            if ok and len(img) == 60:
                return img
    raise RuntimeError("no embedding found")


def qlog(q):
    """v with exp(v) = q."""
    q = q / np.linalg.norm(q)
    th = math.acos(max(-1.0, min(1.0, q[0])))
    n = np.linalg.norm(q[1:])
    return np.zeros(3) if n < 1e-12 else th * q[1:] / n


def test_handset_s5_two_layers_exact():
    gen, vocab, classes = tasks.task_spec("S5_32")
    S5, A5 = tasks.group("S5"), tasks.group("A5")
    elems, mul, e = S5.elems, S5.mul, S5.ident
    sign = lambda p: (-1) ** sum(p[i] > p[j] for i in range(5) for j in range(i + 1, 5))
    inv = {g: next(h for h in range(120) if mul[g, h] == e) for g in range(120)}
    tau = S5.idx[(1, 0, 2, 3, 4)]
    lift = a5_into_2i(A5)
    gens = tasks.group_generators("S5_32")

    model = presets.build("S5_32", vocab, classes)          # ℝ± sign channel beneath one ℍ channel
    with torch.no_grad():
        E0, E1 = model.layers[0].E, model.layers[1].E       # (vocab, 1, 1, 1), (vocab, 2, 1, 3)
        E0.zero_()
        E1.zero_()
        for tok, g in enumerate(gens, start=1):
            E0[tok, 0, 0, 0] = 20.0 * sign(elems[g])        # exactly ±1
            v = {}
            for chi, t in ((1.0, e), (-1.0, tau)):
                st = mul[g, t]
                t2 = e if sign(elems[st]) == 1 else tau
                m = mul[inv[t2], st]                         # t'⁻¹ s t, in A5
                v[chi] = qlog(lift[A5.idx[elems[m]]])
            E1[tok, 0, 0] = torch.tensor((v[1.0] + v[-1.0]) / 2, dtype=torch.float32)   # v = W0 + χ W1
            E1[tok, 1, 0] = torch.tensor((v[1.0] - v[-1.0]) / 2, dtype=torch.float32)
        # readout: logit_g = (q · p_g)² (1 + s s_g) / 2, linear in q qᵀ ⊗ [1, s]
        iu = torch.triu_indices(4, 4)
        model.head.weight.zero_()
        model.head.bias.zero_()
        for g in range(120):
            t = e if sign(elems[g]) == 1 else tau
            p = torch.tensor(lift[A5.idx[elems[mul[inv[t], g]]]], dtype=torch.float32)
            w = (p[:, None] * p[None, :] * (2 - torch.eye(4)))[iu[0], iu[1]]
            model.head.weight[g] = torch.stack([w / 2, w * float(sign(elems[g])) / 2], -1).flatten()
    model.hard = True
    x, y, L = gen(128, 900, 1000, np.random.default_rng(0))
    with torch.no_grad():
        pred = final_logits(model, torch.as_tensor(x), torch.as_tensor(L)).argmax(-1).numpy()
    assert (pred == y).mean() == 1.0
