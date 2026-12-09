"""Task-free snapping of complex layers: the lattice (n-th roots of unity) is discovered from a trained model, not
given per task, and the readout is then fine-tuned on the snapped states."""
import copy

import numpy as np
import torch
import torch.nn.functional as F

from .model import Complex
from .training import evaluate, final_logits


def discover_lattices(model, val, n_max=64, log=True):
    """For each complex layer without a lattice: the smallest n ≤ n_max whose n-th roots of unity give the best
    snapped accuracy on val. Leaves the lattices set; returns {layer index: n}."""
    found = {}
    for i, alg in enumerate(model.algs):
        if not isinstance(alg, Complex) or alg.lattice is not None:
            continue
        best_n, best_acc = None, -1.0
        for n in range(1, n_max + 1):
            alg.lattice = n
            acc = evaluate(model, val)
            if acc > best_acc + 1e-9:
                best_n, best_acc = n, acc
            if best_acc >= 0.9995:
                break                                   # the smallest exact n
        alg.lattice = best_n
        found[i] = best_n
        if log:
            print(f"    layer {i} (ℂ): discovered n = {best_n}, snapped val {best_acc:.4f}", flush=True)
    return found


def snapped_score(model, val, n_max=64):
    """Selection score during training: accuracy with each complex layer snapped to its discovered n, for this
    evaluation only (training itself stays continuous)."""
    found = discover_lattices(model, val, n_max, log=False)
    acc = evaluate(model, val)
    for i in found:
        model.algs[i].lattice = None
    return acc


def finetune_snapped(model, gen, val, seed, lr, steps=2_000, batch=256, eval_every=500, log=True):
    """Train briefly with the discovered lattices in the forward pass. Snapped complex layers are held fixed (their
    transitions are exact roots of unity); the rest, such as the readout, is trained on the snapped states. Keeps the
    best snapped checkpoint on val, so the model evaluated is the model last trained. Returns its accuracy."""
    device = next(model.parameters()).device
    model.st = True
    for i, alg in enumerate(model.algs):
        if isinstance(alg, Complex) and alg.lattice is not None:
            for p in model.layers[i].parameters():
                p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    rng = np.random.default_rng(seed + 4242)
    best = evaluate(model, val)
    state = copy.deepcopy(model.state_dict())
    model.hard = False
    for s in range(1, steps + 1):
        x, y, L = (torch.as_tensor(a, device=device) for a in gen(batch, 3, 40, rng))
        loss = F.cross_entropy(final_logits(model, x, L), y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if s % eval_every == 0 or s == steps:
            acc = evaluate(model, val)
            if acc >= best:                              # ties: keep the fine-tuned state
                best, state = acc, copy.deepcopy(model.state_dict())
            if log:
                print(f"    fine-tune step {s:5d} loss {loss.item():.3f} val(40–256, snapped) {acc:.4f} best {best:.4f}",
                      flush=True)
    model.load_state_dict(state)
    model.hard = True
    return best
