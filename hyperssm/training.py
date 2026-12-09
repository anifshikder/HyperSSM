"""Training and evaluation.

Word problems (tokens → class): ``evaluate``, ``batches``, ``train_word_problem`` (curriculum, restarts, snapped
checkpoint selection) and ``length_curve``.
Regression tasks (the applications): ``multi_start`` and ``fit``.
"""
import copy
import json
import math
import os
import time
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


# ================================================================================================ word problems

def final_logits(model, x, L):
    return model(x)[torch.arange(x.shape[0], device=x.device), L - 1]


@torch.no_grad()
def evaluate(model, data, bs=64):
    """Final-token accuracy in hard (snapped) mode; restores the model's mode afterwards."""
    device = next(model.parameters()).device
    was_hard, was_training = model.hard, model.training
    model.hard = True
    model.eval()
    xs, ys, Ls = data
    correct = 0
    for i in range(0, len(xs), bs):
        x = torch.as_tensor(xs[i:i + bs], device=device)
        L = torch.as_tensor(Ls[i:i + bs], device=device)
        correct += (final_logits(model, x, L).argmax(-1).cpu().numpy() == ys[i:i + bs]).sum()
    model.train(was_training)
    model.hard = was_hard
    return float(correct / len(xs))


@torch.no_grad()
def evaluate_all_positions(model, data, task, bs=64):
    """Token accuracy over every position of every sequence (the metric of Icosian's Table 3)."""
    from .tasks import prefix_targets
    device = next(model.parameters()).device
    was_hard = model.hard
    model.hard = True
    model.eval()
    correct = total = 0
    for i in range(0, len(data[0]), bs):
        xb = data[0][i:i + bs]
        pred = model(torch.as_tensor(xb, device=device)).argmax(-1).cpu().numpy()
        m = xb > 0
        correct += ((pred == prefix_targets(task, xb)) & m).sum()
        total += m.sum()
    model.train()
    model.hard = was_hard
    return float(correct / total)


def batches(gen, n, lmin, lmax, seed, bs=256):
    """A fixed data set of n sequences (tokens padded to lmax + 1, targets, lengths)."""
    rng = np.random.default_rng(seed)
    xs, ys, Ls = [], [], []
    for i in range(0, n, bs):
        x, y, L = gen(min(bs, n - i), lmin, lmax, rng)
        xs.append(np.pad(x, ((0, 0), (0, lmax + 1 - x.shape[1])))[:, :lmax + 1])
        ys.append(y)
        Ls.append(L)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(Ls)


def fixed_length(gen, L, n, seed):
    """n sequences of exactly length L."""
    x, y, Ls = gen(n, L, L, np.random.default_rng(seed))
    return np.pad(x, ((0, 0), (0, 1))), y, Ls


def length_curve(model, gen, lengths, n, seed, bs=64):
    """Accuracy at each fixed length (sequences drawn with seed 777 + 13 L + seed)."""
    return {L: evaluate(model, fixed_length(gen, L, n, 777 + 13 * L + seed), bs=bs) for L in lengths}


def word_loss(logits_all, x, y, L, ys, supervision):
    """Cross-entropy on the final token ("final") or on every prefix ("all")."""
    if supervision == "all":
        m = x > 0
        return F.cross_entropy(logits_all[m], ys[m])
    return F.cross_entropy(logits_all[torch.arange(x.shape[0], device=x.device), L - 1], y)


def curriculum_lmax(frac, hold=0.3, lo=3, mid=5, hi=40):
    """Lengths lo–mid for the first `hold` of training, then a ramp to hi over the next 40%."""
    if frac < hold:
        return lo + int((mid - lo) * min(1, frac / hold))
    return min(hi, mid + int((frac - hold) / 0.4 * (hi - mid)))


def warmup_cosine(opt, lr, steps, warm_frac=0.1, lr_min=1e-5):
    warm = max(1, int(warm_frac * steps))
    return torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else
        (lr_min + 0.5 * (lr - lr_min) * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))) / lr)


@dataclass
class WordConfig:
    steps: int = 20_000          # per attempt
    batch: int = 256
    eval_every: int = 500
    lr: float = 1e-2
    curr_hold: float = 0.3       # fraction of training on lengths 3–5
    restarts: int = 8            # extra attempts per seed
    abort_at: float = 0.5        # an attempt below abort_below after abort_at of training is restarted
    abort_below: float = 0.9
    stop_at: float = 0.9995      # early stopping
    supervision: str = "final"   # "final" or "all" (every prefix)
    stage1: int = 0              # S5: steps of training the sign layer alone first (0 = off)


def train_sign_layer(model, gen, classes, seed, attempt, steps, cfg, log=True):
    """Stage 1 (task-free): the bottom ℝ± layer alone, with its own linear head, on the task labels. The only
    non-trivial map S5 → {±1} is the parity, so this recovers it without being told."""
    device = next(model.parameters()).device
    lay = model.layers[0]
    head1 = nn.Linear(2, classes).to(device)
    opt = torch.optim.AdamW(list(lay.parameters()) + list(head1.parameters()), lr=cfg.lr)
    rng = np.random.default_rng(seed + 31 * attempt + 7)
    for _ in range(steps):
        x, y, L = (torch.as_tensor(a, device=device) for a in gen(cfg.batch, 3, 10, rng))
        ys = torch.as_tensor(gen.last_all, device=device) if cfg.supervision == "all" else None
        c = lay(x, torch.ones(*x.shape, 1, device=device), False, True).flatten(2)
        loss = word_loss(head1(torch.cat([torch.ones_like(c), c], -1)), x, y, L, ys, cfg.supervision)
        opt.zero_grad()
        loss.backward()
        opt.step()
    if log:
        print(f"    stage 1 (sign layer) loss {loss.item():.3f}", flush=True)


def train_word_problem(build, gen, classes, val_sel, seed, cfg, score=evaluate, before_attempt=None, tag="", log=True):
    """Train with a short-length curriculum, restarts and snapped checkpoint selection.

    build(): a fresh model (called after torch.manual_seed). val_sel: the selection set (lengths 40–256).
    score(model, val_sel): selection score (default: snapped accuracy). before_attempt(model, attempt): optional hook
    (e.g. a frozen pretrained layer). Returns (best model in hard mode, info dict).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build()
    device = next(model.parameters()).device
    best, best_state, best_model, t0 = -1.0, None, None, time.time()
    for attempt in range(1 + cfg.restarts):
        if attempt:
            torch.manual_seed(1000 * seed + attempt)
            model = build()
        if before_attempt is not None:
            before_attempt(model, attempt)
        if cfg.stage1:
            train_sign_layer(model, gen, classes, seed, attempt, cfg.stage1, cfg, log)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
        sched = warmup_cosine(opt, cfg.lr, cfg.steps)
        rng = np.random.default_rng(seed + 31 * attempt)
        a_best, a_state = -1.0, None
        for s in range(1, cfg.steps + 1):
            lmax = curriculum_lmax(s / cfg.steps, cfg.curr_hold)
            x, y, L = (torch.as_tensor(a, device=device) for a in gen(cfg.batch, 3, lmax, rng))
            ys = torch.as_tensor(gen.last_all, device=device) if cfg.supervision == "all" else None
            loss = word_loss(model(x), x, y, L, ys, cfg.supervision)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            if s % cfg.eval_every == 0 or s == cfg.steps:
                acc = score(model, val_sel)
                if acc > a_best:
                    a_best, a_state = acc, copy.deepcopy(model.state_dict())
                if log:
                    print(f"    {tag} seed {seed} try {attempt} step {s:6d} loss {loss.item():.3f} "
                          f"val(40–256) {acc:.4f} best {a_best:.4f} [{time.time() - t0:.0f}s]", flush=True)
                if a_best >= cfg.stop_at:
                    break
                if attempt < cfg.restarts and s >= cfg.abort_at * cfg.steps and a_best < cfg.abort_below:
                    break
        if a_best > best:
            best, best_state, best_model = a_best, a_state, model
        if best >= cfg.stop_at:
            break
    model = best_model
    model.load_state_dict(best_state)
    model.hard = True
    return model, dict(val_sel=float(best), attempts=attempt + 1, secs=time.time() - t0,
                       params=sum(p.numel() for p in model.parameters()), algebra=model.algebra)


# ================================================================================================ regression

def multi_start(make, n_init, warmup_steps, lr, warm_batch, probe, loss_fn, seed, log_name=None):
    """Try n_init initializations (torch seed 1000·seed + r) for warmup_steps each with Adam on warm_batch(); keep
    the one with the lowest loss on the probe batch (training data only)."""
    best, best_model = float("inf"), None
    for r in range(n_init):
        torch.manual_seed(1000 * seed + r)
        m = make()
        opt = torch.optim.Adam(m.parameters(), lr=lr)
        for _ in range(warmup_steps):
            loss = loss_fn(m, warm_batch())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            l = loss_fn(m, probe).item()
        if l < best:
            best, best_model = l, m
    if log_name:
        print(f"  {log_name}: multi-start kept training loss {best:.5f} (of {n_init} starts)", flush=True)
    return best_model


def fit(model, steps, lr, batch_fn, loss_fn, val_fn, eval_every=250, eval_from=0, log_name=None):
    """AdamW + cosine schedule + gradient clipping; keeps the checkpoint with the lowest val_fn(model).

    batch_fn(step) → batch; loss_fn(model, batch) → loss; val_fn(model) → validation error (lower is better).
    Validation runs every eval_every steps from step eval_from on.
    """
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    best, best_state, t0 = float("inf"), None, time.time()
    for step in range(1, steps + 1):
        loss = loss_fn(model, batch_fn(step))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % eval_every == 0 and step >= eval_from:
            model.eval()
            with torch.no_grad():
                val = float(val_fn(model))
            model.train()
            if val < best:
                best, best_state = val, {k: v.detach().clone() for k, v in model.state_dict().items()}
            if log_name and step % (4 * eval_every) == 0:
                print(f"  {log_name} step {step:5d} loss {loss.item():.5f} val {val:7.3f} (best {best:7.3f}) "
                      f"[{time.time() - t0:.0f}s]", flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


# ================================================================================================ results file

class ResultsLog:
    """Append-only JSON-lines file, one record per run, so a notebook can resume after a disconnect."""

    def __init__(self, path, keys=("task", "seed")):
        self.path, self.keys = path, keys
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)

    def rows(self):
        if not os.path.exists(self.path):
            return []
        return [json.loads(l) for l in open(self.path) if l.strip()]

    def done(self, *key):
        return any(tuple(r[k] for k in self.keys) == key for r in self.rows())

    def append(self, record):
        with open(self.path, "a") as f:
            f.write(json.dumps(record, default=float) + "\n")
