# %% [markdown]
# # FSM benchmark (Terzić et al., NeurIPS 2025, Tables 2–3), extended to lengths 256–1000
#
# **One architecture; per task only the algebra and the depth change**, as the theory prescribes
# (`hyperssm/presets.py`): parity → ℝ±; cycle navigation → ℂ; even pairs → ℂ on (previous, current) pairs; modular
# arithmetic → a dense M₁₆(ℂ) block on token pairs; A5 → ℍ; S5 → ℝ± → ℍ.
#
# **Task-free snapping.** Nothing about a task's group is supplied:
# * ℝ channels are exactly ±1 in the forward pass (straight-through, tanh gradient), in training and at test;
# * ℂ lattices are discovered, not given: training is continuous; afterwards each complex layer is snapped to the
#   smallest n whose n-th roots of unity give the best validation accuracy (n ≤ `LATTICE_MAX`), and the readout is
#   fine-tuned on the snapped states, so the model evaluated is the model last trained;
# * ℍ channels stay continuous; the S5 sign layer is trained jointly (no pretraining).
#
# **Protocol (Terzić et al.; official code):** training lengths 3–40, loss on the final token, validation on lengths
# 40–256 (best checkpoint); Table 2 reports mean ± std over 5 seeds, Table 3 the best of 3. **Extension:** every model
# is also tested on lengths 256–1000, and S5 is also run with all 120 elements as tokens. Most models have tens to a few
# thousand parameters and train on a CPU; modular arithmetic (~51k parameters) is much faster on a GPU.

# %%
# ========================= configuration =========================
QUICK = False                      # True: a few training steps per run, to check the notebook end to end on a CPU
TASKS = ["parity", "even_pairs", "cycle_nav", "mod_arith",
         "A5_2", "A5_6", "A5_8", "A5_12", "S5_4", "S5_8", "S5_32", "S5_120"]
SEEDS = [0, 1, 2, 3, 4]
N_VAL, N_EXT, N_SEL = 2048, 256, 512
LATTICE_MAX = 64                   # largest n searched for a ℂ lattice
FINETUNE_STEPS = 2_000             # training in the snapped form
FINETUNE_LR_FACTOR = 0.1           # fine-tune learning rate = this × the task's learning rate

# %%
import os, sys, math
ROOT = os.path.abspath("..") if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
sys.path.insert(0, ROOT)

import numpy as np
import torch
import matplotlib.pyplot as plt

from hyperssm import presets, tasks, training, snapping
from hyperssm.model import Complex, Quaternion
from hyperssm.quaternion import qexp_stable
from hyperssm.scan import prefix_scan
from hyperssm.training import WordConfig, evaluate
import pandas as pd
from hyperssm.plotting import export_source_data

DEVICE = training.default_device()


def config(task):
    """Restarts: 20 for the abelian tasks, none for modular arithmetic (one long run), 8 otherwise."""
    if task in ("parity", "cycle_nav", "even_pairs"):
        return WordConfig(restarts=20)
    if task == "mod_arith":
        return WordConfig(restarts=0, lr=3e-3)       # the dense M16(ℂ) block trains with a smaller step
    return WordConfig()


OUT = os.path.join(ROOT, "results", "fsm")
if QUICK:
    TASKS, SEEDS, N_VAL, N_EXT, FINETUNE_STEPS = ["parity", "cycle_nav", "A5_12", "S5_8"], [0, 1], 256, 64, 100
    _config = config
    config = lambda t: WordConfig(**{**_config(t).__dict__, "steps": 200, "eval_every": 100, "restarts": 0})
    OUT = os.path.join(ROOT, "results", "quick", "fsm")
LOG = training.ResultsLog(os.path.join(OUT, "runs.jsonl"))
print("device:", DEVICE, "| results:", OUT)

# %% [markdown]
# ## Representation checks (no training)
# 1. The quaternion scan composes exactly like SU(2) matrices.
# 2. **Modular arithmetic is exactly representable** by a 3-number ℂ → ℂ cascade: layer A holds the running product in
#    Z4 ∪ {0} with a reset per term; layer B the sum in Z5, whose turn is a *linear* function of the characters of
#    layer A (solved by least squares on the 5 states). The parameters are set by hand and checked up to length 1000.

# %%
with torch.no_grad():                                           # i ↔ −iσx, j ↔ −iσy, k ↔ −iσz
    g = torch.randn(64, 3).double() * 2
    SIG = [torch.tensor([[0, 1], [1, 0]], dtype=torch.cdouble), torch.tensor([[0, -1j], [1j, 0]], dtype=torch.cdouble),
           torch.tensor([[1, 0], [0, -1]], dtype=torch.cdouble)]
    M = torch.eye(2, dtype=torch.cdouble)
    for v in g:
        M = torch.linalg.matrix_exp(-1j * sum(v[k] * SIG[k] for k in range(3))) @ M
    w, x, y, z = prefix_scan(qexp_stable(g[None, :, None, :]), Quaternion().mul)[0, -1, 0]
    Mq = torch.tensor([[w - 1j * z, -1j * x - y], [-1j * x + y, w + 1j * z]], dtype=torch.cdouble)
    print(f"quaternion scan vs product of SU(2) matrices (64 steps): max |difference| = {(Mq - M).abs().max().item():.2e}")

gen_m, vocab_m, classes_m = tasks.task_spec("mod_arith")
m = presets.build("mod_arith_cascade", vocab_m, classes_m)
LOG2 = {1: 0, 2: 1, 4: 2, 3: 3}; BIG = 30.0
with torch.no_grad():
    A, Bl = m.layers
    A.E.zero_(); A.R.fill_(BIG); A.W.zero_()
    for p in range(vocab_m):
        for c in range(5, 10):
            v, i = c - 5, p * vocab_m + c
            if p in (0, 1, 2):                                  # new term (start, after '+', after '−'): reset, write ±v
                A.R[i] = -BIG
                if v:
                    k = LOG2[v] + (2 if p == 2 else 0)
                    A.W[i, 0, 0] = torch.tensor([math.cos(k * math.pi / 2), math.sin(k * math.pi / 2)])
            elif p == 3:                                        # after '×': multiply (or reset to 0 for ×0)
                if v:
                    A.E[i, 0, 0, 0] = LOG2[v] * math.pi / 2
                else:
                    A.R[i] = -BIG
    states = [torch.zeros(1, dtype=torch.cfloat)] + [torch.polar(torch.ones(1), torch.tensor([k * math.pi / 2])) for k in range(4)]
    target = [0.0] + [2 * math.pi * (2 ** k % 5) / 5 for k in range(4)]
    Z = torch.stack([torch.cat([torch.ones(1), Complex().chi(s[None], 4)[0]]) for s in states]).double()
    coef = torch.linalg.lstsq(Z, torch.tensor(target, dtype=torch.double)[:, None]).solution[:, 0].float()
    Bl.E.zero_()
    for c in (1, 2, 4):                                         # '+', '−', '=' fold the product into the sum
        Bl.E[c, :, 0, 0] = coef
    m.head.weight.zero_(); m.head.bias.fill_(-10.0)
    for j in range(5):
        m.head.weight[5 + j] = torch.tensor([math.cos(2 * math.pi * j / 5), math.sin(2 * math.pi * j / 5)]) * 10
        m.head.bias[5 + j] = 0
m = m.to(DEVICE)
m.hard = True
for lo, hi in [(3, 40), (40, 256), (256, 1000)]:
    print(f"hand-set cascade ({m.algebra}), lengths {lo}–{hi}: accuracy {evaluate(m, training.batches(gen_m, 256, lo, hi, 7 + hi)):.4f}")

# %% [markdown]
# ## Train (resumable)
# Checkpoints are selected on the snapped model (each ℂ layer snapped to its discovered n for the evaluation only);
# after training, n is fixed for the best checkpoint and the readout is fine-tuned in the snapped form.

# %%
def run(task, seed):
    cfg = config(task)
    gen, vocab, classes = tasks.task_spec(task)
    val = training.batches(gen, N_VAL, 40, 256, 10_000 + seed)
    ext = training.batches(gen, N_EXT, 256, 1000, 20_000 + seed)
    model, info = training.train_word_problem(lambda: presets.build(task, vocab, classes, device=DEVICE), gen, classes,
                                              tuple(a[:N_SEL] for a in val), seed, cfg, tag=task,
                                              score=lambda m, v: snapping.snapped_score(m, v, LATTICE_MAX))
    val_cont, ext_cont = evaluate(model, val), evaluate(model, ext)           # ℂ continuous, ℝ ±1, ℍ continuous
    model.hard = False
    lattices = snapping.discover_lattices(model, val, LATTICE_MAX)
    best = info["val_sel"]
    if lattices:
        best = snapping.finetune_snapped(model, gen, val, seed, lr=FINETUNE_LR_FACTOR * cfg.lr, steps=FINETUNE_STEPS,
                                         batch=cfg.batch, eval_every=cfg.eval_every)
    torch.save(model.state_dict(), os.path.join(OUT, f"{task}_seed{seed}.pt"))
    return dict(task=task, model="HyperSSM", seed=seed, val=float(best), ext=evaluate(model, ext),
                val_continuous=val_cont, ext_continuous=ext_cont, lattices={str(k): v for k, v in lattices.items()},
                supervision="final", **info)


for task in TASKS:
    for seed in SEEDS:
        if LOG.done(task, seed):
            continue
        r = run(task, seed)
        LOG.append(r)
        lat = ", ".join(f"layer {k}: n={v}" for k, v in r["lattices"].items()) or "none"
        print(f"==> {task:10s} seed {seed}  [{r['algebra']}]  continuous: val {r['val_continuous']:.4f} "
              f"ext {r['ext_continuous']:.4f} | discovered {lat} | final: val(40–256) {r['val']:.4f} "
              f"ext(256–1000) {r['ext']:.4f}  attempts {r['attempts']}  ({r['secs']:.0f}s)", flush=True)

# %% [markdown]
# ## Results
# Table 2 (FSA tasks): mean ± std over seeds. Table 3 (A5, S5): best of seeds. Baselines transcribed from Terzić et
# al. (verify against the paper before quoting). Their A5/S5 extra generators are random and not public, so the
# tasks match in size, not exactly.

# %%
rows = LOG.rows()
tasks_done = [t for t in TASKS if any(r["task"] == t for r in rows)]
LABEL = {"parity": "Parity", "even_pairs": "Even pairs", "cycle_nav": "Cycle nav", "mod_arith": "Mod arith"}
xt = [LABEL.get(t, t.replace("_", ", ")) for t in tasks_done]


def best_of(t, key):
    a = np.array([r[key] for r in rows if r["task"] == t])
    return (a.max(), f"{a.max() * 100:.1f}\n({(a > 0.99).sum()}/{len(a)})") if len(a) else (np.nan, "")


fig, axes = plt.subplots(2, 1, figsize=(1.05 * len(tasks_done) + 2.5, 4))
for ax, key, title in [(axes[0], "val", "lengths 40–256 (PD-SSM protocol)"), (axes[1], "ext", "lengths 256–1000 (extension)")]:
    ax.imshow(np.array([[best_of(t, key)[0] for t in tasks_done]]), vmin=0, vmax=1, cmap="viridis", aspect="auto")
    for j, t in enumerate(tasks_done):
        v, s = best_of(t, key)
        ax.text(j, 0, s, ha="center", va="center", fontsize=7, color="w" if v < 0.6 else "k")
        alg = next((r["algebra"] for r in rows if r["task"] == t), "")
        ax.text(j, 0.38, alg, ha="center", va="center", fontsize=6.5, color="w")
    ax.set_yticks([0]); ax.set_yticklabels(["HyperSSM"], fontsize=9)
    ax.set_xticks(range(len(tasks_done))); ax.set_xticklabels(xt, fontsize=8, rotation=30, ha="right")
    ax.set_title(f"Best-of-seeds accuracy, {title}", fontsize=10)
plt.tight_layout()
os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
plt.savefig(os.path.join(OUT, "figures", "fsm_benchmark.png"), dpi=150)
plt.show()

REF3 = {  # Terzić et al., Table 3: best validation accuracy (lengths up to 256), best of 3 seeds, 100k steps
    "PD-SSM (1 layer)": {"A5_2": 100.0, "A5_6": 100.0, "A5_8": 100.0, "A5_12": 100.0, "S5_4": 100.0, "S5_8": 100.0, "S5_32": 1.07},
    "Gated DeltaProduct (1)": {"A5_2": 97.9, "A5_6": 92.5, "A5_8": 91.8, "A5_12": 60.5, "S5_4": 88.7, "S5_8": 57.4, "S5_32": 1.23},
    "Gated DeltaProduct (2)": {"A5_12": 68.4, "S5_4": 84.7, "S5_8": 62.2},
    "ℂ diagonal (2)": {"A5_2": 15.5},
}
REF2 = {  # Terzić et al., Table 2: mean ± std validation accuracy over 5 seeds
    "PD-SSM": {"cycle_nav": "99.5±0.7", "even_pairs": "99.7±0.3", "mod_arith": "96.2±3.4", "parity": "99.9±0.1"},
    "Gated DeltaProduct[-1,1]": {"cycle_nav": "61.4±12.0", "even_pairs": "99.6±0.6", "mod_arith": "58.0±20.0", "parity": "98.8±1.5"},
    "DeltaNet[-1,1]": {"cycle_nav": "47.3±6.0", "even_pairs": "100.0±0.0", "mod_arith": "63.9±7.2", "parity": "97.2±1.7"},
    "ℂ Diag.": {"cycle_nav": "90.4±4.3", "even_pairs": "82.4±4.8", "mod_arith": "59.9±27.0", "parity": "61.8±6.8"},
    "Mamba": {"cycle_nav": "50.7±7.8", "even_pairs": "100.0±0.0", "mod_arith": "38.1±6.0", "parity": "54.5±1.5"},
    "Transformer": {"cycle_nav": "24.4±0.5", "even_pairs": "90.4±10.4", "mod_arith": "23.6±0.7", "parity": "52.2±0.4"},
    "LSTM": {"cycle_nav": "100.0±0.0", "even_pairs": "100.0±0.0", "mod_arith": "99.9±0.1", "parity": "100.0±0.0"},
}
ft = [t for t in LABEL if t in tasks_done]
if ft:
    print("Table 2 protocol (FSA): mean ± std over seeds, lengths 40–256")
    print(f"{'model':26s}" + "".join(f"{LABEL[t]:>14s}" for t in ft))
    for name, d in REF2.items():
        print(f"{name:26s}" + "".join(f"{d[t]:>14s}" for t in ft))
    cells = []
    for t in ft:
        a = np.array([r["val"] for r in rows if r["task"] == t]) * 100
        cells.append(f"{a.mean():.1f}±{a.std():.1f}")
    print(f"{'HyperSSM (ours)':26s}" + "".join(f"{c:>14s}" for c in cells))
print("\nTable 3 protocol (A5/S5): best of seeds")
print(f"{'model':24s}" + "".join(f"{x:>11s}" for x in xt))
for name, d in REF3.items():
    print(f"{name:24s}" + "".join(f"{(str(d[t]) if t in d else '-'):>11s}" for t in tasks_done))
print(f"{'HyperSSM (ours)':24s}" + "".join(f"{best_of(t, 'val')[0] * 100:>11.1f}" for t in tasks_done))
print(f"{'  at lengths 256–1000':24s}" + "".join(f"{best_of(t, 'ext')[0] * 100:>11.1f}" for t in tasks_done))

print("\nTask-free snapping: continuous vs final, and the discovered ℂ lattices (all seeds)")
print(f"{'task':12s}{'val cont.':>11s}{'ext cont.':>11s}{'val final':>11s}{'ext final':>11s}   discovered n (per seed)")
for t in tasks_done:
    rs = [r for r in rows if r["task"] == t]
    f = lambda k: f"{100 * np.mean([r[k] for r in rs]):.1f}"
    lat = [",".join(str(v) for v in r["lattices"].values()) or "–" for r in rs]
    print(f"{t:12s}{f('val_continuous'):>11s}{f('ext_continuous'):>11s}{f('val'):>11s}{f('ext'):>11s}   {' '.join(lat)}")

# %% [markdown]
# ## Source data
# `source_data/table_fsm_benchmark.xlsx`: every run (per seed), the Table 2 summary (mean ± std over seeds) and the
# Table 3 summary (best of seeds), with the transcribed baselines next to ours.

# %%
per_seed = pd.DataFrame([dict(task=r["task"], seed=r["seed"], algebra=r["algebra"], params=r["params"],
                              acc_40_256_pct=100 * r["val"], acc_256_1000_pct=100 * r["ext"],
                              acc_40_256_continuous_pct=100 * r["val_continuous"], acc_256_1000_continuous_pct=100 * r["ext_continuous"],
                              discovered_lattices=",".join(f"layer {k}: n={v}" for k, v in r["lattices"].items()) or None,
                              attempts=r["attempts"], seconds=round(r["secs"])) for r in rows])
table2 = pd.DataFrame([dict(model="HyperSSM (ours)", **{t: f"{per_seed[per_seed.task == t].acc_40_256_pct.mean():.1f}"
                                                         f"±{per_seed[per_seed.task == t].acc_40_256_pct.std(ddof=0):.1f}" for t in ft})]
                      + [dict(model=name, **{t: d[t] for t in ft}) for name, d in REF2.items()])
table3 = pd.DataFrame([dict(model="HyperSSM (ours), lengths 40–256", **{t: round(best_of(t, "val")[0] * 100, 2) for t in tasks_done}),
                       dict(model="HyperSSM (ours), lengths 256–1000", **{t: round(best_of(t, "ext")[0] * 100, 2) for t in tasks_done})]
                      + [dict(model=name, **{t: d.get(t) for t in tasks_done}) for name, d in REF3.items()])
print("wrote", export_source_data({"per_seed": per_seed, "table2_fsa_mean_std": table2, "table3_best_of_seeds": table3},
                                  "table_fsm_benchmark", os.path.join(OUT if QUICK else ROOT, "source_data"), extra_files=[LOG.path]))
