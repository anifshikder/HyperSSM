# %% [markdown]
# # Applications (c) — tracking a protein backbone: orientation along the chain from torsion angles
#
# **Task.** A protein backbone is a chain of rigid residues. The orientation of residue j relative to residue i is the
# **ordered product** of the rotations between consecutive residues, each fixed by three torsion angles (ψ, ω, φ)
# interleaved with nearly constant bond angles. Given only the torsion angles from residue i to j, predict the relative
# orientation of the two residues' frames (AlphaFold's frames: origin at Cα, axes from the N, Cα and C atoms). Ground
# truth comes from crystal structures in the PDB. Trained on stretches of **1–16 residues**, tested up to **256
# residues** of **held-out proteins**.
#
# **Models** (same tokens: a type and an angle each):
# * **HyperSSM**: one quaternion channel. A torsion token turns the state by exp(α w_type), a rotation by its angle
#   about a learned axis; a bond token is a learned constant rotation: v = W (type ⊗ [1, α]), 48 parameters. 4 numbers.
# * **ℂ diagonal (selective)**: Mamba-style, 64 complex channels, MLP readout; 128 numbers of state. **LSTM**: 128 units.
# * **Ideal geometry** (no learning): rebuild the backbone from the torsions with textbook bond lengths and angles
#   (Engh & Huber) and read off the orientation, the counterpart of integrating a gyroscope; **wrong order**: the same
#   per-residue rotations multiplied in reverse order; **no rotation**: the identity.
#
# **Multi-start.** A product of rotations has local minima: fitted to exact ideal-geometry targets, HyperSSM reaches
# 0.0° from some initializations and ~32° from others. Every model therefore tries `N_INIT` initializations briefly on
# 1–2 residues and keeps the one with the lowest training loss (no validation or test data), then trains fully.

# %%
# ========================= configuration =========================
QUICK = False                    # True: a few training steps per model, to check the notebook end to end on a CPU
DOWNLOAD = True                  # False: use the structure files already in data/pdb
N_PROTEINS, MAX_RES = 600, 1.8   # entries sampled from the PDB search; X-ray resolution cutoff (Å)
SPLIT = (0.8, 0.1, 0.1)          # train / validation / test, by entry
TRAIN_RES = (1, 16)              # residues per training stretch
VAL_RES = 64
TEST_RES = [1, 2, 4, 8, 16, 32, 64, 128, 256]
N_TEST, N_VAL = 512, 256
MODELS = ["HyperSSM", "C-diagonal", "LSTM"]
SEEDS = [0, 1, 2]
STEPS, BATCH, EVAL_EVERY = 3_000, 128, 250
LR = {"HyperSSM": 1e-2, "C-diagonal": 1e-3, "LSTM": 1e-3}
SEED_DATA = 0
CURRICULUM = 0.3                 # fraction of training on stretches of 1–2 residues
N_INIT, WARMUP_STEPS = 8, 300    # multi-start: initializations tried, steps each on 1–2 residues

# %%
import os, sys, json
ROOT = os.path.abspath("..") if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from hyperssm import applications as A, training
from hyperssm.quaternion import angle_deg
from hyperssm.data import protein as P
from hyperssm.plotting import BLUE, FILL, STYLE, use_style, clean_axes, save, export_source_data

DEVICE = training.default_device()
PDB_DIR = os.path.join(ROOT, "data", "pdb")
OUT = os.path.join(ROOT, "results", "protein")
if QUICK:
    SEEDS, STEPS, EVAL_EVERY, N_INIT, WARMUP_STEPS, N_TEST, N_VAL, VAL_RES = [0], 100, 50, 2, 20, 64, 32, 16
    OUT = os.path.join(ROOT, "results", "quick", "protein")
os.makedirs(OUT, exist_ok=True)
print("device:", DEVICE, "| results:", OUT)

# %% [markdown]
# ## Data: high-resolution crystal structures from the PDB

# %%
if DOWNLOAD:
    P.download(PDB_DIR, N_PROTEINS, MAX_RES, SEED_DATA)
data = P.Backbones(PDB_DIR, SPLIT, SEED_DATA)
data.summary()
val_set = data.windows("val", VAL_RES, N_VAL, np.random.default_rng(1))
TEST_RES = [n for n in TEST_RES if n < data.longest("test")]          # lengths the test proteins can supply
test_sets = {n: data.windows("test", n, N_TEST, np.random.default_rng(100 + n)) for n in TEST_RES}

# %% [markdown]
# ## Train and evaluate (trained models are saved and reloaded on re-run)

# %%
MAKE = {"HyperSSM": A.BackboneHyperSSM,
        "C-diagonal": lambda: A.SelectiveCDiagonal(P.N_TYPES + 3, K=64, b_before_alpha=True),
        "LSTM": lambda: A.LSTMReadout(P.N_TYPES + 3, 4)}
predict = {"HyperSSM": lambda m, t, a, L: m(t, a, L)}
predict_features = lambda m, t, a, L: m(P.features(t, a), L, **({"chunk": 64} if isinstance(m, A.SelectiveCDiagonal) else {}))
call = lambda name, m: (lambda t, a, L: predict.get(name, predict_features)(m, t, a, L))


@torch.no_grad()
def errors(fn, win, bs=256):
    types, ang, L, Q, _ = win
    return torch.cat([angle_deg(fn(types[i:i + bs].to(DEVICE), ang[i:i + bs].to(DEVICE), L[i:i + bs].to(DEVICE)),
                                Q[i:i + bs].to(DEVICE)).cpu() for i in range(0, len(L), bs)]).numpy()


def loss_of(name):
    return lambda m, b: (1 - (call(name, m)(b[0].to(DEVICE), b[1].to(DEVICE), b[2].to(DEVICE)) * b[3].to(DEVICE)).sum(-1) ** 2).mean()


def train(name, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(1000 + seed)
    rng_ms = np.random.default_rng(5000 + seed)
    probe = data.windows("train", (1, 2), 1024, rng_ms)
    model = training.multi_start(lambda: MAKE[name]().to(DEVICE), N_INIT, WARMUP_STEPS, LR[name],
                                 lambda: data.windows("train", (1, 2), BATCH, rng_ms), probe, loss_of(name), seed,
                                 log_name=f"{name} seed {seed}")
    batch = lambda step: data.windows("train", (TRAIN_RES[0], 2 if step < CURRICULUM * STEPS else TRAIN_RES[1]), BATCH, rng)
    return training.fit(model, STEPS, LR[name], batch, loss_of(name), lambda m: np.median(errors(call(name, m), val_set)),
                        EVAL_EVERY, log_name=f"{name} seed {seed}")


results = {"no rotation": {n: angle_deg(torch.tensor([[1.0, 0, 0, 0]]), test_sets[n][3]).numpy() for n in TEST_RES},
           "ideal geometry": {n: angle_deg(P.ideal_prediction(test_sets[n][4]), test_sets[n][3]).numpy() for n in TEST_RES},
           "wrong order": {n: angle_deg(P.ideal_prediction(test_sets[n][4], True), test_sets[n][3]).numpy() for n in TEST_RES}}
trained = {}
for name in MODELS:
    for seed in SEEDS:
        path = os.path.join(OUT, f"{name}_seed{seed}.pt")
        if os.path.exists(path):
            m = MAKE[name]().to(DEVICE); m.load_state_dict(torch.load(path, map_location=DEVICE)); m.eval()
        else:
            m = train(name, seed); torch.save(m.state_dict(), path)
        trained[(name, seed)] = m
        results[f"{name}|{seed}"] = {n: errors(call(name, m), test_sets[n]) for n in TEST_RES}
        print(f"{name} seed {seed}: test median error (°) " +
              ", ".join(f"{n}: {np.median(results[f'{name}|{seed}'][n]):.1f}" for n in TEST_RES), flush=True)

# %% [markdown]
# ## Results: median orientation error on held-out proteins against stretch length

# %%
def summary(prefix):
    keys = [k for k in results if k == prefix or k.startswith(prefix + "|")]
    med = np.array([[np.median(results[k][n]) for n in TEST_RES] for k in keys])
    return med.mean(0), med.std(0)


ROWS = ["no rotation", "ideal geometry", "wrong order"] + MODELS
print(f"median orientation error (°), held-out proteins; mean ± s.d. over {len(SEEDS)} seeds; "
      f"trained on {TRAIN_RES[0]}–{TRAIN_RES[1]} residues")
print(f"{'model':20s}" + "".join(f"{n:>12d}" for n in TEST_RES))
for r in ROWS:
    mu, sd = summary(r)
    print(f"{r:20s}" + "".join(f"{m:7.1f}±{d:<4.1f}" if d > 0 else f"{m:12.1f}" for m, d in zip(mu, sd)))

use_style()
STY = {"no rotation": STYLE["no rotation"], "wrong order": STYLE["wrong order"], "ideal geometry": STYLE["reference"],
       **{m: STYLE[m] for m in MODELS}}
LAB = {"HyperSSM": "HyperSSM, ℍ (4 numbers)", "C-diagonal": "ℂ diagonal (128 numbers)", "LSTM": "LSTM (128 units)",
       "ideal geometry": "ideal geometry", "wrong order": "ideal geometry, wrong order", "no rotation": "predict no rotation"}
fig, ax = plt.subplots(figsize=(3.4, 3.15))
ax.axvspan(*TRAIN_RES, color=FILL, lw=0, zorder=0)
for x in TRAIN_RES:
    ax.axvline(x, color=BLUE, lw=0.8, ls=(0, (3, 2)), zorder=0.5)
for r in ["no rotation", "wrong order", "ideal geometry", "C-diagonal", "LSTM", "HyperSSM"]:
    mu, sd = summary(r)
    if sd.any():
        ax.fill_between(TEST_RES, np.maximum(mu - sd, 1e-2), mu + sd, color=STY[r]["color"], alpha=0.14, lw=0)
    ax.plot(TEST_RES, mu, label=LAB[r], zorder=3 if r == "HyperSSM" else 2, **STY[r])
ax.set_xscale("log", base=2); ax.set_yscale("log")
ax.set_xticks(TEST_RES); ax.set_xticklabels([str(n) for n in TEST_RES])
ax.set_xlabel("residues along the chain"); ax.set_ylabel("median orientation error (°)")
ax.text(4, ax.get_ylim()[1] * 0.75, "training", color=BLUE, ha="center", fontsize=7.5, fontweight="bold")
clean_axes(ax)
order = ["HyperSSM", "C-diagonal", "LSTM", "ideal geometry", "wrong order", "no rotation"]
h, l = ax.get_legend_handles_labels()
idx = [l.index(LAB[k]) for k in order]
fig.legend([h[i] for i in idx], [l[i] for i in idx], loc="lower center", ncol=2, fontsize=6.8, handlelength=2.4,
           columnspacing=1.2, labelspacing=0.35, bbox_to_anchor=(0.54, 0.0))
plt.tight_layout(pad=0.3, rect=(0, 0.17, 1, 1))
save(fig, "applications_c_protein_backbone", os.path.join(OUT if QUICK else ROOT, "figures"))
plt.show()

# %% [markdown]
# ## What HyperSSM learned
# A torsion token turns the frame by exp(α w): a rotation by 2|w|·α. If the model learned the geometry, each torsion
# axis has |w| ≈ 0.5 (a rotation by exactly the torsion angle), and the bond tokens are fixed rotations whose angles
# reflect the backbone's bond angles.

# %%
geom = []
for seed in SEEDS:
    W = trained[("HyperSSM", seed)].W.detach().cpu()
    for t, nm in [(1, "ψ"), (3, "ω"), (5, "φ")]:
        geom.append(dict(seed=seed, token=f"torsion {nm}", rotation_per_radian=float(2 * W[t, 1].norm()), ideal=1.0))
    for t, nm in [(0, "first bond"), (2, "bond after ψ"), (4, "bond after ω"), (6, "bond between residues"), (7, "last bond")]:
        geom.append(dict(seed=seed, token=nm, rotation_deg=float(np.degrees(2 * W[t, 0].norm()))))
geom = pd.DataFrame(geom)
print(geom[geom.seed == SEEDS[0]].round(4).to_string(index=False))

# %% [markdown]
# ## Source data

# %%
curve = pd.DataFrame([dict(model=r, residues=n, median_error_deg_mean=float(summary(r)[0][i]), sd_over_seeds=float(summary(r)[1][i]))
                      for r in ROWS for i, n in enumerate(TEST_RES)])
per_seed = pd.DataFrame([dict(model=k.split("|")[0], seed=int(k.split("|")[1]) if "|" in k else None, residues=n,
                              median_error_deg=float(np.median(v[n])), mean_error_deg=float(np.mean(v[n])), n_windows=len(v[n]))
                         for k, v in results.items() for n in TEST_RES])
print("wrote", export_source_data({"error_vs_length": curve, "per_seed": per_seed, "learned_geometry": geom, "pdb_entries":
                                   pd.DataFrame([dict(split=k, entry=e) for k, v in data.split.items() for e in v])},
                                  "applications_c_protein_backbone", os.path.join(OUT if QUICK else ROOT, "source_data")))
