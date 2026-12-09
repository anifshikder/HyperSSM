# %% [markdown]
# # Applications (a) — tracking 3D orientation from a real gyroscope
#
# **Task.** An IMU's gyroscope reports angular velocity ω_k in the body frame. The rotation of the body between two
# times is the *ordered* product of the small rotations, Δq = exp(ω_1 Δt/2) ⊗ exp(ω_2 Δt/2) ⊗ ⋯ . Given only the
# gyroscope readings in a window, predict that relative rotation; ground truth comes from optical motion capture.
# Models are trained on **1–2 s windows** and tested on **1 s to 2 min** windows of held-out trials (up to ~60× the
# training length).
#
# **Data.** BROAD (Laidig et al., *Data* 2021): 39 trials, one IMU, 286 Hz, ~170 MB, downloaded from GitHub
# (MIT / CC-BY-4.0). Trials are split into train / validation / test, so test motions are never seen. Gyroscope readings
# are averaged over blocks of 5 samples (57 Hz).
#
# **Models** (same input, the scaled gyroscope reading at each step; same loss; same training windows):
# * **HyperSSM**: one quaternion channel, transition exp(W ω_k + b) (12 parameters: a learned calibration of the
#   sensor). 4 numbers of state.
# * **ℂ diagonal (selective)**: Mamba-style, 64 complex channels, MLP readout. Commuting transitions, 128 numbers of state.
# * **LSTM**: 128 hidden units, linear readout.
# * **Gyro integration** (no learning): the physics formula with the raw readings; **wrong order**: the same rotations
#   multiplied in reverse order, which is what order-blindness costs on real data; **no rotation**: the identity.
#
# Loss 1 − ⟨q̂, q⟩² on the final step (sign-invariant); error = rotation angle between prediction and truth, in degrees.

# %%
# ========================= configuration =========================
QUICK = False                    # True: a few training steps per model, to check the notebook end to end on a CPU
DOWNSAMPLE = 5                   # 286 Hz → 57 Hz
GYRO_SCALE = 0.5                 # network input = ω (rad/s) × GYRO_SCALE
TRAIN_SECS = (1.0, 2.0)          # training windows
VAL_SECS = [5.0, 10.0]           # checkpoint selection, beyond the training length
TEST_SECS = [1, 2, 5, 10, 30, 60, 120]
N_TEST_WIN, N_VAL_WIN = 256, 128
MODELS = ["HyperSSM", "C-diagonal", "LSTM"]
SEEDS = [0, 1, 2]
STEPS, BATCH, EVAL_EVERY = 4_000, 64, 250
LR = {"HyperSSM": 3e-3, "C-diagonal": 1e-3, "LSTM": 1e-3}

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
from hyperssm.data.gyro import Broad, gyro_integration
from hyperssm.plotting import BLUE, FILL, STYLE, use_style, clean_axes, save, export_source_data

DEVICE = training.default_device()
OUT = os.path.join(ROOT, "results", "gyroscope")
if QUICK:
    SEEDS, STEPS, EVAL_EVERY, N_TEST_WIN, N_VAL_WIN, TEST_SECS = [0], 100, 50, 32, 16, [1, 10, 60]
    OUT = os.path.join(ROOT, "results", "quick", "gyroscope")
os.makedirs(OUT, exist_ok=True)
print("device:", DEVICE, "| results:", OUT)

# %% [markdown]
# ## Data

# %%
data = Broad(os.path.join(ROOT, "data", "broad"), DOWNSAMPLE)
print(f"{len(data.trials)} trials; step {data.dt * 1000:.1f} ms; " + ", ".join(f"{k} {len(v)}" for k, v in data.split.items()))
val_sets = {s: data.windows("val", s, N_VAL_WIN, np.random.default_rng(100 + int(s))) for s in VAL_SECS}
test_sets = {s: data.windows("test", float(s), N_TEST_WIN, np.random.default_rng(200 + int(s))) for s in TEST_SECS}

# %% [markdown]
# ## Train and evaluate (trained models are saved and reloaded on re-run)

# %%
MAKE = {"HyperSSM": A.GyroHyperSSM, "C-diagonal": lambda: A.SelectiveCDiagonal(3, K=64), "LSTM": lambda: A.LSTMReadout(3, 4)}


@torch.no_grad()
def errors(fn, windows, bs=64):
    x, L, y = windows
    return torch.cat([angle_deg(fn(x[i:i + bs].to(DEVICE), L[i:i + bs].to(DEVICE)), y[i:i + bs].to(DEVICE)).cpu()
                      for i in range(0, len(L), bs)]).numpy()


scaled = lambda m: (lambda x, L: m(x * GYRO_SCALE, L))
loss_fn = lambda m, b: (1 - (m(b[0], b[1]) * b[2]).sum(-1) ** 2).mean()


def train(name, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(1000 + seed)
    model = MAKE[name]().to(DEVICE)

    def batch(_):
        x, L, y = data.windows("train", TRAIN_SECS, BATCH, rng)
        return (x * GYRO_SCALE).to(DEVICE), L.to(DEVICE), y.to(DEVICE)
    val = lambda m: np.mean([np.median(errors(scaled(m), val_sets[s])) for s in VAL_SECS])
    return training.fit(model, STEPS, LR[name], batch, loss_fn, val, EVAL_EVERY, log_name=f"{name} seed {seed}")


results = {"gyro integration": {s: errors(lambda x, L: gyro_integration(x, L, data.dt), test_sets[s]) for s in TEST_SECS},
           "wrong order": {s: errors(lambda x, L: gyro_integration(x, L, data.dt, True), test_sets[s]) for s in TEST_SECS}}
ident = lambda x, L: torch.tensor([1.0, 0, 0, 0], device=x.device).expand(len(L), 4)
results["no rotation"] = {s: errors(ident, test_sets[s]) for s in TEST_SECS}
trained = {}
for name in MODELS:
    for seed in SEEDS:
        path = os.path.join(OUT, f"{name}_seed{seed}.pt")
        if os.path.exists(path):
            m = MAKE[name]().to(DEVICE); m.load_state_dict(torch.load(path, map_location=DEVICE)); m.eval()
        else:
            m = train(name, seed); torch.save(m.state_dict(), path)
        trained[(name, seed)] = m
        results[f"{name}|{seed}"] = {s: errors(scaled(m), test_sets[s]) for s in TEST_SECS}
        print(f"{name} seed {seed}: test median error (°) " +
              ", ".join(f"{s} s: {np.median(results[f'{name}|{seed}'][s]):.1f}" for s in TEST_SECS), flush=True)

# %% [markdown]
# ## Results: median rotation error on held-out trials against window length

# %%
def summary(prefix):
    keys = [k for k in results if k == prefix or k.startswith(prefix + "|")]
    meds = np.array([[np.median(results[k][s]) for s in TEST_SECS] for k in keys])
    return meds.mean(0), meds.std(0)


ROWS = ["no rotation", "gyro integration", "wrong order"] + MODELS
print(f"median error (°) on held-out trials; mean ± s.d. over {len(SEEDS)} seeds; trained on {TRAIN_SECS[0]:.0f}–{TRAIN_SECS[1]:.0f} s")
print(f"{'model':20s}" + "".join(f"{str(s) + ' s':>13s}" for s in TEST_SECS))
for r in ROWS:
    mu, sd = summary(r)
    print(f"{r:20s}" + "".join(f"{m:7.1f}±{d:<5.1f}" if d > 0 else f"{m:13.1f}" for m, d in zip(mu, sd)))

use_style()
STY = {"no rotation": STYLE["no rotation"], "gyro integration": STYLE["reference"], "wrong order": STYLE["wrong order"],
       **{m: STYLE[m] for m in MODELS}}
LAB = {"HyperSSM": "HyperSSM, ℍ (4 numbers)", "C-diagonal": "ℂ diagonal (128 numbers)", "LSTM": "LSTM (128 units)",
       "gyro integration": "gyro integration", "wrong order": "gyro integration, wrong order", "no rotation": "predict no rotation"}
fig, ax = plt.subplots(figsize=(3.4, 3.15))
ax.axvspan(*TRAIN_SECS, color=FILL, lw=0, zorder=0)
for r in ROWS:
    mu, sd = summary(r)
    if sd.any():
        ax.fill_between(TEST_SECS, np.maximum(mu - sd, 1e-2), mu + sd, color=STY[r]["color"], alpha=0.14, lw=0)
    ax.plot(TEST_SECS, mu, label=LAB[r], zorder=3 if r == "HyperSSM" else 2, **STY[r])
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks(TEST_SECS); ax.set_xticklabels([str(s) for s in TEST_SECS])
ax.set_xlabel("window length (s)"); ax.set_ylabel("median rotation error (°)")
clean_axes(ax)
fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=6.8, handlelength=2.4,
           columnspacing=1.2, labelspacing=0.35, bbox_to_anchor=(0.54, 0.0))
plt.tight_layout(pad=0.3, rect=(0, 0.2, 1, 1))
save(fig, "applications_a_gyroscope", os.path.join(OUT if QUICK else ROOT, "figures"))
plt.show()

# %% [markdown]
# ## What HyperSSM learned: the sensor's calibration
# Ideal gyro integration corresponds to W = (Δt/2)/GYRO_SCALE · I and b = 0. The learned W and b are the sensor's
# scale/misalignment and bias, read off the 12 parameters.

# %%
ideal = data.dt / 2 / GYRO_SCALE
calib = []
for seed in SEEDS:
    m = trained[("HyperSSM", seed)]
    W, b = m.W.detach().cpu().numpy() / ideal, -m.b.detach().cpu().numpy() / (ideal * GYRO_SCALE)
    calib.append(dict(seed=seed, **{f"W{i}{j}_over_ideal": float(W[i, j]) for i in range(3) for j in range(3)},
                      **{f"bias_{a}_rad_s": float(b[k]) for k, a in enumerate("xyz")}))
    if seed == SEEDS[0]:
        print("learned W / ideal:\n", np.round(W, 4))
        print("learned bias (rad/s):", np.round(b, 5), "(the correction subtracted from the gyro reading)")

# %% [markdown]
# ## Source data

# %%
mu_sd = lambda r: summary(r)
curve = pd.DataFrame([dict(model=r, window_s=s, median_error_deg_mean=float(mu_sd(r)[0][i]), sd_over_seeds=float(mu_sd(r)[1][i]))
                      for r in ROWS for i, s in enumerate(TEST_SECS)])
per_seed = pd.DataFrame([dict(model=k.split("|")[0], seed=int(k.split("|")[1]) if "|" in k else None, window_s=s,
                              median_error_deg=float(np.median(v[s]))) for k, v in results.items() for s in TEST_SECS])
print("wrote", export_source_data({"error_vs_length": curve, "per_seed": per_seed, "learned_calibration": pd.DataFrame(calib)},
                                  "applications_a_gyroscope", os.path.join(OUT if QUICK else ROOT, "source_data")))
