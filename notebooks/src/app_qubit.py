# %% [markdown]
# # Applications (b) — simulating a qubit: measurement statistics from a gate sequence
#
# **Task.** A qubit starts in |0⟩, a sequence of gates is applied, and the qubit is measured. From the gate sequence
# alone, predict the measurement statistics: the Bloch vector r = (⟨X⟩, ⟨Y⟩, ⟨Z⟩), from which the Born rule gives every
# outcome probability, P(±) = (1 ± r_i)/2 in each basis. Trained on circuits of **1–40 gates**, tested up to **1000**.
#
# **Why this is the theory in action.** Single-qubit gates are unit quaternions (SU(2)), so a quaternion channel *is* a
# qubit. The Bloch vector is quadratic in q, so the Born rule is exactly the sign-invariant readout L(q qᵀ), and the
# global phase −1 (physically unobservable) is the kernel the readout must ignore.
#
# **Three settings:**
# * **Clifford** {H, S}: the single-qubit Clifford group, the 24 rotations of a cube (S4, solvable, derived length 3);
#   a stack of three commutative layers can represent it.
# * **Clifford + T** {H, S, T}: dense in SU(2), so not solvable; no commutative stack can track it, one quaternion
#   channel can.
# * **Clifford + T, imperfect gates**: every gate over-rotates slightly about a slightly tilted axis (a fixed, unknown
#   error per gate). Labels come from the true gates; models see only gate names. A simulator with the ideal gates
#   drifts; a model that learns the real gates should not. This is gate characterization from measurement data.
#
# **Models** (same tokens, same training): HyperSSM (one quaternion channel, one transition per gate, readout linear in
# q qᵀ: 4 numbers of state); a 3-layer selective complex diagonal stack (the depth the Clifford group needs); an LSTM;
# and the ideal-gate simulator (no learning). Every model uses the best of `N_INIT` short starts by training loss.

# %%
# ========================= configuration =========================
QUICK = False                  # True: a few training steps per model, to check the notebook end to end on a CPU
SETTINGS = [("clifford", False), ("clifford_T", False), ("clifford_T", True)]   # (gate set, imperfect gates)
MODELS = ["HyperSSM", "C-stack", "LSTM"]
SEEDS = [0, 1, 2]
STEPS, BATCH, EVAL_EVERY = 3_000, 256, 250
LR = {"HyperSSM": 1e-2, "C-stack": 1e-3, "LSTM": 1e-3}
TRAIN_LEN = (1, 40)
CURRICULUM = 0.3               # fraction of training on circuits of 1–5 gates
VAL_LEN = (40, 256)
TEST_LEN = [1, 10, 40, 100, 256, 1000]
N_VAL, N_TEST = 512, 512
N_INIT, WARMUP_STEPS = 8, 200  # multi-start, every model: best training loss after WARMUP_STEPS
OVER_ROTATION, AXIS_TILT_DEG, GATE_SEED = 0.02, 2.0, 123   # imperfect gates: 2% over-rotation, 2° axis tilt

# %%
import os, sys, json
ROOT = os.path.abspath("..") if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from hyperssm import applications as A, training
from hyperssm.data import qubit
from hyperssm.plotting import BLUE, FILL, STYLE, use_style, clean_axes, save, export_source_data

DEVICE = training.default_device()
OUT = os.path.join(ROOT, "results", "qubit")
if QUICK:
    SEEDS, STEPS, EVAL_EVERY, N_INIT, WARMUP_STEPS, N_VAL, N_TEST, TEST_LEN = [0], 100, 50, 2, 20, 64, 64, [1, 40, 256]
    OUT = os.path.join(ROOT, "results", "quick", "qubit")
os.makedirs(OUT, exist_ok=True)
MAKE = {"HyperSSM": lambda n: A.GateHyperSSM(n), "C-stack": lambda n: A.TokenCStack(n, 3), "LSTM": lambda n: A.TokenLSTM(n, 3)}
print("device:", DEVICE, "| results:", OUT)

# %% [markdown]
# ## Train and evaluate
# Loss: mean squared error on the Bloch vector. Error: the angle between predicted and true Bloch vectors (degrees);
# infidelity 1 − F = (1 − cos angle)/2 for a pure state.

# %%
def angle(rp, rt):
    return torch.rad2deg(torch.arccos((F.normalize(rp, dim=-1) * rt).sum(-1).clamp(-1, 1)))


@torch.no_grad()
def errors(fn, data, bs=512):
    tok, L, R = data
    return torch.cat([angle(fn(tok[i:i + bs].to(DEVICE), L[i:i + bs].to(DEVICE)), R[i:i + bs].to(DEVICE)).cpu()
                      for i in range(0, len(L), bs)]).numpy()


loss_fn = lambda m, d: F.mse_loss(m(d[0].to(DEVICE), d[1].to(DEVICE)), d[2].to(DEVICE))


def train(name, gates, true_q, seed, val):
    rng = np.random.default_rng(1000 + seed)
    probe = qubit.circuits(gates, true_q, (1, 5), 2048, np.random.default_rng(5000 + seed))
    model = training.multi_start(lambda: MAKE[name](len(gates)).to(DEVICE), N_INIT, WARMUP_STEPS, LR[name],
                                 lambda: qubit.circuits(gates, true_q, (1, 5), BATCH, rng), probe, loss_fn, seed)
    batch = lambda step: qubit.circuits(gates, true_q, (TRAIN_LEN[0], 5 if step < CURRICULUM * STEPS else TRAIN_LEN[1]), BATCH, rng)
    return training.fit(model, STEPS, LR[name], batch, loss_fn, lambda m: np.median(errors(m, val)), EVAL_EVERY,
                        eval_from=CURRICULUM * STEPS, log_name=f"{name} seed {seed}")


results, learned = {}, {}
for gs, noisy in SETTINGS:
    gates = qubit.GATESETS[gs]
    true_q = qubit.imperfect(gates, OVER_ROTATION, AXIS_TILT_DEG, GATE_SEED) if noisy else {g: qubit.IDEAL[g] for g in gates}
    key = gs + (" (imperfect gates)" if noisy else "")
    print(f"=== {key}: gates {gates}")
    val = qubit.circuits(gates, true_q, VAL_LEN, N_VAL, np.random.default_rng(7))
    tests = {n: qubit.circuits(gates, true_q, n, N_TEST, np.random.default_rng(100 + n)) for n in TEST_LEN}
    results[key] = {"ideal-gate simulator": {n: errors(qubit.simulator(gates, qubit.IDEAL), tests[n]) for n in TEST_LEN}}
    for name in MODELS:
        for seed in SEEDS:
            path = os.path.join(OUT, f"{key.replace(' ', '_')}_{name}_seed{seed}.pt")
            if os.path.exists(path):
                m = MAKE[name](len(gates)).to(DEVICE); m.load_state_dict(torch.load(path, map_location=DEVICE)); m.eval()
            else:
                m = train(name, gates, true_q, seed, val); torch.save(m.state_dict(), path)
            results[key][f"{name}|{seed}"] = {n: errors(m, tests[n]) for n in TEST_LEN}
            if name == "HyperSSM":
                learned[(key, seed)] = (m, gates, true_q)
            print(f"  {name:8s} seed {seed}: median error (°) " +
                  ", ".join(f"{n}: {np.median(results[key][f'{name}|{seed}'][n]):.2f}" for n in TEST_LEN), flush=True)

# %% [markdown]
# ## Results: median error of the predicted Bloch vector against circuit length

# %%
def summary(res, prefix):
    keys = [k for k in res if k == prefix or k.startswith(prefix + "|")]
    med = np.array([[np.median(res[k][n]) for n in TEST_LEN] for k in keys])
    return med.mean(0), med.std(0)


ROWS = ["ideal-gate simulator"] + MODELS
for key in results:
    print(f"\n{key}: median angle between predicted and true Bloch vectors (°), mean ± s.d. over seeds")
    print(f"{'model':22s}" + "".join(f"{n:>13d}" for n in TEST_LEN))
    for r in ROWS:
        mu, sd = summary(results[key], r)
        print(f"{r:22s}" + "".join(f"{m:8.2f}±{d:<4.2f}" if d > 0 else f"{m:13.2f}" for m, d in zip(mu, sd)))

use_style()
STY = {"ideal-gate simulator": STYLE["reference"], **{m: STYLE[m] for m in MODELS}}
LAB = {"HyperSSM": "HyperSSM, ℍ (4 numbers)", "C-stack": "ℂ diagonal, 3 layers", "LSTM": "LSTM (128 units)",
       "ideal-gate simulator": "simulator, ideal gates"}
TITLE = {"clifford": "Clifford {H, S}", "clifford_T": "Clifford + T", "clifford_T (imperfect gates)": "Clifford + T, imperfect gates"}
fig, axes = plt.subplots(1, len(results), figsize=(3.0 * len(results), 2.9), sharey=True)
for ax, key in zip(np.atleast_1d(axes), results):
    ax.axvspan(*TRAIN_LEN, color=FILL, lw=0, zorder=0)
    for r in ROWS:
        mu, sd = summary(results[key], r)
        mu = np.maximum(mu, 1e-3)
        if sd.any():
            ax.fill_between(TEST_LEN, np.maximum(mu - sd, 1e-3), mu + sd, color=STY[r]["color"], alpha=0.14, lw=0)
        ax.plot(TEST_LEN, mu, label=LAB[r], zorder=3 if r == "HyperSSM" else 2, **STY[r])
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(TITLE[key], fontsize=9)
    ax.set_xticks(TEST_LEN); ax.set_xticklabels([str(n) for n in TEST_LEN]); ax.set_xlabel("gates in the circuit")
    clean_axes(ax)
np.atleast_1d(axes)[0].set_ylabel("median Bloch-vector error (°)")
fig.legend(*np.atleast_1d(axes)[-1].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=7,
           bbox_to_anchor=(0.5, 0.0))
plt.tight_layout(rect=(0, 0.1, 1, 1))
save(fig, "applications_b_qubit", os.path.join(OUT if QUICK else ROOT, "figures"))
plt.show()

# %% [markdown]
# ## Gate characterization: what HyperSSM learned
# The readout can choose any orientation of the Bloch sphere, so the learned gates match the true ones up to a common
# rotation. Frame-independent checks: each gate's rotation angle, and the angle between pairs of gate axes.

# %%
gate_rows = []
for (key, seed), (m, gates, true_q) in learned.items():
    qs = m.gates().cpu().numpy()
    for g, q in zip(gates, qs):
        gate_rows.append(dict(setting=key, seed=seed, gate=g, learned_angle_deg=qubit.rotation_angle_deg(q),
                              true_angle_deg=qubit.rotation_angle_deg(true_q[g]), ideal_angle_deg=qubit.rotation_angle_deg(qubit.IDEAL[g])))
    for i in range(len(gates)):
        for j in range(i + 1, len(gates)):
            gate_rows.append(dict(setting=key, seed=seed, gate=f"axes {gates[i]}–{gates[j]}",
                                  learned_angle_deg=qubit.axis_angle_deg(qs[i], qs[j]),
                                  true_angle_deg=qubit.axis_angle_deg(true_q[gates[i]], true_q[gates[j]])))
gate_table = pd.DataFrame(gate_rows)
print(gate_table[gate_table.seed == SEEDS[0]].round(3).to_string(index=False))

# %% [markdown]
# ## Source data

# %%
curves = pd.DataFrame([dict(setting=key, model=r, gates=n, median_error_deg_mean=float(summary(res, r)[0][i]),
                            sd_over_seeds=float(summary(res, r)[1][i]))
                       for key, res in results.items() for r in ROWS for i, n in enumerate(TEST_LEN)])
per_seed = pd.DataFrame([dict(setting=key, model=k.split("|")[0], seed=int(k.split("|")[1]) if "|" in k else None, gates=n,
                              median_error_deg=float(np.median(v[n])), mean_error_deg=float(np.mean(v[n])), n_circuits=len(v[n]))
                         for key, res in results.items() for k, v in res.items() for n in TEST_LEN])
print("wrote", export_source_data({"error_vs_length": curves, "per_seed": per_seed, "learned_gates": gate_table},
                                  "applications_b_qubit", os.path.join(OUT if QUICK else ROOT, "source_data")))
