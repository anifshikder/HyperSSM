# %% [markdown]
# # Group word problems Q8, D8, A5, S5: HyperSSM against Icosian's Table 3
#
# Trains HyperSSM on **Q8_8, D8_8, A5_60 and S5_120** (every group element is a token) over 5 seeds and reports the
# mean ± sample std over seeds, next to the numbers of Icosian (Table 3) and Terzić et al. (PD-SSM, Table 3).
#
# Models (the minimal ones the theory allows):
# * **Q8 → one quaternion channel, raw readout q** (4 numbers of state): Q8 = {±1, ±i, ±j, ±k} is itself a group of unit
#   quaternions, so the readout must see the sign of q (q qᵀ would collapse Q8 onto V4).
# * **D8 → one quaternion channel, readout q qᵀ**: D8 is a group of 3D rotations; its lift is the binary dihedral group
#   of order 16 and the readout ignores ±1.
# * **A5 → one quaternion channel**, readout q qᵀ.
# * **S5 → ℝ± → ℍ**: a sign channel (exactly ±1 in the forward pass) beneath the quaternion layer, whose generator is
#   bilinear in the token and in [1, sign at t−1]; readout χ(ℍ) ⊗ [1, sign]. Two quaternion channels (9 numbers of
#   state); loss on every prefix; the sign layer is first trained alone for 3,000 steps on the task labels.
#
# Protocol: training lengths 3–40 (3–5 for the first 30%, then a ramp), checkpoint selection on 512 sequences of
# lengths 40–256, restarts for attempts below 90% halfway through (up to 20 for Q8 and D8, 8 for A5 and S5). Reported:
# final-token accuracy on 2,048 sequences of lengths 40–256 and 256 of lengths 256–1,000, and the all-position token
# accuracy (Icosian's metric).

# %%
# ========================= configuration =========================
QUICK = False                      # True: a few training steps per run, to check the notebook end to end on a CPU
TASKS = ["Q8_8", "D8_8", "A5_60", "S5_120"]
SEEDS = [0, 1, 2, 3, 4]
N_VAL, N_EXT, N_SEL = 2048, 256, 512

# %%
import os, sys
ROOT = os.path.abspath("..") if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
import torch

from hyperssm import presets, tasks, training
from hyperssm.training import WordConfig, evaluate

DEVICE = training.default_device()
RECIPE = {"Q8": (WordConfig(restarts=20), 1), "D8": (WordConfig(restarts=20), 1), "A5": (WordConfig(), 1),
          "S5": (WordConfig(supervision="all", stage1=3000), 2)}           # (training config, quaternion channels K)
OUT = os.path.join(ROOT, "results", "groups")
if QUICK:
    SEEDS, N_VAL, N_EXT = [0, 1], 256, 64
    for c, _ in RECIPE.values():
        c.steps, c.eval_every, c.restarts, c.stage1 = 200, 100, 0, min(c.stage1, 100)
    OUT = os.path.join(ROOT, "results", "quick", "groups")
LOG = training.ResultsLog(os.path.join(OUT, "runs.jsonl"))
print("device:", DEVICE, "| results:", OUT)

# %% [markdown]
# ## Train (resumable)

# %%
def run(task, seed):
    cfg, K = RECIPE[task.split("_")[0]]
    gen, vocab, classes = tasks.task_spec(task)
    val = training.batches(gen, N_VAL, 40, 256, 10_000 + seed)
    ext = training.batches(gen, N_EXT, 256, 1000, 20_000 + seed)
    model, info = training.train_word_problem(lambda: presets.build(task, vocab, classes, K=K, device=DEVICE), gen,
                                              classes, tuple(a[:N_SEL] for a in val), seed, cfg, tag=task)
    torch.save(model.state_dict(), os.path.join(OUT, f"{task}_seed{seed}.pt"))
    return dict(task=task, seed=seed, val=evaluate(model, val), ext=evaluate(model, ext),
                val_all=training.evaluate_all_positions(model, val, task), K=K, state_size=model.state_size,
                supervision=cfg.supervision, **info)


for task in TASKS:
    for seed in SEEDS:
        if LOG.done(task, seed):
            print(f"skip {task} seed {seed} (done)")
            continue
        r = run(task, seed)
        LOG.append(r)
        print(f"==> {task} seed {seed}  val(40–256) {r['val']:.4f}  ext(256–1000) {r['ext']:.4f}  "
              f"attempts {r['attempts']}  ({r['secs']:.0f}s)", flush=True)

# %% [markdown]
# ## Results: mean ± sample std over seeds, next to Icosian's Table 3
# Icosian, Table 3: **one** layer of width 1024 and state 128, token accuracy over **all positions** at lengths 40–256,
# mean ± sd over five seeds. Our S5 model has **two** layers (ℝ± → ℍ), so its row is not the single-layer setting of
# their table (one Icosian layer cannot represent S5). Terzić et al., Table 3: best over 3 seeds × 5 learning rates,
# final token, lengths 40–256, their own random generators (not public), so tasks match in size, not exactly.

# %%
ICOSIAN_T3 = {  # Icosian, Table 3, mean ± sd over five seeds (transcribed: verify against the paper)
    "Q8": {"Flash PD-SSM": "100.0±0.1", "GDN": "52.7±0.9", "GDP": "56.0±1.6", "Mamba-3": "37.0±1.6", "Icosian": "92.1±15.9"},
    "D8": {"Flash PD-SSM": "100.0±0.0", "GDN": "61.1±1.6", "GDP": "99.7±0.2", "Mamba-3": "39.1±4.8", "Icosian": "99.6±0.5"},
    "A5": {"Flash PD-SSM": "100.0±0.0", "GDN": "18.1±0.2", "GDP": "99.9±0.2", "Mamba-3": "7.9±0.0", "Icosian": "100.0±0.0"},
    "S5": {"Flash PD-SSM": "67.1±44.7", "GDN": "9.9±1.0", "GDP": "41.5±4.2", "Mamba-3": "6.1±0.4", "Icosian": "12.3±2.8"},
}
rows = LOG.rows()
sd = lambda a: float(np.std(a, ddof=1)) if len(a) > 1 else 0.0
ms = lambda a: f"{np.mean(a):.1f}±{sd(a):.1f}" if len(a) else "–"
table = []
for t in TASKS:
    rs = sorted([r for r in rows if r["task"] == t], key=lambda r: r["seed"])
    if not rs:
        continue
    g = t.split("_")[0]
    v, e, va = [100 * r["val"] for r in rs], [100 * r["ext"] for r in rs], [100 * r["val_all"] for r in rs]
    table.append(dict(task=t, layers="2 (ℝ±→ℍ)" if g == "S5" else "1 (ℍ)", state=rs[0]["state_size"], seeds=len(rs),
                      final_token_40_256=ms(v), exact_40_256=f"{sum(x == 100 for x in v)}/{len(v)}",
                      all_positions_40_256=ms(va), final_token_256_1000=ms(e),
                      exact_256_1000=f"{sum(x == 100 for x in e)}/{len(e)}",
                      attempts=np.mean([r["attempts"] for r in rs]), **ICOSIAN_T3[g]))
table = pd.DataFrame(table)
print(table.to_string(index=False))

per_seed = pd.DataFrame([dict(task=r["task"], seed=r["seed"], acc_40_256=round(100 * r["val"], 2),
                              acc_all_positions_40_256=round(100 * r["val_all"], 2), acc_256_1000=round(100 * r["ext"], 2),
                              attempts=r["attempts"], seconds=round(r["secs"])) for r in rows])
os.makedirs(os.path.join(OUT if QUICK else ROOT, "source_data"), exist_ok=True)
from hyperssm.plotting import export_source_data
print("wrote", export_source_data({"table": table, "per_seed": per_seed}, "table_groups",
                                  os.path.join(OUT if QUICK else ROOT, "source_data"), extra_files=[LOG.path]))
