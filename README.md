# HyperSSM

**State-space models whose memory uses the right number system for the task.**

Companion code for *Symmetry in Time: A Representation Theory of Linear Recurrent Memory*
(Anif N. Shikder, Ramit Dey, Jan Minac, and Lyle E. Muller).

---

## The idea in one minute

A state-space model (SSM) such as S4, LRU or Mamba stores its past in a bank of numbers and updates each one by
multiplying it by another number chosen by the input. Real and complex numbers commute (`ab = ba`), so the same steps
in a different order end in the same state: the memory cannot tell *a quarter turn forward, then left* from *left,
then forward*.

The paper shows that a linear recurrent memory is a *representation* of the sequence it reads, and that every such
memory splits into independent blocks over three number systems:

| number system | numbers per channel | what one channel can remember | example task |
|---|---|---|---|
| real ℝ (±1) | 1 | a single bit: parity | is the number of `b`s even? |
| complex ℂ | 2 | counting modulo n (a clock hand) | position on a cycle |
| quaternion ℍ | 4 | 3D rotations, including the 60 rotations of an icosahedron (A5) | orientation of a body, a qubit |
| ℝ beneath ℍ (two layers) | 5 | all 120 permutations of five objects (S5) | shuffling five cards |

HyperSSM lets each channel choose its number system, keeps the parallel scan of an SSM (linear time, log-depth
training), and reads its state with a small linear readout.

## Install

```bash
git clone https://github.com/anifshikder/HyperSSM.git
cd HyperSSM
pip install -e .            # PyTorch >= 2.0, NumPy, SciPy, Matplotlib, pandas
pytest -q                   # unit tests, including the hand-set S5 construction (seconds)
```

## Quickstart

```python
from hyperssm import presets, tasks, training

gen, vocab, classes = tasks.task_spec("A5_2")               # A5 from 2 generators
val = training.batches(gen, 512, 40, 256, seed=0)           # lengths 40–256 (training uses 3–40)
model, info = training.train_word_problem(lambda: presets.build("A5_2", vocab, classes), gen, classes, val,
                                          seed=0, cfg=training.WordConfig(steps=4000))
print(model.algebra, model.state_size, training.evaluate(model, val))   # ℍ  4  1.0
```

```bash
python examples/quickstart.py          # parity, cycle navigation and A5, then reads the learned rotations
python examples/continuous_inputs.py   # learns to integrate a miscalibrated gyroscope (a few minutes)
```

## Using the model

```python
from hyperssm import HyperSSM

import torch
tokens = torch.randint(1, 3, (8, 100))  # token inputs (0 = padding); one prediction per step

model = HyperSSM(vocab=3, classes=60, layers=[dict(alg="H")])                         # A5: one quaternion channel
model = HyperSSM(vocab=121, classes=120, layers=[dict(alg="R"), dict(alg="H")],
                 readout="tensor", straight_through=True)                             # S5: sign beneath quaternion
model = HyperSSM(vocab=20, classes=10,
                 layers=[dict(alg="C", K=8, decay=True, input_term=True), dict(alg="H", K=2)])
logits = model(tokens)                  # (B, T, classes)
states = model.states(tokens)           # one (B, T, channels, state) tensor per layer
```

`hyperssm.presets.build(task, vocab, classes)` gives the layers the theory prescribes for each task. For float inputs
(sensor readings), see `hyperssm.applications`, where one quaternion channel's transition is a learned function of
the input (`GyroHyperSSM`, `GateHyperSSM`, `BackboneHyperSSM`).

| layer key | meaning |
|---|---|
| `alg` | `"R"` (±1), `"C"` (unit complex), `"H"` (unit quaternion) or `"M"` (a dense complex block) |
| `K` | channels in the layer |
| `conv="pair"` | read (previous, current) token pairs, like a width-2 convolution |
| `decay`, `input_term` | x_k = r(u_k) a(u_k) x_{k−1} + b(u_k) instead of pure tracking |
| `chi` | ℍ readout: `"chars"` (the 10 entries of q qᵀ, sign-invariant, default) or `"raw"` (q, for Q8) |
| `lattice` | ℂ: snap to n-th roots of unity in `hard` mode (`snapping.discover_lattices` finds n) |

What the readout sees from each number system: ℝ the sign; ℂ the point on the circle; ℍ the 10 entries of q qᵀ, which
ignore the sign of q (q and −q are the same rotation: the right readout for rotations, A5 and the Bloch vector of a
qubit), or q itself when the sign matters (the quaternion group Q8).

**Task-free training.** Nothing about a task's group is given to the model: real channels are exactly ±1 in the
forward pass (straight-through gradient); complex channels train continuously and are then snapped to the *smallest*
n whose n-th roots of unity give the best validation accuracy; quaternion channels stay continuous.

## Reproducing the paper

Each notebook in `notebooks/` reproduces one figure or table, using the `hyperssm` package for everything else. Each
runs on Google Colab (GPU recommended) and downloads its own data. Figures go to `figures/`, source data (one Excel
sheet per panel, plus CSVs) to `source_data/`, and results and checkpoints to `results/<experiment>/`; finished runs
are skipped on re-execution, so a notebook can be resumed.

| notebook | paper | data |
|---|---|---|
| `table_fsm_benchmark.ipynb` | regular languages, A5 and S5 with 2–120 tokens (Terzić et al. protocol, extended to lengths 256–1000) | generated |
| `table_groups_Q8_D8_A5_S5.ipynb` | Q8, D8, A5, S5 against Icosian's Table 3 | generated |
| `fig4_A5_S5.ipynb` | Fig. 4: exact A5 and S5, the icosahedral group read from the weights | generated |
| `app_gyroscope.ipynb` | applications, panel (a): orientation from a real gyroscope | [BROAD](https://github.com/dlaidig/broad) (downloaded) |
| `app_qubit.ipynb` | applications, panel (b): qubit circuits, imperfect gates | generated |
| `app_protein_backbone.ipynb` | applications, panel (c): protein backbones | [PDB](https://www.rcsb.org) (downloaded) |

Every notebook has `QUICK = False` in its first code cell; set it to `True` to run a few training steps per model and
check the notebook end to end on a CPU in minutes. `python tools/smoke_test.py` does this for all of them.

With the same seeds, the package reproduces the earlier stand-alone notebooks exactly (same data, same initial
weights, same training runs), and their checkpoints load into the package's models. Those notebooks are in the
`v0.1.0` release; they map to the new ones as follows: `1_state_tracking_benchmarks` → `table_fsm_benchmark`,
`2_gyroscope_orientation` → `app_gyroscope`, `3_qubit_gates` → `app_qubit`, `4_protein_backbone` →
`app_protein_backbone`.

**Training notes.** Products of rotations have local minima, so some runs need a restart: training restarts an attempt
that is still far from exact halfway through. A5 trains in under a minute and cycle navigation in about a minute on a
CPU. S5 is much harder to *find* by gradient descent, although the model represents it exactly:
`tests/test_s5_construction.py` sets the two-layer S5 model by hand and checks it is exact at lengths 900–1000.

## Package layout

```
hyperssm/
  model.py         algebras (ℝ±, ℂ, ℍ, M_n(ℂ)), HyperLayer, the HyperSSM stack with its linear readout
  presets.py       the algebra and depth the theory prescribes for each task
  scan.py          parallel prefix and affine scans (associativity is needed, not commutativity)
  quaternion.py    quaternion products, exp map, ordered products, rotation conversions
  tasks.py         regular-language tasks and the Q8 / D8 / A5 / S5 word problems
  training.py      curriculum, restarts and checkpoint selection; multi-start and fit for the applications
  snapping.py      task-free discovery of ℂ lattices, fine-tuning in the snapped form
  analysis.py      reading the group from trained weights: closure, icosahedral alignment, rounding
  applications.py  quaternion models for the gyroscope, qubit and protein, and the baselines (ℂ diagonal, LSTM)
  plotting.py      figure style and source-data export
  data/            BROAD gyroscope data, qubit circuits, PDB backbones
notebooks/         one notebook per figure or table (sources in notebooks/src/*.py; rebuild: python tools/build_notebooks.py)
examples/          quickstart and continuous inputs
tests/             unit tests and the hand-set S5 construction
```

## Citation

```bibtex
@article{shikder2026symmetry,
  title  = {Symmetry in Time: A Representation Theory of Linear Recurrent Memory},
  author = {Shikder, Anif N. and Dey, Ramit and Minac, Jan and Muller, Lyle E.},
  year   = {2026}
}
```

## License

MIT (see `LICENSE`).
