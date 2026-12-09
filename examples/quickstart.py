"""Quickstart: train HyperSSM on three state-tracking tasks and read the learned rule off the weights.

    python examples/quickstart.py          # about a minute on a laptop CPU

Each task gets the number system the theory prescribes (hyperssm/presets.py):
  parity            -> one real channel (+1 / -1)
  cycle navigation  -> one complex channel (a clock hand); its lattice n is discovered after training
  A5 (icosahedron)  -> one quaternion channel (a 3D orientation), sign-invariant readout
"""
import math

import numpy as np
import torch

from hyperssm import presets, snapping, tasks, training

for task, steps, score in [("parity", 1500, training.evaluate),
                           ("cycle_nav", 5000, snapping.snapped_score),
                           ("A5_2", 4000, training.evaluate)]:
    gen, vocab, classes = tasks.task_spec(task)
    val = training.batches(gen, 512, 40, 256, seed=10_000)                  # lengths 40–256 (trained on 3–40)
    cfg = training.WordConfig(steps=steps, restarts=8)
    model, info = training.train_word_problem(lambda: presets.build(task, vocab, classes), gen, classes, val,
                                              seed=0, cfg=cfg, score=score, log=False)
    model.hard = False
    lattices = snapping.discover_lattices(model, val, log=False)          # complex layers only
    print(f"{task:10s} accuracy on lengths 40–256: {training.evaluate(model, val):.4f}   "
          f"numbers of state: {model.state_size}   discovered lattice: {lattices or '-'}")

# Read the A5 model: each token's transition exp(v) is a rotation by 2|v|. The two generators of A5 used here have
# orders 3 and 5, so the learned rotations should be 120° and 72° or 144°, about symmetry axes of one icosahedron.
E = model.layers[0].E.detach()[1:, 0, 0]                                   # (tokens, 3)
for v, name in zip(E, ["(0 1 2)", "(0 1 2 3 4)"]):
    angle = math.degrees(2 * v.norm().item()) % 360
    print(f"learned transition for {name:12s}: rotation by {min(angle, 360 - angle):6.2f} degrees")
