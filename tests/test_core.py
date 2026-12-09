"""Fast checks of the core pieces (CPU, seconds): run with  pytest -q"""
import numpy as np
import torch

from hyperssm import analysis, presets, tasks, training
from hyperssm.model import Quaternion
from hyperssm.quaternion import ordered_product, qexp, qexp_stable, qmul
from hyperssm.scan import affine_scan, prefix_scan


def test_quaternion_scan_matches_su2():
    g = torch.randn(64, 3).double() * 2
    sig = [torch.tensor([[0, 1], [1, 0]], dtype=torch.cdouble), torch.tensor([[0, -1j], [1j, 0]], dtype=torch.cdouble),
           torch.tensor([[1, 0], [0, -1]], dtype=torch.cdouble)]
    M = torch.eye(2, dtype=torch.cdouble)
    for v in g:
        M = torch.linalg.matrix_exp(-1j * sum(v[k] * sig[k] for k in range(3))) @ M
    w, x, y, z = prefix_scan(qexp_stable(g[None, :, None, :]), Quaternion().mul)[0, -1, 0]
    Mq = torch.tensor([[w - 1j * z, -1j * x - y], [-1j * x + y, w + 1j * z]], dtype=torch.cdouble)
    assert (Mq - M).abs().max() < 1e-9


def test_ordered_product_both_orders():
    a = qexp(torch.randn(3, 13, 3).double())
    fwd, rev = a[:, 0], a[:, 0]
    for t in range(1, 13):
        fwd, rev = qmul(fwd, a[:, t]), qmul(a[:, t], rev)
    assert torch.allclose(ordered_product(a), fwd) and torch.allclose(ordered_product(a, reverse=True), rev)


def test_affine_scan():
    a, b = torch.randn(2, 9, 4), torch.randn(2, 9, 4)
    h, hs = torch.zeros(2, 4), []
    for t in range(9):
        h = a[:, t] * h + b[:, t]
        hs.append(h)
    assert torch.allclose(affine_scan(a, b), torch.stack(hs, 1), atol=1e-5)


def test_groups():
    assert [tasks.group(g).order for g in ("Q8", "D8", "A5", "S5")] == [8, 8, 60, 120]
    assert len(analysis.ICO_G) == 60


def test_parity_is_learned_exactly():
    gen, vocab, classes = tasks.task_spec("parity")
    val = training.batches(gen, 256, 40, 256, 1)
    cfg = training.WordConfig(steps=600, eval_every=100, restarts=3)
    model, info = training.train_word_problem(lambda: presets.build("parity", vocab, classes), gen, classes, val, 0, cfg,
                                              log=False)
    assert training.evaluate(model, training.batches(gen, 128, 256, 1000, 2)) == 1.0


def test_a5_preset_is_one_quaternion_channel():
    gen, vocab, classes = tasks.task_spec("A5_60")
    torch.manual_seed(0)
    model = presets.build("A5_60", vocab, classes)
    x = torch.as_tensor(gen(4, 50, 50, np.random.default_rng(0))[0])
    assert model(x).shape == (4, 50, classes) and model.state_size == 4
