"""HyperSSM: linear recurrent models whose channels are real, complex or quaternion.

    from hyperssm import HyperSSM, presets, tasks, training
    gen, vocab, classes = tasks.task_spec("A5_60")
    model = presets.build("A5_60", vocab, classes)          # one quaternion channel, 4 numbers of state
"""
from . import analysis, applications, plotting, presets, quaternion, scan, snapping, tasks, training
from .model import ALGEBRAS, Complex, HyperLayer, HyperSSM, MatComplex, MatrixLayer, Quaternion, Real

__version__ = "0.2.0"
__all__ = ["HyperSSM", "HyperLayer", "MatrixLayer", "Real", "Complex", "Quaternion", "MatComplex", "ALGEBRAS",
           "analysis", "applications", "plotting", "presets", "quaternion", "scan", "snapping", "tasks", "training"]
