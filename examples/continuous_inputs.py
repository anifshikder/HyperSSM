"""Continuous inputs: learn to integrate a (miscalibrated) gyroscope with one quaternion channel.

    python examples/continuous_inputs.py   # a few minutes on a laptop CPU

A body turns with angular velocity w_k; its orientation after T steps is the ORDERED product of the small rotations
exp(w_k dt / 2). The simulated sensor reports a scaled, biased reading. HyperSSM's channel has transition
exp(W u_k + b): the learned W and b are the sensor's calibration, read straight off the weights. A commutative memory
cannot do this, because the same rotations in a different order end in a different orientation.
"""
import torch

from hyperssm.applications import GyroHyperSSM
from hyperssm.quaternion import angle_deg, ordered_product, qexp

torch.manual_seed(0)
dt, T_train, T_test = 0.02, 50, 1000
true_scale, true_bias = torch.tensor([1.05, 0.97, 1.02]), torch.tensor([0.03, -0.02, 0.01])


def batch(B, T):
    w = torch.cumsum(0.3 * torch.randn(B, T, 3), 1).clamp(-3, 3)           # smooth angular velocity
    reading = w / true_scale + true_bias                                      # what the sensor reports
    return reading, torch.full((B,), T), ordered_product(qexp(w * dt / 2))    # true orientation


model = GyroHyperSSM()                                                        # 12 parameters, 4 numbers of state
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for step in range(3000):
    reading, L, q = batch(64, T_train)
    loss = (1 - (model(reading, L) * q).sum(-1) ** 2).mean()                 # ignores the sign of q
    opt.zero_grad(); loss.backward(); opt.step()

with torch.no_grad():
    reading, L, q = batch(256, T_test)
    err = angle_deg(model(reading, L), q)
    W, b = model.W, model.b
    print(f"trained on {T_train} steps; median orientation error at {T_test} steps: {err.median():.3f} degrees")
    print("learned W / (dt/2):", (torch.diag(W) / (dt / 2)).numpy().round(3), " true scale:", true_scale.numpy())
    print("learned bias correction:", (-(b / torch.diag(W))).numpy().round(3), " true bias:", true_bias.numpy())
