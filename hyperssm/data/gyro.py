"""BROAD (Laidig et al., Data 2021): an IMU with optical motion capture, 39 trials at 286 Hz (MIT / CC-BY-4.0).

The task: from the gyroscope readings in a window, predict the rotation of the body between the window's ends,
Δq = q(start)⁻¹ ⊗ q(end), with ground truth from motion capture.
"""
import json
import os
import urllib.request

import numpy as np
import torch

from ..quaternion import conj_np, ordered_product, qexp, qmul_np

BASE_URL = "https://raw.githubusercontent.com/dlaidig/broad/main/data_hdf5/"

# test only on trials that rotate (translation-only trials stay in training: on them, "no rotation" is nearly right)
TEST_TRIALS = ["03_undisturbed_slow_rotation_C", "07_undisturbed_fast_rotation_B",
               "20_undisturbed_slow_combined_360s", "23_undisturbed_fast_combined_360s",
               "24_disturbed_tapping_A", "26_disturbed_phone_vibration_A",
               "31_disturbed_stationary_magnet_D", "38_disturbed_office_B"]
VAL_TRIALS = ["02_undisturbed_slow_rotation_B", "19_undisturbed_slow_combined_240s",
              "29_disturbed_stationary_magnet_B"]


class Broad:
    """The BROAD trials, gyroscope averaged over blocks of `downsample` samples (286 Hz → 57 Hz for 5)."""

    def __init__(self, data_dir="data/broad", downsample=5, trials=None):
        import h5py
        os.makedirs(data_dir, exist_ok=True)
        index = os.path.join(data_dir, "trials.json")
        if not os.path.exists(index):
            urllib.request.urlretrieve(BASE_URL + "trials.json", index)
        names = sorted(json.load(open(index))["trials"].keys()) if trials is None else sorted(trials)
        self.trials, self.downsample = {}, downsample
        for name in names:
            path = os.path.join(data_dir, name + ".hdf5")
            if not os.path.exists(path):
                urllib.request.urlretrieve(BASE_URL + name + ".hdf5", path)
            with h5py.File(path, "r") as f:
                gyr, quat, fs = f["imu_gyr"][()], f["opt_quat"][()], float(f.attrs["sampling_rate"])
            n = len(gyr) // downsample
            gyr = gyr[: n * downsample].reshape(n, downsample, 3).mean(1)       # mean angular velocity per block
            quat = quat[: n * downsample: downsample]                            # orientation at each block's start
            self.trials[name] = dict(gyr=gyr.astype(np.float32), quat=quat)
            self.dt = downsample / fs
        self.split = {"test": [t for t in TEST_TRIALS if t in self.trials],
                      "val": [t for t in VAL_TRIALS if t in self.trials]}
        self.split["train"] = [t for t in self.trials if t not in self.split["test"] + self.split["val"]]

    def windows(self, split, secs, n, rng):
        """n windows of a fixed duration (or durations drawn from a range), from random trials of the split and random
        start times whose motion-capture orientation is valid at both ends. Returns gyro readings (n, T, 3),
        right-padded with zeros (no rotation), lengths (n,) and the target relative rotations (n, 4)."""
        trials = self.split[split] if isinstance(split, str) else split
        lo, hi = (secs, secs) if np.isscalar(secs) else secs
        X, Y, L = [], [], []
        while len(X) < n:
            tr = self.trials[trials[rng.integers(len(trials))]]
            T = int(round(rng.uniform(lo, hi) / self.dt))
            if len(tr["gyr"]) <= T + 1:
                continue
            s = int(rng.integers(0, len(tr["gyr"]) - T - 1))
            q0, q1 = tr["quat"][s], tr["quat"][s + T]
            if np.isnan(q0).any() or np.isnan(q1).any():
                continue
            rel = qmul_np(conj_np(q0), q1)
            rel /= np.linalg.norm(rel)
            X.append(tr["gyr"][s: s + T])
            Y.append(rel)
            L.append(T)
        Xp = np.zeros((n, max(L), 3), np.float32)
        for i, x in enumerate(X):
            Xp[i, : len(x)] = x
        return torch.from_numpy(Xp), torch.tensor(L), torch.from_numpy(np.array(Y, np.float32))


def gyro_integration(x, L, dt, wrong_order=False):
    """The physics formula with the raw readings x (rad/s): exp(ω_1 dt/2) ⊗ exp(ω_2 dt/2) ⊗ ⋯ (or reversed)."""
    v = x * dt / 2 * (torch.arange(x.shape[1], device=x.device)[None] < L[:, None]).float().unsqueeze(-1)
    return ordered_product(qexp(v), reverse=wrong_order)
