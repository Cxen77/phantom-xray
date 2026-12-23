"""The TUM RGB-D recordings (pictures + motion capture) that the accuracy checks use."""
import os

import cv2
import numpy as np

K = np.array([[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1]])
DIST = np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633])
# The motion-capture clock and the picture clock are not the same. Measured without our own map, from the turning between
# neighbouring pictures (scripts/bench_clock.py): the best agreement is at -10 to -15 ms. Uncorrected, a turning camera looks wrong
# by up to half a degree when it is not.
CLOCK = -0.0125


def poses(root, name):
    d = os.path.join(root, name)
    d = os.path.join(d, os.listdir(d)[0])
    rows = lambda f: [ln.split() for ln in open(os.path.join(d, f)) if not ln.startswith("#")]
    g = np.array([[float(v) for v in r] for r in rows("groundtruth.txt")])
    return [(float(t), os.path.join(d, f)) for t, f in rows("rgb.txt")], g


def pose_at(g, t):
    """True (R camera <- world, C) at motion-capture time t, or None where the recording has a gap."""
    i = int(np.clip(np.searchsorted(g[:, 0], t), 1, len(g) - 1))
    a, b = g[i - 1], g[i]
    if b[0] - a[0] > 0.05:
        return None
    u = np.clip((t - a[0]) / (b[0] - a[0]), 0, 1)
    C, q = a[1:4] * (1 - u) + b[1:4] * u, a[4:] * (1 - u) + b[4:] * u * np.sign(a[4:] @ b[4:])
    x, y, z, w = q / np.linalg.norm(q)
    Rwc = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return Rwc.T, C


def sequence(root, name, clock=CLOCK):
    """[(picture file, R, C)] of one recording."""
    pics, g = poses(root, name)
    out = [(f, pose_at(g, t + clock)) for t, f in pics]
    return [(f, *p) for f, p in out if p]


def load(p):
    return cv2.undistort(cv2.imread(p), K, DIST)


def k4():
    return K[0, 0], K[1, 1], K[0, 2], K[1, 2]


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class Drift:
    """A phone's own tracking: the true motion plus drift, in a private frame (a turn about the vertical axis and a shift)."""
    def __init__(self, seed, start=True, pos=0.012, yaw=0.12):
        r = np.random.default_rng(seed)
        self.dir = r.normal(size=3)
        self.dir /= np.linalg.norm(self.dir)
        self.pos, self.turn = pos, np.radians(yaw) * r.choice([-1, 1])
        self.a, self.off = (r.uniform(-3, 3), r.uniform(-3, 3, 3)) if start else (0.0, np.zeros(3))
        self.prev = None

    def __call__(self, R, C):
        """True pose -> the pose the phone reports, (R camera <- own frame, position in own frame)."""
        if self.prev is not None:
            d = np.linalg.norm(C - self.prev)
            keep = rot_z(self.a) @ C
            self.a += self.turn * d
            self.off = self.off + keep - rot_z(self.a) @ C + self.pos * d * self.dir
        self.prev = C
        Z = rot_z(self.a)
        return R @ Z.T, Z @ C + self.off
