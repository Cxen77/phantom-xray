"""Run: python test/motion_proof_test.py   (needs numpy + opencv, no GPU)
A rendered room with near furniture and far walls: false ARCore motion must be found, real motion never touched."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "worker"))
from motion_proof import MotionProof  # noqa: E402

fails = 0


def ok(c, msg):
    global fails
    print(("PASS " if c else "FAIL ") + msg)
    fails += 0 if c else 1


rng = np.random.default_rng(3)
W, H, F = 360, 640, 520.0        # upright phone
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])


def tex(n=900):
    t = cv2.GaussianBlur(rng.integers(0, 255, (n // 6, n // 6), np.uint8), (3, 3), 0)
    return cv2.resize(t, (n, n), interpolation=cv2.INTER_CUBIC)


def make_room(wall):
    """AR frame: y up, -z forward. Planes: (origin, u edge, v edge, texture), far ones first."""
    return [((-wall, 2.6, -wall), (2 * wall, 0, 0), (0, -4.2, 0), tex()), ((-wall, 2.6, wall), (0, 0, -2 * wall), (0, -4.2, 0), tex()),
            ((wall, 2.6, -wall), (0, 0, 2 * wall), (0, -4.2, 0), tex()),
            ((-0.9, 0.2, -0.5 * wall), (0.8, 0, 0), (0, -1.0, 0), tex(300)), ((0.4, 0.5, -0.4 * wall), (0.7, 0, 0), (0, -1.2, 0), tex(300))]


def rot(yaw, pitch=0.0):
    y, p = np.radians(yaw), np.radians(pitch)
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    return np.diag([1.0, -1.0, -1.0]) @ (Ry @ Rx).T            # camera <- AR


def render(room, R, C):
    img = np.full((H, W), 90, np.uint8)
    for o, u, v, t in room:
        o, u, v = np.array(o, float), np.array(u, float), np.array(v, float)
        A = K @ R @ np.stack([u / t.shape[1], v / t.shape[0], o - C], 1)       # texture pixel -> picture
        c = np.array([[0, 0, 1], [t.shape[1], 0, 1], [t.shape[1], t.shape[0], 1], [0, t.shape[0], 1]], float).T
        if (A @ c)[2].min() < 0.05:                                             # partly behind the camera: draw in strips in front only
            n = 24
            for i in range(n):
                x0, x1 = i * t.shape[1] // n, (i + 1) * t.shape[1] // n
                c = np.array([[x0, 0, 1], [x1, 0, 1], [x1, t.shape[0], 1], [x0, t.shape[0], 1]], float).T
                if (A @ c)[2].min() > 0.05:
                    m = np.zeros_like(t); m[:, x0:x1] = 255
                    w = cv2.warpPerspective(t, A, (W, H)); mk = cv2.warpPerspective(m, A, (W, H), flags=cv2.INTER_NEAREST); img[mk > 0] = w[mk > 0]
            continue
        w = cv2.warpPerspective(t, A, (W, H)); mk = cv2.warpPerspective(np.full_like(t, 255), A, (W, H), flags=cv2.INTER_NEAREST)
        img[mk > 0] = w[mk > 0]
    return np.clip(img.astype(float) + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)


def run(room, true_c, said_c, yaw, n=24, dt=0.14):
    """Moves the camera; returns (metres of false movement removed as a vector, number of proofs)."""
    mp, total, cnt = MotionProof(), np.zeros(3), 0
    for i in range(n):
        R = rot(yaw(i) + rng.normal(0, 0.05), -4 + rng.normal(0, 0.05))
        img = render(room, R, np.array(true_c(i), float))
        pose = {"K": [F, F, W / 2, H / 2, W, H], "raw": {"R": R.ravel().tolist(), "C": list(map(float, said_c(i))), "epoch": 1}}
        r = mp.step(img, [], pose, i * dt)
        if r:
            total += r["v"]; cnt += 1
    return total, cnt


still = lambda i: (0, 0, 0)
for wall in (2.5, 4.0):
    room = make_room(wall)
    n = 24
    v, c = run(room, still, lambda i: (0.05 * i, -0.02 * i, -0.04 * i), lambda i: 4.0 * i)
    said = np.array([0.05, -0.02, -0.04]) * (n - 1)
    ok(np.linalg.norm(v - said) < 0.25 * np.linalg.norm(said), f"{2*wall:.0f} m room, turning on the spot, ARCore claims {np.linalg.norm(said):.2f} m: {np.linalg.norm(v):.2f} m removed ({c} proofs)")
    v, c = run(room, still, lambda i: (0.02 * i, 0, 0), lambda i: 0.0)
    ok(abs(v[0] - 0.02 * (n - 1)) < 0.15, f"{2*wall:.0f} m room, held still, slow creep of {0.02*(n-1):.2f} m: {v[0]:.2f} m removed")
    for name, path, yaw in (("walking sideways while turning", lambda i: (0.05 * i, 0, 0), lambda i: 2.0 * i), ("walking forwards", lambda i: (0, 0, -0.04 * i), lambda i: 0.0),
                            ("raising the phone", lambda i: (0, 0.02 * i, 0), lambda i: 0.0), ("swinging it round at arm's length", lambda i: (-0.5 * np.sin(np.radians(4.0 * i)), 0, 0.5 - 0.5 * np.cos(np.radians(4.0 * i))), lambda i: 4.0 * i)):
        v, c = run(room, path, path, yaw)
        ok(c == 0, f"{2*wall:.0f} m room, really {name}: nothing removed ({np.linalg.norm(v):.2f} m)")
mp = MotionProof()
ok(mp.step(np.zeros((H, W), np.uint8), [], None, 0.0) is None and mp.step(np.zeros((H, W, 3), np.uint8), [], {"K": [1], "raw": {"R": "x"}}, 1.0) is None, "missing or broken pose data is ignored")
print(f"\n{fails} FAILED" if fails else "\nall motion proof tests passed")
sys.exit(1 if fails else 0)
