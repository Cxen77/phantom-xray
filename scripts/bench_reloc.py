"""How exactly does a camera find itself in a scanned room? Real pictures with motion-capture ground truth (TUM RGB-D).

The map is made from one recording (fr1_desk), the test pictures come from another one of the same office (fr1_desk2).

    python scripts/bench_reloc.py data/bench/tum room|sift [queries=60] [drift]

`drift`: the scan poses get ARCore-like drift (1.2 % and 0.12 degrees per metre) instead of being perfect."""
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
root, kind = sys.argv[1], sys.argv[2]
NQ, DRIFT = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 60, "drift" in sys.argv
OFFSET = float(next((a[3:] for a in sys.argv if a.startswith('dt=')), 0))      # seconds between the picture and motion-capture clocks
K = np.array([[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1]])
DIST = np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633])


def sequence(name):
    d = os.path.join(root, name)
    d = os.path.join(d, os.listdir(d)[0])
    rows = lambda f: [ln.split() for ln in open(os.path.join(d, f)) if not ln.startswith("#")]
    g = np.array([[float(v) for v in r] for r in rows("groundtruth.txt")])
    out = []
    for t, f in rows("rgb.txt"):
        t = float(t) + OFFSET
        i = int(np.clip(np.searchsorted(g[:, 0], t), 1, len(g) - 1))
        a, b = g[i - 1], g[i]
        if b[0] - a[0] > 0.05:
            continue
        u = np.clip((t - a[0]) / (b[0] - a[0]), 0, 1)
        C, q = a[1:4] * (1 - u) + b[1:4] * u, a[4:] * (1 - u) + b[4:] * u * np.sign(a[4:] @ b[4:])
        x, y, z, w = q / np.linalg.norm(q)
        Rwc = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        out.append((os.path.join(d, f), Rwc.T, C))
    return out


def load(p):
    return cv2.undistort(cv2.imread(p), K, DIST)


if kind == "dump":                       # for scripts/e2e.js: undistorted pictures and true poses of both recordings
    import json
    out = {}
    for name in ("fr1_desk", "fr1_desk2"):
        rows = []
        for i, (p, R, C) in enumerate(sequence(name)):
            f = f"{name}_{i:04d}.jpg"
            cv2.imwrite(os.path.join(sys.argv[3], f), load(p), [cv2.IMWRITE_JPEG_QUALITY, 90])
            rows.append({"f": f, "R": R.tolist(), "C": C.tolist()})
        out[name] = rows
    with open(os.path.join(sys.argv[3], "poses.json"), "w") as fh:
        json.dump({"K": [517.3, 516.5, 318.6, 255.3], "seq": out}, fh)
    sys.exit(0)
if kind == "room":
    from room_map import RoomMap
    m = RoomMap()
else:
    from survey import SurveyMap
    m = SurveyMap(features="sift")
seq = sequence("fr1_desk")
rng = np.random.default_rng(1)
last, n, t0, walked, yaw, off = None, 0, time.time(), 0.0, 0.0, np.zeros(3)
dirs = rng.normal(size=3); dirs /= np.linalg.norm(dirs)
prevC = seq[0][2]
for p, R, C in seq:
    step = np.linalg.norm(C - prevC); prevC = C
    if DRIFT:
        yaw += np.radians(0.12) * step; off = off + 0.012 * step * dirs
    if last is None or np.linalg.norm(C - last[1]) > 0.2 or R[2] @ last[0][2] < np.cos(np.radians(12)):
        last = (R, C)
        c, s = np.cos(yaw), np.sin(yaw)
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        C0 = seq[0][2]
        m.add_frame(load(p), (K[0, 0], K[1, 1], K[0, 2], K[1, 2]), R @ Rz.T, Rz @ (C - C0) + C0 + off)
        n += 1
t1 = time.time()
b = m.build()
print(f"{kind}: {n} key images in {t1 - t0:.1f} s, {b['points']} points, built in {b['secs']} s, scan poses moved {b.get('moved_cm', 0)} cm, fit {b.get('px')} px")
q = sequence("fr1_desk2")
q = [q[i] for i in np.linspace(0, len(q) - 1, NQ).astype(int)]
eC, eR, ms, claim, fail = [], [], [], [], 0
for p, R, C in q:
    img = load(p)
    t = time.perf_counter()
    r = m.relocalize(img, K=(K[0, 0], K[1, 1], K[0, 2], K[1, 2]))
    ms.append((time.perf_counter() - t) * 1e3)
    if "error" in r:
        fail += 1
        continue
    eC.append(100 * np.linalg.norm(np.array(r["C"]) - C))
    eR.append(np.degrees(np.arccos(np.clip((np.trace(np.array(r["R"]) @ R.T) - 1) / 2, -1, 1))))
    claim.append(100 * r.get("sp", np.nan))
eC, eR = np.array(eC), np.array(eR)
print(f"found {len(eC)} of {len(q)} | position median {np.median(eC):.1f} cm, 90% {np.percentile(eC, 90):.1f} cm, worst {eC.max():.0f} cm | direction median {np.median(eR):.2f} deg, 90% {np.percentile(eR, 90):.2f} deg | "
      f"within 5 cm + 2 deg: {100 * np.sum((eC < 5) & (eR < 2)) / len(q):.0f}% | own estimate {np.nanmedian(claim):.1f} cm | {np.median(ms[3:]):.0f} ms")
