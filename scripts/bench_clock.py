"""Are the picture clock and the motion-capture clock of a TUM RGB-D recording the same? (they are not: see CLOCK in tum.py)

    python scripts/bench_clock.py data/bench/tum fr1_desk

Our own map plays no part in this: the turning between neighbouring pictures (optical flow + essential matrix) is compared with the
turning that motion capture reports, for many clock offsets. The right offset is where they differ least."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tum

pics, g = tum.poses(sys.argv[1], sys.argv[2])
STEP, seen = 4, []
for i in np.linspace(0, len(pics) - 1 - STEP, 160).astype(int):
    a, b = (cv2.cvtColor(tum.load(pics[k][1]), cv2.COLOR_BGR2GRAY) for k in (i, i + STEP))
    p = cv2.goodFeaturesToTrack(a, 600, 0.005, 8)
    flow = lambda x, y, z: cv2.calcOpticalFlowPyrLK(x, y, z, None, winSize=(25, 25), maxLevel=5)[:2]
    q, ok = flow(a, b, p)
    back, ok2 = flow(b, a, q)
    k = (ok.ravel() > 0) & (ok2.ravel() > 0) & (np.linalg.norm((back - p).reshape(-1, 2), axis=1) < 0.5)
    if k.sum() < 80:
        continue
    E, inl = cv2.findEssentialMat(p[k], q[k], tum.K, cv2.RANSAC, 0.9999, 0.7)
    if E is None or E.shape != (3, 3):
        continue
    n, R, _, _ = cv2.recoverPose(E, p[k], q[k], tum.K, mask=inl)
    if n >= 60:
        seen.append((pics[i][0], pics[i + STEP][0], R))
print(f"{sys.argv[2]}: {len(seen)} pairs of pictures; difference in turning, degrees (median / 75%)")
for ms in range(-40, 45, 5):
    e = []
    for ta, tb, R in seen:
        A, B = tum.pose_at(g, ta + ms / 1000), tum.pose_at(g, tb + ms / 1000)
        if A and B:
            e.append(np.degrees(np.arccos(np.clip((np.trace(R @ A[0] @ B[0].T) - 1) / 2, -1, 1))))
    print(f"  {ms:+4d} ms   {np.median(e):.3f} / {np.percentile(e, 75):.3f}")
