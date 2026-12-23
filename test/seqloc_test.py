"""Run: .venv/bin/python test/seqloc_test.py      (numpy, opencv and scipy only)
A phone walks through a room of known points. Its own tracking drifts, matches have noise and mistakes, and the map is a little wrong.
1. Its last pictures solved together (seqloc.py) must beat one picture at a time, and one odd picture must not move it.
2. A scan walk with strong drift must come out straight (motion links in bundle.py)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "worker"))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import bundle  # noqa: E402
import seqloc  # noqa: E402

fails = 0
K = (520.0, 520.0, 320.0, 240.0)


def ok(cond, msg):
    global fails
    print(("PASS " if cond else "FAIL ") + msg)
    fails += not cond


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def look(yaw, pitch=0.0):
    """camera <- world, looking along yaw (0 = +y), pitch up positive."""
    R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float) @ rot_z(yaw).T
    return cv2.Rodrigues(np.array([pitch, 0, 0.0]))[0] @ R


rng = np.random.default_rng(5)
n = 1500
side = rng.integers(0, 4, n)
u, h = rng.uniform(-4, 4, n), rng.uniform(0, 2.6, n)
P = np.stack([np.where(side < 2, u, np.where(side == 2, -4.0, 4.0)), np.where(side < 2, np.where(side == 0, 4.0, -4.0), u), h], 1)
P += rng.normal(0, 0.25, P.shape) * [1, 1, 0]                       # furniture: not everything is flat on the walls
MAP = P + np.stack([0.03 * np.sin(P[:, 1]), 0.03 * np.cos(P[:, 0]), 0.01 * np.sin(P[:, 0])], 1)      # the map is locally bent by up to 3 cm


def path(k):
    a = k * 0.22
    return look(-a + 0.6 * np.sin(k), 0.15 * np.sin(1.7 * k)), np.array([1.6 * np.cos(a), 1.6 * np.sin(a), 1.4 + 0.1 * np.sin(k)])


def see(R, C, pts, limit, noise=0.8):
    c = (pts - C) @ R.T
    uv = np.stack([K[0] * c[:, 0] / np.maximum(c[:, 2], .01) + K[2], K[1] * c[:, 1] / np.maximum(c[:, 2], .01) + K[3]], 1)
    k = np.flatnonzero((c[:, 2] > 0.4) & (uv > 0).all(1) & (uv[:, 0] < 640) & (uv[:, 1] < 480))
    k = rng.permutation(k)[:limit]
    return k, uv[k] + rng.normal(0, noise, (len(k), 2))


class Phone:
    """Own tracking: another start, and drift with every metre."""
    def __init__(self, a=1.1, off=(3, -2, 0.4), pos=0.012, yaw=0.12):
        self.a, self.off, self.pos, self.yaw, self.prev = a, np.array(off, float), pos, np.radians(yaw), None

    def __call__(self, R, C):
        if self.prev is not None:
            d = np.linalg.norm(C - self.prev)
            keep = rot_z(self.a) @ C
            self.a += self.yaw * d
            self.off = self.off + keep - rot_z(self.a) @ C + self.pos * d * np.array([.6, .7, .39])
        self.prev = C
        return R @ rot_z(self.a).T, rot_z(self.a) @ C + self.off


def alone(X, x):
    done, r, t, inl = cv2.solvePnPRansac(X, x, bundle.kmat(K), None, reprojectionError=5.0, iterationsCount=500)
    r, t = cv2.solvePnPRefineLM(X[inl.ravel()], x[inl.ravel()], bundle.kmat(K), None, r, t)
    R = cv2.Rodrigues(r)[0]
    return {"R": R, "C": -R.T @ t.ravel(), "inliers": len(inl)}


ang = lambda R: np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
f, ph, one, tog, dirs, claim, weak = seqloc.Follower(), Phone(), [], [], [], [], 0
for k in range(40):
    R, C = path(k)
    A, q = ph(R, C)
    few = k > 5 and k % 7 == 0                                       # now and then hardly anything is recognised
    idx, x = see(R, C, P, 14 if few else 70)
    X = MAP[idx].copy()
    bad = rng.random(len(X)) < 0.2
    X[bad] = MAP[rng.integers(0, n, bad.sum())]
    s = None if few else alone(X, x)
    if k == 20:                                                      # looks exactly like another place
        s = dict(s, C=s["C"] + [1.5, 0.4, 0])
        x = cv2.projectPoints(X, cv2.Rodrigues(s["R"])[0], -s["R"] @ s["C"], bundle.kmat(K), None)[0].reshape(-1, 2)
        ok(f.add(A, q, K, X, x, s) is None, "one odd picture is held back")
        continue
    r = f.add(A, q, K, X, x, s)
    if few:
        weak += r is not None
    if r and s and k > 5:
        one.append(100 * np.linalg.norm(s["C"] - C)); tog.append(100 * np.linalg.norm(r["C"] - C)); dirs.append(ang(r["R"] @ R.T)); claim.append(100 * r["sp"])
print(f"     one picture at a time {np.median(one):.1f} cm (worst {max(one):.1f}), solved together {np.median(tog):.1f} cm (worst {max(tog):.1f}), direction {np.median(dirs):.2f} deg, it claims {np.median(claim):.1f} cm")
ok(np.median(tog) < 0.8 * np.median(one) and max(tog) < 1.2 * max(one), "the last pictures together are more exact than one at a time")
ok(np.median(dirs) < 0.5, "direction within half a degree")
ok(weak >= 3, f"pictures with only a few matches still count ({weak} of 5)")
# the phone lost its tracking and is really somewhere else: after three pictures that agree, believe it
ph.off = ph.off + [2.0, 0, 0]
got = []
for k in range(40, 44):
    R, C = path(k)
    A, q = ph(R, C)
    idx, x = see(R, C, P, 70)
    r = f.add(A, q, K, MAP[idx], x, alone(MAP[idx], x))
    got.append(None if r is None else 100 * np.linalg.norm(r["C"] - C))
ok(got[0] is None and got[1] is None and got[3] is not None and got[3] < 8, f"a real jump is accepted once three pictures agree ({['held' if g is None else round(g, 1) for g in got]} cm)")

# ---- the scan walk: strong drift, the walk ends where it began
ph, F, truth, seen = Phone(0, (0, 0, 0), pos=0.05, yaw=0.5), [], [], []
for k in range(34):
    R, C = path(k)
    A, q = ph(R, C)
    idx, x = see(R, C, P, 260, 0.5)
    F.append({"K": K, "R": A, "C": q, "R0": A, "C0": q, "kp": x})
    truth.append((R, C)); seen.append({int(p): j for j, p in enumerate(idx)})
pairs = []
for j in range(len(F)):
    for i in range(j):
        both = [p for p in seen[i] if p in seen[j]]
        if len(both) >= 15:
            pairs.append((i, j, np.array([seen[i][p] for p in both]), np.array([seen[j][p] for p in both])))
links = [(k - 1, k, F[k]["R0"] @ F[k - 1]["R0"].T, F[k - 1]["R0"] @ (F[k]["C0"] - F[k - 1]["C0"]), 0.03, np.radians(0.4)) for k in range(1, len(F))]


def off_by(G):
    A, B = np.array([g["C"] for g in G]), np.array([c for _, c in truth])
    a, b = A - A.mean(0), B - B.mean(0)
    Z = rot_z(np.arctan2(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), np.sum(a[:, :2] * b[:, :2])))
    return 100 * np.linalg.norm(a @ Z.T - b, axis=1).max()


def build(**kw):
    G = [dict(g) for g in F]
    uv = np.vstack([g["kp"] for g in G])
    off, fid, groups = bundle.tracks(G, pairs)
    for limit in (60.0, 25.0, 10.0, 5.0, 3.0):
        X, op, oi = bundle.triangulate(groups, uv, fid, G, limit)
        R, C, X, _ = bundle.adjust(G, X, op, oi, uv, fid, **kw)
        for k, g in enumerate(G):
            g["R"], g["C"] = R[k], C[k]
    return off_by(G)


before, held, linked = off_by(F), build(), build(s_pos=0.5, s_yaw=5.0, links=links)
print(f"     scan walk bent by {before:.0f} cm; held at the reported places {held:.0f} cm; tied by the motion between pictures {linked:.1f} cm")
ok(before > 15 and linked < 4 and linked < 0.5 * held, "the drift of a scan walk is taken out of the map")
print("\nall seqloc tests passed" if not fails else f"\n{fails} FAILED")
sys.exit(1 if fails else 0)
