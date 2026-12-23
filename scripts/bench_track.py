"""How exactly does a walking phone know its place in a scanned room? Real pictures and true motion (TUM RGB-D) plus the drift of ARCore.

    python scripts/bench_track.py data/bench/tum [drift=1] [swap]

Phone A scans one recording (its drift ends up in the scan), phone B walks through the other one and looks for itself every 1.2 s.
Between two looks its own drifting tracking carries it on; the error is taken all along the way, not only at the looks.
Errors are measured inside the map: a turn about the vertical axis and a shift are fitted between the scan pictures and their true
places first. All phones share the map, so where the whole map lies in the motion-capture lab is of no interest.
drift=4: four times the drift of one walk round the room, as after a scan of about 40 m. swap: the recordings change roles."""
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "worker")]
import numpy as np
import tum
import seqloc
from room_map import RoomMap

root = sys.argv[1]
times = float(next((a[6:] for a in sys.argv if a.startswith("drift=")), 1))
one, two = ("fr1_desk2", "fr1_desk") if "swap" in sys.argv else ("fr1_desk", "fr1_desk2")
ang = lambda R: np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))

m, phone, truth = RoomMap(), tum.Drift(11, start=False, pos=0.012 * times, yaw=0.12 * times), []
for f, R, C in tum.sequence(root, one):
    A, q = phone(R, C)
    if not truth or np.linalg.norm(C - truth[-1][1]) > 0.3 or R[2] @ truth[-1][0][2] < np.cos(np.radians(12)):
        truth.append((R, C))
        m.add_frame(tum.load(f), tum.k4(), A, q)
b = m.build()


def fit(P, Q, RP, RQ):
    """From the places (good to 1.5 cm) and the directions (0.5 degrees) of the scan pictures."""
    a, c = P - P.mean(0), Q - Q.mean(0)
    W, wp, wr = np.einsum("nki,nkj->ij", RQ, RP), 0.015 ** -2, np.radians(0.5) ** -2 / 2
    Z = tum.rot_z(np.arctan2(wp * np.sum(a[:, 0] * c[:, 1] - a[:, 1] * c[:, 0]) + wr * (W[1, 0] - W[0, 1]), wp * np.sum(a[:, :2] * c[:, :2]) + wr * (W[0, 0] + W[1, 1])))
    return Z, Q.mean(0) - Z @ P.mean(0)


T, RT = np.array([c for _, c in truth]), np.array([r for r, _ in truth])


def lay_over(C, R):
    P = np.array([f[C] for f in m.frames])
    Z, t = fit(P, T, np.array([f[R] for f in m.frames]), RT)
    return Z, t, 100 * np.linalg.norm(P @ Z.T + t - T, axis=1)


(Z, t, now), walked = lay_over("C", "R"), lay_over("C0", "R0")[2]
print(f"scan: {b['frames']} key images, {b['points']} points, {b['secs']} s | off by, cm: as walked median {np.median(walked):.1f}, worst {walked.max():.1f} -> in the map {np.median(now):.1f}, {now.max():.1f}")

seq = tum.sequence(root, two)
seq = [(f, R @ Z, Z.T @ (C - t)) for f, R, C in seq]                 # the truth in the map's own axes
LOOK, STARTS, ahead = 36, 4, np.array([0, 0, 4.0])
res = {"one picture at a time": [], "last pictures together": []}
claim, found, looks = [], {k: 0 for k in res}, 0
for s in range(STARTS):
    phone = tum.Drift(100 + s)
    own = [phone(R, C) for _, R, C in seq]
    at = list(range(s * LOOK // STARTS, len(seq), LOOK))
    fixes = {k: [] for k in res}
    for i in at:
        img, (A, q) = tum.load(seq[i][0]), own[i]
        looks += 1
        for name, track in (("one picture at a time", None), ("last pictures together", (f"walk{s}", A, q))):
            r = m.relocalize(img, K=tum.k4(), track=track)
            if "error" not in r:
                found[name] += 1
                fixes[name].append((i, {"A": A, "q": q, "R": np.array(r["R"]), "C": np.array(r["C"])}))
                if track:
                    claim.append(100 * r["sp"])
    for name, fx in fixes.items():
        for (i, p), j in zip(fx, [k for k, _ in fx[1:]] + [len(seq)]):
            for k in range(i, j, 3):
                R, C = seqloc.carry(p, *own[k])
                Rt, Ct = seq[k][1:]
                res[name].append((100 * np.linalg.norm(C - Ct), ang(R @ Rt.T), 100 * np.linalg.norm(C + R.T @ ahead - Ct - Rt.T @ ahead)))
for name, e in res.items():
    e = np.array(e)
    v = [f"{np.median(e[:, k]):.{d}f} / {np.percentile(e[:, k], 90):.{d}f} / {e[:, k].max():.{d}f}" for k, d in ((0, 1), (1, 2), (2, 1))]
    print(f"{name:24s} found {found[name]} of {looks} | median / 90% / worst: position {v[0]} cm, direction {v[1]} deg, a point 4 m ahead {v[2]} cm")
print(f"the phone's own claim: {np.median(claim):.1f} cm")
