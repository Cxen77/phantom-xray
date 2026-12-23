"""Where is an AR phone in the scanned room? Solved from its last pictures together instead of one at a time.

One picture gives a position that is a few centimetres off, each time in another direction. The phone's own tracking knows the way
from one picture to the next almost exactly. So all matches of the last pictures (map point <-> place in the picture) and the motion
between those pictures go into one solve. This is called tightly coupled localization; it follows the sequence localization of
LaMAR (Sarlin et al., ECCV 2022) and the map factors of SplatTether (Ando et al., 2026), without needing the raw motion sensors.

Camera convention as in room_map.py: x_cam = R (X - C). The phone's own frame is level too (z up): A = camera <- own frame, q = position.
"""
import threading
import time

import cv2
import numpy as np

KEEP = 8                     # pictures solved together
TILT = np.radians(0.4)       # how well the phone knows which way is up
STEP_POS = (0.004, 0.012)    # error of the phone's own motion between two pictures: metres, plus metres per metre walked
STEP_ROT = (np.radians(0.10), np.radians(0.12))
PX = 1.5                     # matches much further off than this lose their say
FULL = 15.0                  # neighbouring matches share the map's errors: a picture never counts for more than this many


def _cross(v):
    out = np.zeros((len(v), 3, 3))
    out[:, 0, 1], out[:, 0, 2], out[:, 1, 0], out[:, 1, 2], out[:, 2, 0], out[:, 2, 1] = -v[:, 2], v[:, 1], v[:, 2], -v[:, 0], -v[:, 1], v[:, 0]
    return out


def _vee(D):
    return 0.5 * np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]])


def _project(p, X):
    c = (X - p["C"]) @ p["R"].T
    z = np.maximum(c[:, 2], 0.05)
    K = p["K"]
    return np.stack([K[0] * c[:, 0] / z + K[2], K[1] * c[:, 1] / z + K[3]], 1), c, z


def solve(pics, iters=15):
    """pics: [{A, q, K, X (map points), x (their places in the picture), R, C (start)}], oldest first. R and C are replaced by the
    solution. Returns the covariance of the last picture (turn, position), 6 x 6."""
    n = len(pics)
    steps = []
    for i in range(n - 1):
        a, b = pics[i], pics[i + 1]
        d = float(np.linalg.norm(b["q"] - a["q"]))
        steps.append((a["A"] @ (b["q"] - a["q"]), b["A"] @ a["A"].T, (STEP_POS[0] + STEP_POS[1] * d) ** -2, (STEP_ROT[0] + STEP_ROT[1] * d) ** -2))
    wt = TILT ** -2

    def system(P, want):
        E, H, g = 0.0, np.zeros((6 * n, 6 * n)) if want else None, np.zeros(6 * n)
        for k, p in enumerate(P):
            s = slice(6 * k, 6 * k + 6)
            uv, c, z = _project(p, p["X"])
            r = uv - p["x"]
            e2 = np.sum(r * r, 1) / PX ** 2
            w = 1 / (1 + e2)
            m = min(1.0, FULL / max(1.0, w.sum()))
            m = p.setdefault("m", m)                                  # fixed during one solve, or the cost would move with it
            E += m * PX ** 2 * np.log1p(e2).sum()
            up = p["R"].T @ p["A"][:, 2]                              # the phone's "up" in map axes, should be (0, 0, 1)
            E += wt * (up[0] ** 2 + up[1] ** 2)
            if want:
                K = p["K"]
                Jc = np.zeros((len(z), 2, 3))
                Jc[:, 0, 0], Jc[:, 0, 2], Jc[:, 1, 1], Jc[:, 1, 2] = K[0] / z, -K[0] * c[:, 0] / z ** 2, K[1] / z, -K[1] * c[:, 1] / z ** 2
                Jx = Jc @ p["R"]
                J = np.concatenate([Jx @ _cross(p["X"] - p["C"]), -Jx], 2)      # turn about the map axes, then position
                H[s, s] += m * np.einsum("nki,nkj,n->ij", J, J, w)
                g[s] -= m * np.einsum("nki,nk,n->i", J, r, w)
                Jt = np.zeros((2, 6))                                 # up' = exp([t]x) up
                Jt[0, 1], Jt[0, 2], Jt[1, 0], Jt[1, 2] = up[2], -up[1], -up[2], up[0]
                H[s, s] += wt * Jt.T @ Jt
                g[s] -= wt * Jt.T @ up[:2]
        for k, (v, M, wp, wr) in enumerate(steps):
            a, b = P[k], P[k + 1]
            d = b["C"] - a["C"]
            ep, er = a["R"] @ d - v, _vee(b["R"] @ a["R"].T @ M.T)
            E += wp * ep @ ep + wr * er @ er
            if want:
                J = np.zeros((6, 12))
                J[:3, :3], J[:3, 3:6], J[:3, 9:] = a["R"] @ _cross(d[None])[0], -a["R"], a["R"]
                J[3:, :3], J[3:, 6:9] = b["R"], -b["R"]
                W = np.array([wp] * 3 + [wr] * 3)[:, None]
                s = slice(6 * k, 6 * k + 12)
                H[s, s] += J.T @ (W * J)
                g[s] -= J.T @ (W[:, 0] * np.concatenate([ep, er]))
        return E, H, g

    for p in pics:
        p.pop("m", None)
    E, H, g = system(pics, True)
    lam = 1e-4
    for _ in range(iters):
        done = True
        for _try in range(5):
            u = np.linalg.solve(H + np.diag(np.diag(H) * lam + 1e-9), g).reshape(n, 6)
            new = [dict(p, R=p["R"] @ cv2.Rodrigues(t[:3])[0].T, C=p["C"] + t[3:]) for p, t in zip(pics, u)]
            E2 = system(new, False)[0]
            if E2 < E:
                done = E - E2 < 1e-5 * E
                for p, q in zip(pics, new):
                    p["R"], p["C"] = q["R"], q["C"]
                lam = max(lam / 5, 1e-8)
                break
            lam *= 10
        if done:
            break
        E, H, g = system(pics, True)
    _, H, _ = system(pics, True)
    return np.linalg.inv(H + np.eye(6 * n) * 1e-9)[-6:, -6:]


def carry(p, A, q):
    """Pose in the map of the phone at (A, q) in its own frame, given one of its pictures p that is solved."""
    W = p["R"].T @ p["A"]                                             # map <- own frame
    th = np.arctan2(W[1, 0] - W[0, 1], W[0, 0] + W[1, 1])             # both are level: only the turn about the vertical counts
    c, s = np.cos(th), np.sin(th)
    Z = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return A @ Z.T, p["C"] + Z @ (q - p["q"])


class Follower:
    """The last pictures of one phone."""
    def __init__(self):
        self.pics, self.odd, self.used = [], [], time.time()

    def predict(self, A, q):
        return carry(self.pics[-1], A, q) if self.pics else None

    def add(self, A, q, K, X, x, single):
        """New picture. single: its own solution {R, C, inliers} or None if it was not enough alone.
        Returns {R, C, sp, st, n (pictures), inliers} for this picture, or None."""
        self.used = time.time()
        p = {"A": np.asarray(A, float), "q": np.asarray(q, float), "K": tuple(K), "X": np.asarray(X, float), "x": np.asarray(x, float)}
        guess = self.predict(p["A"], p["q"])
        if guess is None:
            if single is None:
                return None
            guess = carry(dict(p, R=single["R"], C=single["C"]), p["A"], p["q"])
        elif single is not None:
            # does it agree with where the others say we are? One odd picture is a mistake, three that agree with each other are the truth
            walked = float(np.linalg.norm(p["q"] - self.pics[-1]["q"]))
            turn = np.degrees(np.arccos(np.clip((np.trace(single["R"] @ guess[0].T) - 1) / 2, -1, 1)))
            if np.linalg.norm(single["C"] - guess[1]) > 0.20 + 0.06 * walked or turn > 5 + 0.5 * walked:
                o = dict(p, R=single["R"], C=single["C"])
                self.odd = [e for e in self.odd if np.linalg.norm(carry(e, p["A"], p["q"])[1] - single["C"]) < 0.25][-2:] + [o]
                if len(self.odd) < 3:
                    return None
                self.pics, self.odd = self.odd[:-1], []
                guess = single["R"], single["C"]
            else:
                self.odd = []
        p["R"], p["C"] = guess
        # which matches fit? generous first, because the guess may be a few centimetres off
        f = p["K"][0]
        for limit in (0.05, 0.012):
            uv, c, _ = _project(p, p["X"])
            k = (np.linalg.norm(uv - p["x"], axis=1) < limit * f) & (c[:, 2] > 0.1)
            if k.sum() < 8:
                return None
            use = dict(p, X=p["X"][k], x=p["x"][k])
            pics = [dict(e) for e in self.pics[-(KEEP - 1):]] + [use]
            cov = solve(pics)
            p["R"], p["C"] = pics[-1]["R"], pics[-1]["C"]
        uv, _, _ = _project(pics[-1], pics[-1]["X"])
        fit = int(np.sum(np.linalg.norm(uv - pics[-1]["x"], axis=1) < 4))
        if fit < 8 or fit < 0.25 * len(X):
            return None
        self.pics = pics
        R, C = carry(pics[-1], p["A"], p["q"])
        return {"R": R, "C": C, "sp": float(2 * np.sqrt(np.trace(cov[3:, 3:]) / 3)), "st": float(2 * np.sqrt(cov[2, 2])), "n": len(pics), "inliers": fit}


class Followers:
    """One Follower per phone and tracking session."""
    def __init__(self, most=64):
        self.lock, self.all, self.most = threading.Lock(), {}, most

    def get(self, key):
        with self.lock:
            f = self.all.get(key)
            if f is None or time.time() - f.used > 600:
                f = self.all[key] = Follower()
                f.lock = threading.Lock()
                if len(self.all) > self.most:
                    del self.all[min(self.all, key=lambda k: self.all[k].used)]
            f.used = time.time()
            return f

    def clear(self):
        with self.lock:
            self.all = {}
