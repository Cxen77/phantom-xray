"""EYE room scan with learned matching (ALIKED features + LightGlue), for the hub's GPU.

Same job and same interface as survey.SurveyMap (SIFT, CPU), which stays as the fallback:
  scan       an AR phone that is on the map walks through the rooms and uploads key images with their poses
  build      points seen in several key images are triangulated from all of them together
  relocalize one picture from any camera -> its position and direction, with an honest error estimate

Why it finds more: LightGlue compares two whole pictures with each other instead of single features against a pile of
80,000 others, so repeated texture (tiles, shelves, doors) does not confuse it, and it copes with other viewpoints and light.

Camera convention: x_cam = R (X - C), image x right, y down, z forward; world z up. K = (fx, fy, cx, cy).
"""
import json
import os
import time

import cv2
import numpy as np

import bundle
import seqloc
from survey import MIN_BASELINE, SurveyMap, k_from_fov, kmat

SIDE = 800                 # pictures are compared at this size (longest side)
NKP = 1024                 # features per picture
NEIGH = 6                  # key images each new one is matched with
TOP = 6                    # key images compared with a query
MIN_INL = 25
LINK_POS, LINK_ROT = (0.005, 0.015), (0.10, 0.15)      # a phone's error over one step: metres + per metre, degrees + per metre


class RoomMap(SurveyMap):
    def __init__(self, root=None):
        import threading
        import torch
        import kornia.feature as KF
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = KF.ALIKED.from_pretrained("aliked-n16", max_num_keypoints=NKP, device=torch.device(self.dev)).eval() if hasattr(KF.ALIKED, "from_pretrained") else KF.ALIKED(max_num_keypoints=NKP).to(self.dev).eval()
        self.glue = KF.LightGlue("aliked").to(self.dev).eval()
        self.gpu = threading.Lock()
        self.kind = "aliked"
        self.root = root
        self.lock = threading.Lock()
        self.phones = seqloc.Followers()
        self._empty()
        if root:
            os.makedirs(root, exist_ok=True)
            self.load()

    def _empty(self):
        self.frames, self.pairs = [], []            # frames: {K, R, C, kp, desc (tensor), size}; pairs: (i, j, idx_i, idx_j)
        self.points = np.zeros((0, 3), np.float32)
        self.pid = []                               # per frame: which map point each feature is (-1 = none)
        self.built_at = 0.0
        self.index = None

    # ------------------------------------------------------------------ features + matching
    def _features(self, img):
        t = self.torch
        h, w = img.shape[:2]
        s = min(1.0, SIDE / max(h, w))
        if s < 1:
            img = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        x = t.from_numpy(np.ascontiguousarray(img[:, :, ::-1])).permute(2, 0, 1)[None].float().div(255).to(self.dev)
        with self.gpu, t.inference_mode():
            f = self.net(x)[0]
        kp = f.keypoints.float().cpu().numpy() / s
        return kp.astype(np.float32), f.descriptors.half(), (w, h)

    def _glue(self, a, b, thr=0.1):
        """Matches between two feature sets: (indices in a, indices in b)."""
        t = self.torch
        if len(a["kp"]) < 8 or len(b["kp"]) < 8:
            return np.zeros(0, int), np.zeros(0, int)
        side = lambda f: {"keypoints": t.from_numpy(f["kp"]).to(self.dev)[None], "descriptors": f["desc"].float()[None], "image_size": t.tensor([f["size"]], device=self.dev).float()}
        with self.gpu, t.inference_mode():
            r = self.glue({"image0": side(a), "image1": side(b)})
        m, s = r["matches"][0].cpu().numpy(), r["scores"][0].float().cpu().numpy()
        m = m[s > thr]
        return m[:, 0], m[:, 1]

    # ------------------------------------------------------------------ scan
    def add_frame(self, img, K, R, C, own=None):
        """R, C: pose in the map. own: the same moment in the phone's own tracking, (name of the tracking run, R, position); it has no
        jumps when the phone's place in the map is corrected during the scan."""
        kp, desc, size = self._features(img)
        f = {"K": tuple(float(v) for v in K), "R": np.asarray(R, np.float64).reshape(3, 3), "C": np.asarray(C, np.float64).reshape(3), "kp": kp, "desc": desc, "size": size,
             "own": (str(own[0]), np.asarray(own[1], np.float64).reshape(3, 3), np.asarray(own[2], np.float64).reshape(3)) if own else None}
        with self.lock:
            prev, n = list(self.frames), len(self.frames)
            self.frames.append(f)
        cand = []
        for i, g in enumerate(prev):
            d, look = float(np.linalg.norm(g["C"] - f["C"])), float(g["R"][2] @ f["R"][2])
            if d < 4.0 and look > 0.5:
                cand.append((d + 1.5 * (1 - look) + (0.5 if d < MIN_BASELINE else 0), i))
        added = 0
        for _, i in sorted(cand)[:NEIGH]:
            ia, ib = self._glue(prev[i], f)
            keep = self._epipolar(prev[i], f, ia, ib, 25.0)           # loosely: after a long walk the poses are off; build() looks again
            if keep.sum() >= 12:
                with self.lock:
                    self.pairs.append((i, n, ia[keep], ib[keep]))
                added += int(keep.sum())
        return {"features": int(len(kp)), "points": added}

    @staticmethod
    def _epipolar(a, b, ia, ib, px=6.0):
        """Matches that fit the two known poses (loosely: scan poses may be a few centimetres off)."""
        if not len(ia):
            return np.zeros(0, bool)
        ra = np.hstack([(a["kp"][ia] - a["K"][2:]) / a["K"][:2], np.ones((len(ia), 1))]) @ a["R"]
        rb = np.hstack([(b["kp"][ib] - b["K"][2:]) / b["K"][:2], np.ones((len(ib), 1))]) @ b["R"]
        base = b["C"] - a["C"]
        L = np.linalg.norm(base)
        if L < 0.03:
            return np.linalg.norm(np.cross(ra, rb), axis=1) / (np.linalg.norm(ra, axis=1) * np.linalg.norm(rb, axis=1)) < 0.08
        n = np.cross(base / L, ra)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        return np.abs(np.sum(n * rb, 1)) / np.linalg.norm(rb, axis=1) * b["K"][0] < px

    def build(self, adjust=True):
        """Turn the scan into a map. The key image poses are refined together with the points (bundle.py).

        The phone's drift is held out of the map in two ways. What ties the poses is the motion from one key image to the next, not
        the place the phone believed it was at (as in LaMAR, 2022). And after every round all matches are looked at again with the
        better poses, so good ones that a drifted pose had ruled out come back (as in Keystone, 2026)."""
        t0 = time.time()
        with self.lock:
            frames, pairs = [dict(f) for f in self.frames], list(self.pairs)
        for f in frames:                                              # always start from the poses the phone reported
            f["R0"], f["C0"] = f.get("R0", f["R"]), f.get("C0", f["C"])
            f["R"], f["C"] = f["R0"], f["C0"]
        X, moved, px = np.zeros((0, 3)), 0.0, None
        off = np.cumsum([0] + [len(f["kp"]) for f in frames])
        pid = np.full(off[-1], -1, np.int32)
        if pairs:
            links = self._links(frames)
            uv = np.vstack([f["kp"] for f in frames]).astype(np.float64)
            for limit in ((25.0, 10.0, 5.0, 3.0) if adjust else ()):
                off, fid, groups = bundle.tracks(frames, self._agreeing(frames, pairs, limit))
                if not groups:
                    break
                X, op, oi = bundle.triangulate(groups, uv, fid, frames, limit)
                if len(X) < 60:
                    break
                R, C, X, px = bundle.adjust(frames, X, op, oi, uv, fid, s_pos=0.5, s_yaw=5.0, links=links)
                for k, f in enumerate(frames):
                    f["R"], f["C"] = R[k], C[k]
            off, fid, groups = bundle.tracks(frames, self._agreeing(frames, pairs, 3.0 if adjust else 6.0))
            if groups:
                X, op, oi = bundle.triangulate(groups, uv, fid, frames, 3.0 if adjust else 4.0)
                pid[oi] = op
            moved = float(np.median([np.linalg.norm(f["C"] - f["C0"]) for f in frames]))
        with self.lock:
            self.points = np.array(X, np.float32).reshape(-1, 3)
            self.pid = [pid[off[k]:off[k + 1]] for k in range(len(frames))]
            for f, g in zip(self.frames, frames):
                f.update({k: g[k] for k in ("R", "C", "R0", "C0")})
            self.built_at, self.index = time.time(), None
        self.phones.clear()                                           # their pictures were solved in the old map
        self.save()
        return {"frames": len(frames), "pairs": len(pairs), "points": len(X), "secs": round(time.time() - t0, 2),
                "moved_cm": round(100 * moved, 1), "px": round(px, 2) if px else None}

    def _agreeing(self, frames, pairs, px):
        out = []
        for i, j, a, b in pairs:
            k = self._epipolar(frames[i], frames[j], a, b, px)
            if k.sum() >= 12:
                out.append((i, j, a[k], b[k]))
        if not out:                                                   # nothing agrees: bundle.tracks still needs a list to work on
            out = [(0, 0, np.zeros(0, int), np.zeros(0, int))]
        return out

    @staticmethod
    def _links(frames):
        """The motion from each key image to the next one of the same walk, as the phone measured it (bundle.adjust)."""
        out, last = [], {}
        for j, f in enumerate(frames):
            run, R, C = f.get("own") or ("", f["R0"], f["C0"])
            if run in last:
                i, Ri, Ci = last[run]
                d = float(np.linalg.norm(C - Ci))
                if d < 4.0:
                    out.append((i, j, R @ Ri.T, Ri @ (C - Ci), LINK_POS[0] + LINK_POS[1] * d, np.radians(LINK_ROT[0] + LINK_ROT[1] * d)))
            last[run] = (j, R, C)
        return out

    # ------------------------------------------------------------------ find a camera
    def _candidates(self, q, prior):
        """Key images most likely to show the same place: by feature votes, plus by position when we roughly know it."""
        t = self.torch
        n = len(self.pid)
        fr = self.frames[:n]
        if self.index is None or self.index[0] != n:                  # all features of all key images in one table
            self.index = (n, t.cat([f["desc"] for f in fr]), t.cat([t.full((len(f["desc"]),), k, device=self.dev) for k, f in enumerate(fr)]))
        _, D, who = self.index
        with self.gpu, t.inference_mode():
            s = q["desc"].half() @ D.T
            best, at = s.max(1)
            ok = (s.max(0).indices[at] == t.arange(len(s), device=self.dev)) & (best > 0.7)      # mutual best match over the whole map
            top = s.topk(min(8, s.shape[1]), 1)                       # plus weaker votes, so neighbouring views are found too
            votes = t.bincount(who[at[ok]], minlength=n) * 3.0 + t.bincount(who[top.indices[top.values > 0.7]], minlength=n)
            votes = votes.float().cpu().numpy()
        order = list(np.argsort(-votes, kind="stable")[:TOP])
        if prior is not None:
            R, C = np.asarray(prior["R"]).reshape(3, 3), np.asarray(prior["C"])
            near = sorted((float(np.linalg.norm(f["C"] - C)) + 3 * (1 - float(f["R"][2] @ R[2])), i) for i, f in enumerate(fr) if f["R"][2] @ R[2] > 0.5)
            order = list(dict.fromkeys([i for _, i in near[:3]] + order))[:TOP]
        return order

    def _solve(self, X, x, K, free_lens=False):
        """Pose from map points X and picture points x. free_lens: K is only a guess, solve the focal length as well."""
        from scipy.optimize import least_squares
        ok, rv, tv, inl = cv2.solvePnPRansac(X, x, kmat(K), None, iterationsCount=1000, reprojectionError=max(3.0, 0.005 * K[0]), confidence=0.9999, flags=cv2.SOLVEPNP_SQPNP)
        if not ok or inl is None or len(inl) < 8:
            return None
        n = 7 if free_lens else 6

        def lens(p):
            return (K[0] * np.exp(p[6]), K[1] * np.exp(p[6]), K[2], K[3]) if free_lens else K

        def res(p, k):
            return (cv2.projectPoints(X[k], p[:3], p[3:6], kmat(lens(p)), None)[0].reshape(-1, 2) - x[k]).ravel()

        def jac(p, k):
            J = cv2.projectPoints(X[k], p[:3], p[3:6], kmat(lens(p)), None)[1]
            return np.hstack([J[:, :6], J[:, 6:7] * lens(p)[0] + J[:, 7:8] * lens(p)[1]]) if free_lens else J[:, :6]
        p, k = np.concatenate([rv.ravel(), tv.ravel(), np.zeros(n - 6)]), inl.ravel()
        # Solve, look again which matches fit, solve. With an unknown lens start generously: a wrong lens still fits one flat wall
        # perfectly, and only the things in front of it (far off at first) can say so.
        for limit in ((40.0, 20.0, 10.0, 6.0, 4.0) if free_lens else (6.0, 5.0, 4.0)):
            p = least_squares(res, p, jac=jac, args=(k,), loss="cauchy" if free_lens else "soft_l1", f_scale=1.0, x_scale="jac", max_nfev=40).x
            front = (cv2.Rodrigues(p[:3])[0] @ X.T + p[3:6, None])[2] > 0.1
            k = np.flatnonzero((np.linalg.norm(res(p, np.arange(len(X))).reshape(-1, 2), axis=1) < max(limit, 0.006 * lens(p)[0])) & front)
            if len(k) < 8:
                return None
        r = res(p, k).reshape(-1, 2)
        R, _ = cv2.Rodrigues(p[:3])
        rms = float(np.sqrt(np.median(np.sum(r * r, 1)) * 1.44))
        # error estimate: spread of the solution for errors of this size; neighbouring points share map errors -> count fewer
        J = jac(p, k)
        try:
            cov = np.linalg.inv(J.T @ J) * max(rms, 0.7) ** 2 * max(1.0, len(k) / 40.0)
        except np.linalg.LinAlgError:
            return None
        C = -R.T @ p[3:6]
        G = np.zeros((3, 6))                                          # d(centre)/d(pose), numerically
        for q in range(6):
            d = np.zeros(n)
            d[q] = 1e-6
            G[:, q] = (-cv2.Rodrigues((p + d)[:3])[0].T @ (p + d)[3:6] - C) / 1e-6
        # the map itself is not perfect either: never claim better than 1 cm / 0.4 degrees (checked with scripts/bench_reloc.py)
        sp = float(np.hypot(2 * np.sqrt(np.trace(G @ cov[:6, :6] @ G.T) / 3), 0.01))
        st = float(np.hypot(2 * np.sqrt(np.trace(cov[:3, :3]) / 3), np.radians(0.4)))
        every = np.sum(res(p, np.arange(len(X))).reshape(-1, 2) ** 2, 1)
        cost = float(np.minimum(every, 16.0).sum())                   # over all matches, so dropping awkward ones does not pay
        return {"R": R, "C": C, "K": lens(p), "inliers": int(len(k)), "rms": rms, "sp": sp, "st": st, "x": x[k], "cost": cost}

    def relocalize(self, img, K=None, fov=None, prior=None, up=None, track=None):
        """track: (name of the phone's tracking run, its R and position in its own frame at this picture): the picture is then solved
        together with the last ones of the same run (seqloc.py)."""
        with self.lock:
            P, pid, frames, built = self.points, self.pid, self.frames, self.built_at
        if len(P) < 50:
            return {"error": "no survey map yet"}
        h, w = img.shape[:2]
        kp, desc, size = self._features(img)
        q = {"kp": kp, "desc": desc, "size": size}
        if len(kp) < 40:
            return {"error": "picture too plain", "matches": 0}
        phone = self.phones.get(track[0]) if track and K is not None else None
        if phone:
            A, at = np.asarray(track[1], np.float64).reshape(3, 3), np.asarray(track[2], np.float64)
            guess = phone.predict(A, at)
            prior = {"R": guess[0], "C": guess[1]} if guess else prior
        obs = {}                                                      # feature -> {map point: votes}
        tried = 0
        for n, i in enumerate(self._candidates(q, prior)):
            a, b = self._glue(q, frames[i])
            p = pid[i][b]
            for f, k in zip(a[p >= 0], p[p >= 0]):
                obs.setdefault(int(f), {}).setdefault(int(k), 0)
                obs[int(f)][int(k)] += 1
            tried += 1
            if n >= 2 and len(obs) > 250:
                break
        if len(obs) < (MIN_INL if not phone else 8):
            return {"error": f"too few matches with the map ({len(obs)})", "matches": len(obs)}
        fi = np.array(list(obs))
        pi = np.array([max(v, key=v.get) for v in obs.values()])
        X, x = P[pi].astype(np.float64), kp[fi].astype(np.float64)
        if K is not None:
            best, bf = self._solve(X, x, tuple(K)), None
        else:
            best = None
            for f in ([fov] if fov else (50, 58, 67, 77, 88)):                # rough lens angles to start from; the solver finds the exact one
                r = self._solve(X, x, k_from_fov(w, h, float(f)), free_lens=not fov)
                if r and (best is None or r["cost"] < best["cost"]):
                    best = r
            bf = float(np.degrees(2 * np.arctan(max(w, h) / 2 / best["K"][0]))) if best else None
            if best and not 35 < bf < 125:
                best = None
        if phone:
            with phone.lock:
                alone = best if best and self._refuse(best, len(obs), w, h, up) is None else None
                r = phone.add(A, at, K, X, x, alone)
                if built != self.built_at:
                    return {"error": "the map was just rebuilt"}
            if not r:
                return {"error": "does not agree with the last pictures" if alone else "no consistent pose", "matches": len(obs), "inliers": best["inliers"] if best else 0}
            # neighbouring pictures share the map's errors, so never claim better than 2 cm / 0.25 degrees (scripts/bench_track.py)
            return {"R": r["R"].tolist(), "C": r["C"].tolist(), "fov": None, "K": [float(v) for v in K], "inliers": r["inliers"], "matches": len(obs),
                    "sp": round(float(np.hypot(r["sp"], 0.02)), 4), "st": round(float(np.hypot(r["st"], np.radians(0.25))), 5), "views": tried, "joint": r["n"]}
        why = self._refuse(best, len(obs), w, h, up)
        if why:
            return {"error": why, "matches": len(obs), "inliers": best["inliers"] if best else 0}
        return {"R": best["R"].tolist(), "C": best["C"].tolist(), "fov": bf, "K": [float(v) for v in best["K"]], "inliers": best["inliers"], "rms": round(best["rms"], 2),
                "matches": len(obs), "sp": round(best["sp"], 4), "st": round(best["st"], 5), "views": tried}

    @staticmethod
    def _refuse(best, matches, w, h, up):
        """Why a solution from one picture is not good enough, or None."""
        if not best or best["inliers"] < MIN_INL or best["inliers"] < 0.25 * matches:
            return "no consistent pose"
        span = np.ptp(best["x"], axis=0) / np.array([w, h])
        if span.max() < 0.25 or best["sp"] > 0.30:
            return "matches too close together for a sure position"
        if up is not None and float(best["R"][:, 2] @ np.asarray(up)) < np.cos(np.radians(4)):
            return "solution does not agree with gravity"
        return None

    # ------------------------------------------------------------------ disk (plain arrays, nothing executable)
    def clear(self):
        with self.lock:
            self._empty()
        self.phones.clear()
        if self.root:
            for name in ("room.npz", "map.npz", "frames.npz"):
                try:
                    os.remove(os.path.join(self.root, name))
                except OSError:
                    pass

    def save(self):
        if not self.root:
            return
        with self.lock:
            F, pairs = self.frames, self.pairs
            meta = {"kind": self.kind, "built_at": self.built_at, "frames": [{"K": f["K"], "R": f["R"].tolist(), "C": f["C"].tolist(), "R0": f.get("R0", f["R"]).tolist(), "C0": f.get("C0", f["C"]).tolist(), "size": f["size"], "n": len(f["kp"]),
                                                                                  "own": [f["own"][0], f["own"][1].tolist(), f["own"][2].tolist()] if f.get("own") else None} for f in F],
                    "pairs": [[int(i), int(j), len(a)] for i, j, a, _ in pairs], "npid": len(self.pid)}
            cat = lambda L, shape, dt: np.concatenate(L) if L else np.zeros(shape, dt)
            tmp = os.path.join(self.root, "room.tmp.npz")
            np.savez(tmp, meta=np.array(json.dumps(meta)), points=self.points, pid=cat(self.pid, 0, np.int32), kp=cat([f["kp"] for f in F], (0, 2), np.float32),
                     desc=cat([f["desc"].cpu().numpy() for f in F], (0, 128), np.float16), a=cat([p[2] for p in pairs], 0, int), b=cat([p[3] for p in pairs], 0, int))
        os.replace(tmp, os.path.join(self.root, "room.npz"))

    def load(self):
        try:
            z = np.load(os.path.join(self.root, "room.npz"), allow_pickle=False)
            meta = json.loads(str(z["meta"]))
            if meta["kind"] != self.kind:
                return
            off = np.cumsum([0] + [f["n"] for f in meta["frames"]])
            kp, desc = z["kp"], z["desc"]
            self.frames = [{"K": tuple(f["K"]), "R": np.array(f["R"]), "C": np.array(f["C"]), "R0": np.array(f["R0"]), "C0": np.array(f["C0"]), "size": tuple(f["size"]), "kp": kp[off[i]:off[i + 1]],
                            "own": (f["own"][0], np.array(f["own"][1]), np.array(f["own"][2])) if f.get("own") else None,
                            "desc": self.torch.from_numpy(desc[off[i]:off[i + 1]]).to(self.dev)} for i, f in enumerate(meta["frames"])]
            po, a, b = np.cumsum([0] + [p[2] for p in meta["pairs"]]), z["a"], z["b"]
            self.pairs = [(p[0], p[1], a[po[k]:po[k + 1]], b[po[k]:po[k + 1]]) for k, p in enumerate(meta["pairs"])]
            self.points, pid = z["points"], z["pid"]
            self.pid = [pid[off[i]:off[i + 1]] for i in range(meta["npid"])]
            self.built_at = float(meta["built_at"])
        except (OSError, KeyError, ValueError):
            pass
