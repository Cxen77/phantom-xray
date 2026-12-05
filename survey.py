"""EYE survey map + relocalisation (plan Phase 2.1-2.2).

Survey: an AR phone that is already on the shared map walks through the building and uploads key images with
their camera poses (world metres). For every pair of nearby key images the same wall features are matched and
triangulated, which gives a cloud of 3D points, each with a feature descriptor.

Relocalisation: any camera (phone, fixed camera, a phone behind a wall) sends one picture. Its features are
matched against the map and the camera's position, direction and lens angle are solved (PnP + RANSAC). No
marker, no shared view of a person, no other camera needed.

Features are SIFT (in OpenCV, no download, runs on the CPU). On the GPU laptop a learned matcher
(SuperPoint + LightGlue, MASt3R) can replace `_features` / `_match` later for plain, low-texture walls.

Camera convention (same as the browser code): x_cam = R @ X_world + t, image x right, y down, z forward;
world z up. K = (fx, fy, cx, cy) in pixels of the image that was sent.
"""
import json
import os
import threading
import time

import cv2
import numpy as np

MIN_BASELINE = 0.12        # metres between two key images before their matches are triangulated
MIN_PARALLAX_DEG = 1.5
MAX_REPROJ_PX = 2.5
RATIO = 0.75               # Lowe's ratio test
RELOC_MIN_INLIERS = 30
RELOC_FOVS = list(range(50, 106, 5))   # lens angles tried (long image side) when the camera's lens is unknown
# Feature type. "sift" (default, CPU, no download) works on walls with some texture. For plain painted walls try:
#   EYE_SURVEY_SIFT_CONTRAST=0.01   (SIFT keeps weaker corners; default 0.04)
#   EYE_SURVEY_FEATURES=disk        (learned DISK features via kornia on the GPU: pip install kornia; weights download once)
# A map is tied to the feature type it was built with: changing the type means a new survey walk.
FEATURES = os.environ.get("EYE_SURVEY_FEATURES", "sift").lower()
SIFT_CONTRAST = float(os.environ.get("EYE_SURVEY_SIFT_CONTRAST", "0.04"))
NFEATURES = int(os.environ.get("EYE_SURVEY_NFEATURES", "2000"))
NEIGHBOURS = 5             # each key image is triangulated with this many nearby earlier ones (keeps long surveys fast)


def kmat(K):
    fx, fy, cx, cy = K
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)


def k_from_fov(w, h, fov_deg):
    f = (max(w, h) / 2.0) / np.tan(np.radians(fov_deg) / 2.0)
    return (f, f, w / 2.0, h / 2.0)


def to_gray(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


class SurveyMap:
    def __init__(self, root=None, nfeatures=NFEATURES, features=None):
        self.root = root
        self.lock = threading.Lock()
        self.kind = (features or FEATURES).lower()
        self.nfeatures = nfeatures
        self.sift = cv2.SIFT_create(nfeatures=nfeatures, contrastThreshold=SIFT_CONTRAST) if self.kind == "sift" else None
        self.disk = None
        if self.kind == "disk":
            import kornia.feature as KF   # noqa: F401  (fail early and clearly if kornia is missing)
            import torch
            self.torch = torch
            self.dev = "cuda" if torch.cuda.is_available() else "cpu"
            self.disk = KF.DISK.from_pretrained("depth").to(self.dev).eval()
        elif self.kind != "sift":
            raise ValueError(f"unknown EYE_SURVEY_FEATURES={self.kind} (use sift or disk)")
        self.frames = []          # [{K, R, C, kp (N,2), desc (N,128)}]
        self.points = np.zeros((0, 3), np.float32)
        self.desc = np.zeros((0, 128), np.float32)
        self.built_at = 0.0
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.index = None         # search index over the map's descriptors (built once per map)
        self.pair_pts = []        # [(points, descriptors)] triangulated as key images arrive
        if root:
            os.makedirs(root, exist_ok=True)
            self.load()

    # ------------------------------------------------------------------ features
    def _features(self, img):
        if self.disk is not None:
            t = self.torch
            rgb = img[:, :, ::-1] if img.ndim == 3 else np.repeat(img[:, :, None], 3, 2)
            x = t.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div(255.0)[None].to(self.dev)
            with t.no_grad():
                f = self.disk(x, n=self.nfeatures, pad_if_not_divisible=True)[0]
            kp, desc = f.keypoints.cpu().numpy().astype(np.float32), f.descriptors.cpu().numpy().astype(np.float32)
            if len(kp) < 8:
                return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
            return kp, desc
        kps, desc = self.sift.detectAndCompute(to_gray(img), None)
        if desc is None or len(kps) < 8:
            return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
        return np.array([k.pt for k in kps], np.float32), desc.astype(np.float32)

    def _match(self, d1, d2, ratio=RATIO):
        if len(d1) < 2 or len(d2) < 2:
            return []
        out = []
        for m in self.matcher.knnMatch(d1, d2, k=2):
            if len(m) == 2 and m[0].distance < ratio * m[1].distance:
                out.append((m[0].queryIdx, m[0].trainIdx))
        return out

    def _index(self):
        """Approximate nearest-neighbour index (KD-trees) over the map: much faster than comparing with every point."""
        if self.index is None and len(self.desc):
            fl = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=96))
            fl.add([self.desc])
            fl.train()
            self.index = fl
        return self.index

    def _match_map(self, desc, ratio=RATIO):
        fl = self._index()
        if fl is None or len(desc) < 2:
            return []
        out = []
        for m in fl.knnMatch(desc, k=2):
            if len(m) == 2 and m[0].distance < ratio * m[1].distance:
                out.append((m[0].queryIdx, m[0].trainIdx))
        return out

    # ------------------------------------------------------------------ survey
    def _neighbours(self, f, frames):
        """Earlier key images worth pairing with f: far enough apart to triangulate, close enough to share a view."""
        cand = []
        for g in frames:
            d = float(np.linalg.norm(g["C"] - f["C"]))
            look = float(g["R"][2] @ f["R"][2])
            if d >= MIN_BASELINE and d < 4.0 and look > 0.35:
                cand.append((d * (2.0 - look), g))
        cand.sort(key=lambda c: c[0])
        return [g for _, g in cand[:NEIGHBOURS]]

    def add_frame(self, img, K, R, C):
        """Store one key image with its world pose and triangulate it with its nearest earlier key images.
        Returns {features, points} (points added by this image)."""
        kp, desc = self._features(img)
        f = {"K": tuple(float(v) for v in K), "R": np.asarray(R, np.float64).reshape(3, 3),
             "C": np.asarray(C, np.float64).reshape(3), "kp": kp, "desc": desc}
        with self.lock:
            prev = list(self.frames)
        added = 0
        for g in self._neighbours(f, prev):
            r = self._pair_points(g, f)
            if r is not None:
                with self.lock:
                    self.pair_pts.append(r)
                added += len(r[0])
        with self.lock:
            self.frames.append(f)
        return {"features": int(len(kp)), "points": added}

    def clear(self):
        with self.lock:
            self.frames = []
            self.pair_pts = []
            self.points = np.zeros((0, 3), np.float32)
            self.desc = np.zeros((0, 128), np.float32)
            self.built_at = 0.0
            self.index = None
        if self.root:
            for name in ("map.npz", "frames.npz"):
                try:
                    os.remove(os.path.join(self.root, name))
                except OSError:
                    pass

    @staticmethod
    def _proj(K, R, C):
        t = -R @ C
        return kmat(K) @ np.hstack([R, t[:, None]])

    def _pair_points(self, a, b):
        """Triangulate the matches between key images a and b (both poses known)."""
        if np.linalg.norm(a["C"] - b["C"]) < MIN_BASELINE:
            return None
        if float(a["R"][2] @ b["R"][2]) < 0.2:          # looking in very different directions: nothing shared
            return None
        m = self._match(a["desc"], b["desc"])
        if len(m) < 12:
            return None
        ia, ib = np.array([p[0] for p in m]), np.array([p[1] for p in m])
        xa, xb = a["kp"][ia].astype(np.float64), b["kp"][ib].astype(np.float64)
        Pa, Pb = self._proj(a["K"], a["R"], a["C"]), self._proj(b["K"], b["R"], b["C"])
        X = cv2.triangulatePoints(Pa, Pb, xa.T, xb.T)
        X = (X[:3] / X[3]).T
        keep = np.ones(len(X), bool)
        for P, x, f in ((Pa, xa, a), (Pb, xb, b)):
            Xh = np.hstack([X, np.ones((len(X), 1))])
            q = (P @ Xh.T).T
            depth = (f["R"] @ (X - f["C"]).T)[2]
            err = np.linalg.norm(q[:, :2] / q[:, 2:3] - x, axis=1)
            keep &= (depth > 0.2) & (depth < 40) & (err < MAX_REPROJ_PX)
        ra, rb = X - a["C"], X - b["C"]
        cosang = np.sum(ra * rb, 1) / (np.linalg.norm(ra, axis=1) * np.linalg.norm(rb, axis=1) + 1e-9)
        keep &= cosang < np.cos(np.radians(MIN_PARALLAX_DEG))
        if keep.sum() < 6:
            return None
        desc = (a["desc"][ia[keep]] + b["desc"][ib[keep]]) / 2.0
        return X[keep].astype(np.float32), desc.astype(np.float32)

    def build(self):
        """Collect the triangulated points into the map used for relocalisation. Returns a summary."""
        t0 = time.time()
        with self.lock:
            frames, cached = list(self.frames), list(self.pair_pts)
        if not cached and len(frames) > 1:                    # key images loaded from disk: triangulate them again
            for i, f in enumerate(frames):
                for g in self._neighbours(f, frames[:i]):
                    r = self._pair_points(g, f)
                    if r is not None:
                        cached.append(r)
            with self.lock:
                self.pair_pts = list(cached)
        pts, descs = [p for p, _ in cached], [d for _, d in cached]
        pairs = len(cached)
        P = np.vstack(pts) if pts else np.zeros((0, 3), np.float32)
        D = np.vstack(descs) if descs else np.zeros((0, 128), np.float32)
        if len(P) > 60000:                                   # keep the map small enough to match quickly
            sel = np.random.default_rng(0).choice(len(P), 60000, replace=False)
            P, D = P[sel], D[sel]
        with self.lock:
            self.points, self.desc, self.built_at, self.index = P, D, time.time(), None
        self.save()
        return {"frames": len(frames), "pairs": pairs, "points": int(len(P)), "secs": round(time.time() - t0, 2)}

    # ------------------------------------------------------------------ relocalisation
    def _pnp(self, X, x, K):
        if len(X) < 6:
            return None
        ok, rvec, tvec, inl = cv2.solvePnPRansac(X.astype(np.float64), x.astype(np.float64), kmat(K), None,
                                                 iterationsCount=300, reprojectionError=4.0, confidence=0.999,
                                                 flags=cv2.SOLVEPNP_SQPNP)
        if not ok or inl is None or len(inl) < 6:
            return None
        inl = inl.ravel()
        rvec, tvec = cv2.solvePnPRefineLM(X[inl].astype(np.float64), x[inl].astype(np.float64), kmat(K), None, rvec, tvec)
        q, _ = cv2.projectPoints(X[inl].astype(np.float64), rvec, tvec, kmat(K), None)
        rms = float(np.sqrt(np.mean(np.sum((q.reshape(-1, 2) - x[inl]) ** 2, 1))))
        R, _ = cv2.Rodrigues(rvec)
        return {"R": R, "t": tvec.ravel(), "inliers": int(len(inl)), "rms": rms}

    def relocalize(self, img, K=None, fov=None):
        """Camera pose of `img` in the world. K known (AR phones) or unknown (lens angle searched).
        Returns {R (cam<-world), C, fov, K, inliers, rms, matches} or {error}."""
        with self.lock:
            P, D = self.points, self.desc
        if len(P) < 50:
            return {"error": "no survey map yet"}
        h, w = img.shape[:2]
        kp, desc = self._features(img)
        with self.lock:
            m = self._match_map(desc)
        if len(m) < RELOC_MIN_INLIERS:
            return {"error": f"too few matches with the map ({len(m)})", "matches": len(m)}
        x = kp[np.array([a for a, _ in m])]
        X = P[np.array([b for _, b in m])]
        best = None
        if K is not None:
            cands = [(None, tuple(K))]
        else:
            fovs = [fov] if fov else RELOC_FOVS
            cands = [(f, k_from_fov(w, h, f)) for f in fovs]
        if len(cands) > 1:                                   # quick pass to rank lens angles, full pass on the best 3
            score = []
            for f, Kc in cands:
                r = self._pnp(X, x, Kc)
                if r:
                    score.append((r["inliers"], -r["rms"], f, Kc))
            cands = [(f, Kc) for _, _, f, Kc in sorted(score, key=lambda v: (v[0], v[1]), reverse=True)[:3]]
        for f, Kc in cands:
            r = self._pnp(X, x, Kc)
            if r and (best is None or r["inliers"] > best["inliers"] or (r["inliers"] == best["inliers"] and r["rms"] < best["rms"])):
                best = dict(r, fov=f, K=Kc)
        if best and K is None and not fov:                    # refine the lens angle around the best guess
            for f in np.arange(best["fov"] - 4, best["fov"] + 4.01, 1.0):
                Kc = k_from_fov(w, h, float(f))
                r = self._pnp(X, x, Kc)
                if r and (r["inliers"] > best["inliers"] * 1.02 or (r["inliers"] >= best["inliers"] and r["rms"] < best["rms"])):
                    best = dict(r, fov=float(f), K=Kc)
        if not best or best["inliers"] < RELOC_MIN_INLIERS or best["inliers"] < 0.15 * len(m):
            return {"error": "no consistent pose", "matches": len(m), "inliers": best["inliers"] if best else 0}
        R = best["R"]
        C = -R.T @ best["t"]
        return {"R": R.tolist(), "C": C.tolist(), "fov": best["fov"], "K": list(best["K"]), "inliers": best["inliers"],
                "rms": round(best["rms"], 2), "matches": len(m)}

    # ------------------------------------------------------------------ disk
    def status(self):
        with self.lock:
            return {"frames": len(self.frames), "points": int(len(self.points)), "built": self.built_at > 0,
                    "built_at": self.built_at}

    def save(self):
        if not self.root:
            return
        with self.lock:
            if self.kind == "sift":
                u8 = lambda d: np.clip(np.rint(d), 0, 255).astype(np.uint8)   # SIFT values fit in a byte
            else:
                u8 = lambda d: d.astype(np.float16)                          # learned features: small floats
            np.savez(os.path.join(self.root, "map.npz"), points=self.points, desc=u8(self.desc), built_at=np.array([self.built_at]),
                     kind=np.array([self.kind]))
            meta = [{"K": f["K"], "R": f["R"].tolist(), "C": f["C"].tolist(), "n": int(len(f["kp"]))} for f in self.frames]
            kp = [f["kp"] for f in self.frames]
            dd = [u8(f["desc"]) for f in self.frames]
        np.savez(os.path.join(self.root, "frames.npz"), meta=json.dumps(meta),
                 kp=np.array(kp + [None], dtype=object)[:-1], desc=np.array(dd + [None], dtype=object)[:-1])

    def load(self):
        try:
            z = np.load(os.path.join(self.root, "map.npz"))
            kind = str(z["kind"][0]) if "kind" in z.files else "sift"
            if kind != self.kind:
                print(f"Survey map was built with {kind} features but EYE_SURVEY_FEATURES={self.kind}: ignoring it. Walk the survey again "
                      f"(or set EYE_SURVEY_FEATURES={kind}).", flush=True)
                return
            self.points, self.desc, self.built_at = z["points"], z["desc"].astype(np.float32), float(z["built_at"][0])
            self.index = None
        except (OSError, KeyError, ValueError):
            pass
        try:
            z = np.load(os.path.join(self.root, "frames.npz"), allow_pickle=True)
            meta = json.loads(str(z["meta"]))
            self.frames = [{"K": tuple(m["K"]), "R": np.array(m["R"]), "C": np.array(m["C"]), "kp": k, "desc": d.astype(np.float32)}
                           for m, k, d in zip(meta, z["kp"], z["desc"])]
        except (OSError, KeyError, ValueError):
            pass
