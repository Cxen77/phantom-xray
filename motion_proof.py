"""Did the phone really move, or did ARCore only think so?

ARCore sometimes reports a walk while the phone only turns on the spot (blank walls, fast turns). The phone cannot tell,
but the pictures can: a camera that only turned sees every background point move exactly as the turn predicts, near or
far. Any real movement shifts near points on top of that.

For each phone we keep a reference picture (up to ~1.5 s old), follow background points from it into the current picture
and compare them with two predictions:
  still : the phone turned but did not move
  moved : the phone turned and moved as ARCore says (points assumed 6 m away, which makes the shift look SMALL)
Only if the claimed move should have been clearly visible, and the points agree with `still`, is it called false. Then the
claimed movement itself is the drift, and the phone subtracts exactly that vector. Real movement is never touched.

Poses are ARCore's own: R is camera <- AR frame (image x right, y down, z forward), C the camera centre in metres.
"""
import cv2
import numpy as np

WIDTH = 320              # pictures are compared at this width
FAR = 6.0                # metres: assumed distance of the background (further away than usual indoors = careful)
MAX_AGE = 1.5            # seconds between reference and current picture
MIN_POINTS = 24
CLAIM_PX = 4.0           # the claimed move must shift the points by at least this (pixels of a 640 px wide picture)
STILL_PX = 1.8           # and the points must follow the pure turn this closely


def parse_raw(pose, W, H):
    """(K 3x3 for a W x H picture, R, C, epoch) from the pose the phone sent along, or None."""
    raw = pose.get("raw") if isinstance(pose, dict) else None
    if not isinstance(raw, dict):
        return None
    try:
        k = [float(v) for v in pose["K"]]
        R = np.array([float(v) for v in raw["R"]], np.float64).reshape(3, 3)
        C = np.array([float(v) for v in raw["C"]], np.float64).reshape(3)
        epoch = int(raw.get("epoch", 0))
    except (KeyError, TypeError, ValueError):
        return None
    if len(k) != 6 or min(k[0], k[1], k[4], k[5]) <= 1 or not (np.isfinite(k).all() and np.isfinite(R).all() and np.isfinite(C).all()):
        return None
    sx, sy = W / k[4], H / k[5]
    return np.array([[k[0] * sx, 0, k[2] * sx], [0, k[1] * sy, k[3] * sy], [0, 0, 1]]), R, C, epoch


class MotionProof:
    def __init__(self):
        self.ref = None
        self.count = 0

    def _set_ref(self, gray, K, R, C, epoch, boxes, now):
        h, w = gray.shape
        mask = np.full((h, w), 255, np.uint8)
        for x, y, bw, bh in boxes:                                       # people move by themselves
            x0, y0 = max(0, int(x - 0.12 * bw)), max(0, int(y - 0.12 * bh))
            mask[y0:max(0, int(y + 1.12 * bh)), x0:max(0, int(x + 1.12 * bw))] = 0
        pts = cv2.goodFeaturesToTrack(gray, maxCorners=160, qualityLevel=0.015, minDistance=9, mask=mask)
        self.ref = None if pts is None or len(pts) < MIN_POINTS else {"g": gray, "K": K, "R": R, "C": C, "e": epoch, "t": now, "p": pts}

    def step(self, img, boxes, pose, now):
        """img: BGR or gray picture; boxes: people [x, y, w, h] in its pixels. Returns {v: [x, y, z] false movement in the AR
        frame (metres), epoch, px} when the claimed movement is proven false, else None."""
        H, W = img.shape[:2]
        parsed = parse_raw(pose, W, H) if pose else None
        if parsed is None:
            self.ref = None
            return None
        Kf, R, C, epoch = parsed
        s = WIDTH / W
        g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, (WIDTH, max(32, int(round(H * s)))), interpolation=cv2.INTER_AREA)
        K = np.diag([s, g.shape[0] / H, 1.0]) @ Kf
        boxes = [[v * s for v in b] for b in boxes]
        r = self.ref
        if r is None or r["e"] != epoch or now - r["t"] > MAX_AGE or r["g"].shape != g.shape:
            self._set_ref(g, K, R, C, epoch, boxes, now)
            return None
        claim = C - r["C"]
        turn = np.degrees(np.arccos(np.clip((np.trace(R @ r["R"].T) - 1) / 2, -1, 1)))
        if turn > 28:                                                    # too little of the old picture is left
            self._set_ref(g, K, R, C, epoch, boxes, now)
            return None
        # where the points would be in the two cases
        p0 = r["p"].reshape(-1, 2).astype(np.float64)
        ray = (np.linalg.inv(r["K"]) @ np.hstack([p0, np.ones((len(p0), 1))]).T)
        dirs = R @ r["R"].T @ ray
        q = (K @ dirs).T
        still = q[:, :2] / np.where(np.abs(q[:, 2:3]) < 1e-6, 1e-6, q[:, 2:3])
        q2 = (K @ (R @ (r["R"].T @ (ray * FAR) + (r["C"] - C)[:, None]))).T
        moved = q2[:, :2] / np.where(np.abs(q2[:, 2:3]) < 1e-6, 1e-6, q2[:, 2:3])
        u = 640.0 / WIDTH
        inside = (q[:, 2] > 0) & (still[:, 0] > 4) & (still[:, 0] < g.shape[1] - 4) & (still[:, 1] > 4) & (still[:, 1] < g.shape[0] - 4)
        if inside.sum() < MIN_POINTS:
            self._set_ref(g, K, R, C, epoch, boxes, now)
            return None
        shift = float(np.median(np.linalg.norm(moved[inside] - still[inside], axis=1))) * u
        if shift < CLAIM_PX:                                             # the claim is too small to test yet: wait for more
            return None
        a, b = p0[inside].astype(np.float32).reshape(-1, 1, 2), still[inside].astype(np.float32).reshape(-1, 1, 2)
        kw = dict(winSize=(21, 21), maxLevel=3)
        fwd, ok1, _ = cv2.calcOpticalFlowPyrLK(r["g"], g, a, b.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **kw)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(g, r["g"], fwd, a.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **kw)
        good = (ok1.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm((back - a).reshape(-1, 2), axis=1) < 1.0)
        out = None
        if good.sum() >= MIN_POINTS and good.sum() >= 0.45 * inside.sum():
            f = fwd.reshape(-1, 2)[good]
            spread = np.ptp(f[:, 0]) > 0.35 * g.shape[1] or np.ptp(f[:, 1]) > 0.35 * g.shape[0]
            e = np.linalg.norm(f - still[inside][good], axis=1) * u
            # the median AND the upper quarter must fit: a few near points that shift are proof of real movement
            if spread and np.median(e) < min(STILL_PX, 0.4 * shift) and np.percentile(e, 75) < min(1.5 * STILL_PX, 0.6 * shift):
                self.count += 1
                out = {"v": [round(float(v), 4) for v in claim], "epoch": epoch, "px": round(shift, 1)}
        self._set_ref(g, K, R, C, epoch, boxes, now)
        return out
