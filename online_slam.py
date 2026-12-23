"""Online single-phone RGB-D visual loop closure (no GPS, no markers, no pre-survey).

Extracts static background SIFT features (masking out people boxes), lifts them into 3D world
coordinates using Depth Anything V2 metric depth + the synchronized ARCore pose (K, R, C), and
solves SQPnP-RANSAC when the phone looks back toward a previously visited part of the room so
accumulated ARCore yaw, XY, and height drift are corrected smoothly on the live map.

Camera convention matches geom.js / survey.py:
  x_cam = R @ (X_world - C), image x right, y down, z forward; world z up.
"""
import math
import time

import cv2
import numpy as np


def _wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _to_gray(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _parse_pose(pose, W, H):
    if not isinstance(pose, dict):
        return None
    K_raw = pose.get("K")
    R_raw = pose.get("R")
    C_raw = pose.get("C")
    if not (isinstance(K_raw, (list, tuple)) and isinstance(R_raw, (list, tuple)) and isinstance(C_raw, (list, tuple))):
        return None
    if len(K_raw) not in (4, 6) or len(R_raw) != 9 or len(C_raw) != 3:
        return None
    try:
        vals_k = [float(v) for v in K_raw]
        R = np.array([float(v) for v in R_raw], dtype=np.float64).reshape(3, 3)
        C = np.array([float(v) for v in C_raw], dtype=np.float64)
        turn_rate = float(pose.get("turnRate", 0.0) or 0.0)
    except (TypeError, ValueError):
        return None
    if not (np.all(np.isfinite(vals_k)) and np.all(np.isfinite(R)) and np.all(np.isfinite(C)) and math.isfinite(turn_rate)):
        return None
    fx, fy, cx, cy = vals_k[:4]
    if len(vals_k) == 6 and vals_k[4] > 1.0 and vals_k[5] > 1.0:
        sx, sy = W / vals_k[4], H / vals_k[5]
        fx, cx = fx * sx, cx * sx
        fy, cy = fy * sy, cy * sy
    if fx < 10.0 or fy < 10.0:
        return None
    K_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    return K_mat, (fx, fy, cx, cy), R, C, abs(turn_rate)


def _unproject_clean(uv, K_tuple, R, C, depth_map, W, H, max_pts=380):
    """Unproject 2D pixels using metric depth while rejecting extreme depth discontinuities."""
    fx, fy, cx, cy = K_tuple
    dh, dw = depth_map.shape[:2]
    if dh < 4 or dw < 4:
        return np.zeros((0, 3), dtype=np.float64), np.zeros(len(uv), dtype=bool)
    sx, sy = dw / float(W), dh / float(H)
    pts3 = np.zeros((len(uv), 3), dtype=np.float64)
    keep = np.zeros(len(uv), dtype=bool)
    Rt = R.T
    for idx, (u, v) in enumerate(uv):
        dx = int(round(u * sx))
        dy = int(round(v * sy))
        if dx < 1 or dx >= dw - 1 or dy < 1 or dy >= dh - 1:
            continue
        patch = depth_map[dy - 1 : dy + 2, dx - 1 : dx + 2]
        z = float(depth_map[dy, dx])
        if not (0.55 <= z <= 7.0) or not np.all(np.isfinite(patch)):
            continue
        if abs(z - float(np.median(patch))) > 0.28 or float(np.max(patch) - np.min(patch)) > 0.65:
            continue
        xc = np.array([(u - cx) * z / fx, (v - cy) * z / fy, z], dtype=np.float64)
        pts3[idx] = C + (Rt @ xc)
        keep[idx] = True
    if int(keep.sum()) > max_pts:
        idxs = np.flatnonzero(keep)
        keep[idxs[max_pts:]] = False
    return pts3[keep], keep


class OnlineAnchor:
    """Per-camera online visual-inertial loop closure anchored against early metric RGB-D SIFT keyframes."""

    def __init__(self, max_kf=24, min_age_s=2.0, kf_move_m=0.45, kf_rot_deg=18.0,
                 min_inliers=14, max_kfs_cand=4, cooldown_s=1.3, sift_features=600, check_every_s=0.14):
        self.max_kf = max_kf
        self.min_age_s = min_age_s
        self.kf_move_m = kf_move_m
        self.kf_rot_cos = math.cos(math.radians(kf_rot_deg))
        self.min_inliers = min_inliers
        self.max_kfs_cand = max_kfs_cand
        self.cooldown_s = cooldown_s
        self.check_every_s = check_every_s
        self.sift = cv2.SIFT_create(nfeatures=sift_features, contrastThreshold=0.022, edgeThreshold=12)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.keyframes = []
        self.pending = None
        self.last_fix_t = 0.0
        self.last_kf_t = 0.0
        self.last_check_t = 0.0
        self.last_depth_req_t = 0.0
        self.last_inliers = 0
        self.fixes = 0
        self._next_id = 1

    def status(self):
        return {"kfs": len(self.keyframes), "last_inliers": self.last_inliers, "fixes": self.fixes}

    def wants_depth(self, pose, now):
        """Request metric depth periodically for static RGB-D keyframes even when 0 people are visible."""
        if not pose:
            return False
        turn = abs(float(pose.get("turnRate", 0.0) or 0.0))
        if turn >= 18.0:
            return False
        if not self.keyframes:
            return True
        return len(self.keyframes) < self.max_kf and (now - self.last_depth_req_t) >= 1.05

    def _extract_bg_sift(self, img, people, W, H):
        gray = _to_gray(img)
        scale = 1.0
        if max(W, H) > 480:
            scale = 480.0 / float(max(W, H))
            sw, sh = max(32, int(round(W * scale))), max(32, int(round(H * scale)))
            gray = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            sw, sh = W, H
        mask = np.zeros((sh, sw), dtype=np.uint8)
        mx, my = max(4, int(sw * 0.03)), max(4, int(sh * 0.03))
        mask[my : sh - my, mx : sw - mx] = 255
        for p in people or ():
            bx, by, bw, bh = p["bbox"]
            x0 = max(0, int(bx * scale) - 10)
            y0 = max(0, int(by * scale) - 10)
            x1 = min(sw, int((bx + bw) * scale) + 10)
            y1 = min(sh, int((by + bh) * scale) + 10)
            if x1 > x0 and y1 > y0:
                mask[y0:y1, x0:x1] = 0
        kps, desc = self.sift.detectAndCompute(gray, mask)
        if desc is None or len(kps) < 16:
            return None, None
        order = np.argsort([-kp.response for kp in kps])
        uv = np.array([[kps[i].pt[0] / scale, kps[i].pt[1] / scale] for i in order], dtype=np.float64)
        return uv, desc[order].astype(np.float32)

    def _should_add_kf(self, R, C, now):
        if not self.keyframes:
            return True
        if len(self.keyframes) >= self.max_kf or (now - self.last_kf_t) < 0.9:
            return False
        fwd = R[2]
        for kf in self.keyframes:
            dist = float(np.linalg.norm(C - kf["C"]))
            ang_cos = float(np.dot(fwd, kf["fwd"]))
            if dist < self.kf_move_m and ang_cos > self.kf_rot_cos:
                return False
        return True

    def _relocalize(self, uv, desc, K_mat, R, C, W, H, now):
        fwd = R[2]
        cands = []
        for kf in self.keyframes:
            if (now - kf["t"]) < self.min_age_s:
                continue
            ov = float(np.dot(fwd, kf["fwd"]))
            dist = float(np.linalg.norm(C - kf["C"]))
            if ov < 0.22 or dist > 9.0:
                continue
            seniority = 0.18 if kf["id"] <= 4 else 0.0
            cands.append((ov - 0.06 * dist + seniority, kf))
        if not cands:
            return None, False
        cands.sort(key=lambda item: item[0], reverse=True)
        best_by_q = {}
        for _, kf in cands[: self.max_kfs_cand]:
            if len(kf["desc"]) < 8:
                continue
            knn = self.matcher.knnMatch(desc, kf["desc"], k=2)
            used_t = {}
            for pair in knn:
                if len(pair) < 2:
                    continue
                m, n = pair
                if m.distance >= 0.78 * n.distance:
                    continue
                prev_t = used_t.get(m.trainIdx)
                if prev_t is not None and m.distance >= prev_t:
                    continue
                used_t[m.trainIdx] = m.distance
                prev_q = best_by_q.get(m.queryIdx)
                if prev_q is None or m.distance < prev_q[0]:
                    best_by_q[m.queryIdx] = (m.distance, uv[m.queryIdx], kf["pts3d"][m.trainIdx])
        if len(best_by_q) < self.min_inliers:
            self.last_inliers = len(best_by_q)
            return None, False
        vals = sorted(best_by_q.values(), key=lambda v: v[0])
        x2d = np.array([v[1] for v in vals], dtype=np.float64)
        X3d = np.array([v[2] for v in vals], dtype=np.float64)
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            X3d, x2d, K_mat, None,
            iterationsCount=300, reprojectionError=3.2, confidence=0.995, flags=cv2.SOLVEPNP_SQPNP,
        )
        self.last_inliers = int(len(inl)) if (ok and inl is not None) else 0
        if not ok or inl is None or len(inl) < self.min_inliers:
            return None, False
        inl = inl.ravel()
        inl_pts = x2d[inl]
        # Require spatial coverage so a tiny isolated poster doesn't drive global pose
        if float(np.ptp(inl_pts[:, 0])) < W * 0.14 and float(np.ptp(inl_pts[:, 1])) < H * 0.14:
            return None, False
        try:
            rvec, tvec = cv2.solvePnPRefineLM(X3d[inl], inl_pts, K_mat, None, rvec, tvec)
        except cv2.error:
            pass
        R_true, _ = cv2.Rodrigues(rvec)
        if np.linalg.det(R_true) <= 0:
            return None, False
        C_true = (-R_true.T @ tvec.reshape(3))
        if not np.all(np.isfinite(C_true)):
            return None, False
        dz_full = float(C_true[2] - C[2])
        dxy = math.hypot(float(C_true[0] - C[0]), float(C_true[1] - C[1]))
        M = R_true.T @ R
        dtheta = math.atan2(float(M[1, 0] - M[0, 1]), float(M[0, 0] + M[1, 1]))
        dyaw_deg = abs(math.degrees(dtheta))
        if abs(dz_full) > 0.85 or dxy > 5.0 or dyaw_deg > 35.0:
            return None, False
        # Depth here is estimated from single pictures (several percent off), so the further away the old view was taken,
        # the larger a difference must be before it counts as drift rather than as depth error.
        away = min(float(np.linalg.norm(C - kf["C"])) for _, kf in cands[: self.max_kfs_cand])
        if dxy < 0.10 + 0.12 * away and dyaw_deg < 3.0 and abs(dz_full) < 0.12 + 0.05 * away:
            self.pending = None
            return None, False
        yaw_true = math.atan2(float(R_true[2, 1]), float(R_true[2, 0]))
        p = self.pending
        agreed = (
            p is not None
            and (now - p["t"]) <= 2.5
            and math.hypot(float(C_true[0]) - p["cx"], float(C_true[1]) - p["cy"]) <= 0.38
            and abs(_wrap_angle(yaw_true - p["yaw"])) <= math.radians(8.5)
        )
        if not agreed:
            self.pending = {"t": now, "cx": float(C_true[0]), "cy": float(C_true[1]), "yaw": yaw_true}
            return None, True
        if (now - self.last_fix_t) < self.cooldown_s:
            return None, True
        self.pending = None
        self.last_fix_t = now
        self.fixes += 1
        alpha = 0.45
        dth_step = alpha * dtheta
        tx = float(C[0]) + alpha * (float(C_true[0]) - float(C[0]))
        ty = float(C[1]) + alpha * (float(C_true[1]) - float(C[1]))
        cs, sn = math.cos(dth_step), math.sin(dth_step)
        dx_step = tx - (cs * float(C[0]) - sn * float(C[1]))
        dy_step = ty - (sn * float(C[0]) + cs * float(C[1]))
        dz_step = alpha * dz_full
        return {
            "dx": round(dx_step, 4),
            "dy": round(dy_step, 4),
            "dz": round(dz_step, 4),
            "dtheta": round(dth_step, 5),
            "inliers": int(len(inl)),
            "driftM": round(dxy, 3),
            "driftDeg": round(dyaw_deg, 2),
        }, True

    def step(self, img, people, pose, depth_map=None, now=None):
        """Process one camera frame with synchronized pose (and optional metric depth map).

        Returns a gentle rigid correction dict {"dx", "dy", "dz", "dtheta", "inliers", ...} when
        loop closure confirms drift, or None.
        """
        if img is None or not pose:
            return None
        now = float(now if now is not None else time.time())
        if depth_map is not None:
            self.last_depth_req_t = now
        H, W = img.shape[:2]
        parsed = _parse_pose(pose, W, H)
        if parsed is None:
            return None
        K_mat, K_tuple, R, C, turn_rate = parsed
        if turn_rate > 32.0:
            return None
        need_kf = depth_map is not None and turn_rate <= 14.0 and self._should_add_kf(R, C, now)
        due_check = len(self.keyframes) > 0 and (now - self.last_check_t) >= self.check_every_s
        if not need_kf and not due_check:
            return None
        uv, desc = self._extract_bg_sift(img, people, W, H)
        if uv is None:
            return None
        fix, suspect_drift = (None, False)
        if due_check:
            self.last_check_t = now
            fix, suspect_drift = self._relocalize(uv, desc, K_mat, R, C, W, H, now)
        if need_kf and fix is None and not suspect_drift:
            pts3d, keep = _unproject_clean(uv, K_tuple, R, C, depth_map, W, H)
            if int(keep.sum()) >= 30:
                self.keyframes.append({
                    "id": self._next_id,
                    "t": now,
                    "R": R.copy(),
                    "C": C.copy(),
                    "fwd": R[2].copy(),
                    "pts3d": pts3d,
                    "desc": desc[keep].copy(),
                })
                self._next_id += 1
                self.last_kf_t = now
        return fix
