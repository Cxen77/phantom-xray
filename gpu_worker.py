#!/usr/bin/env python3
"""
EYE local GPU compute worker: real YOLO segmentation + pose on CUDA.
Accepts raw JPEG frames on POST /detect and returns exact YOLO body outlines,
bounding boxes, 17 COCO keypoints, and foot anchors in image pixels.
"""
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(ROOT, "data", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

PORT = int(os.environ.get("EYE_GPU_PORT", "8765"))
SEG_WEIGHTS = os.environ.get("EYE_YOLO_SEG", os.path.join(MODEL_DIR, "yolo11s-seg.pt"))
POSE_WEIGHTS = os.environ.get("EYE_YOLO_POSE", os.path.join(MODEL_DIR, "yolo11n-pose.pt"))

USE_CUDA = torch.cuda.is_available()
DEVICE = 0 if USE_CUDA else "cpu"
DEVICE_NAME = torch.cuda.get_device_name(0) if USE_CUDA else "CPU"

INFER_LOCK = threading.Lock()
STATE = {
    "ready": False,
    "error": None,
    "device": DEVICE_NAME,
    "cuda": USE_CUDA,
    "models": [os.path.basename(SEG_WEIGHTS), os.path.basename(POSE_WEIGHTS)],
    "ms_ema": 0.0,
    "frames": 0,
}

SEG_MODEL = None
POSE_MODEL = None


def box_metrics(a, b):
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[0] + a[2], b[0] + b[2])
    y1 = min(a[1] + a[3], b[1] + b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    aa = max(1.0, a[2] * a[3])
    ab = max(1.0, b[2] * b[3])
    xo = max(0.0, x1 - x0) / max(1.0, min(a[2], b[2]))
    return {
        "iou": inter / max(1.0, aa + ab - inter),
        "ioMin": inter / min(aa, ab),
        "xo": xo,
        "aa": aa,
        "ab": ab,
    }


def poly_from_mask_xy(pts, max_verts=56):
    if pts is None or len(pts) < 3:
        return None
    arr = np.asarray(pts, dtype=np.float32)
    perim = float(cv2.arcLength(arr.reshape(-1, 1, 2), True))
    eps = max(1.2, 0.0035 * perim)
    approx = cv2.approxPolyDP(arr.reshape(-1, 1, 2), eps, True).reshape(-1, 2)
    if len(approx) < 6 and len(arr) >= 6:
        approx = arr
    if len(approx) > max_verts:
        idx = np.linspace(0, len(approx) - 1, max_verts, dtype=int)
        approx = approx[idx]
    if len(approx) < 5:
        return None
    return [[round(float(x), 1), round(float(y), 1)] for x, y in approx]


def outline_from_kp_cv(kp, bbox):
    """Fast OpenCV capsule silhouette fallback when pose succeeds without seg mask."""
    bx, by, bw, bh = bbox
    if bw < 4 or bh < 4:
        return None
    ok = lambda i, thr=0.2: kp[i][:2] if kp[i][2] > thr else None
    lsh, rsh = ok(5), ok(6)
    lhip, rhip = ok(11), ok(12)
    face = [ok(i) for i in range(5) if ok(i)]
    if not (lsh or rsh or lhip or rhip) and len(face) < 3:
        return None

    sh_dist = np.hypot(lsh[0] - rsh[0], lsh[1] - rsh[1]) if (lsh and rsh) else 0.0
    unit = max(sh_dist or bw * 0.42, bh * 0.14, 10.0)
    if lsh and not rsh:
        rsh = [min(bx + bw * 0.85, lsh[0] + unit * 0.55), lsh[1]]
    if rsh and not lsh:
        lsh = [max(bx + bw * 0.15, rsh[0] - unit * 0.55), rsh[1]]
    if not lsh and not rsh:
        cx = float(np.mean([p[0] for p in face])) if face else bx + bw / 2
        sy = min(by + bh * 0.35, max(p[1] for p in face) + unit * 0.55) if face else by + bh * 0.25
        lsh, rsh = [cx - unit * 0.48, sy], [cx + unit * 0.48, sy]

    sh_mid = [(lsh[0] + rsh[0]) / 2, (lsh[1] + rsh[1]) / 2]
    sh_half = max(np.hypot(rsh[0] - lsh[0], rsh[1] - lsh[1]) / 2, unit * 0.35)
    if lhip and not rhip:
        rhip = [lhip[0] + sh_half * 1.1, lhip[1]]
    if rhip and not lhip:
        lhip = [rhip[0] - sh_half * 1.1, rhip[1]]
    if not lhip and not rhip:
        hy = min(by + bh * 0.94, sh_mid[1] + max(bh * 0.45, unit * 1.45))
        lhip, rhip = [sh_mid[0] - sh_half * 0.72, hy], [sh_mid[0] + sh_half * 0.72, hy]

    head_r = max(sh_half * 0.52, unit * 0.27)
    head_c = (
        [float(np.mean([p[0] for p in face])), float(np.mean([p[1] for p in face])) - head_r * 0.15]
        if face
        else [sh_mid[0], max(by + head_r, sh_mid[1] - head_r * 1.45)]
    )

    pad_x, pad_y = bw * 0.15 + 6, bh * 0.1 + 6
    rx0, ry0 = bx - pad_x, min(by - pad_y, head_c[1] - head_r - 4)
    rw, rh = bw + pad_x * 2, (by + bh + pad_y) - ry0
    gw, gh = 72, 96
    canvas = np.zeros((gh, gw), dtype=np.uint8)
    to_g = lambda p: (int(round((p[0] - rx0) / max(1e-3, rw) * (gw - 1))), int(round((p[1] - ry0) / max(1e-3, rh) * (gh - 1))))

    scale_px = min((gw - 1) / max(1.0, rw), (gh - 1) / max(1.0, rh))
    r_px = lambda rad: max(2, int(round(rad * scale_px)))

    cv2.circle(canvas, to_g(head_c), r_px(head_r), 255, -1)
    cv2.line(canvas, to_g(head_c), to_g(sh_mid), 255, r_px(head_r * 0.85))
    poly_torso = np.array([to_g(lsh), to_g(rsh), to_g(rhip), to_g(lhip)], dtype=np.int32)
    cv2.fillConvexPoly(canvas, poly_torso, 255)
    cv2.line(canvas, to_g(lsh), to_g(rsh), 255, r_px(sh_half * 0.55))

    for a, b, rad in [
        (5, 7, sh_half * 0.42),
        (7, 9, sh_half * 0.36),
        (6, 8, sh_half * 0.42),
        (8, 10, sh_half * 0.36),
        (11, 13, sh_half * 0.52),
        (13, 15, sh_half * 0.42),
        (12, 14, sh_half * 0.52),
        (14, 16, sh_half * 0.42),
    ]:
        pa, pb = ok(a), ok(b)
        if pa and pb:
            cv2.line(canvas, to_g(pa), to_g(pb), 255, r_px(rad))

    contours, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    if len(largest) < 5:
        return None
    pts_img = np.column_stack([rx0 + largest[:, 0] / (gw - 1) * rw, ry0 + largest[:, 1] / (gh - 1) * rh])
    return poly_from_mask_xy(pts_img, max_verts=48)


def foot_from_kp(kp, bbox, H):
    la, ra = kp[15], kp[16]
    good = [k for k in (la, ra) if k[2] > 0.32]
    if good:
        fx = sum(k[0] for k in good) / len(good)
        fy = sum(k[1] for k in good) / len(good) + bbox[3] * 0.03
        return [round(float(fx), 1), round(float(fy), 1)], False, None, None

    bx, by, bw, bh = bbox
    if by + bh < H * 0.92:
        return None, False, None, None

    ok = lambda i: kp[i] if kp[i][2] > 0.25 else None
    avg = lambda pts: [sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)] if pts else None
    sh = avg([p for p in (ok(5), ok(6)) if p])
    hip = avg([p for p in (ok(11), ok(12)) if p])
    knee = avg([p for p in (ok(13), ok(14)) if p])
    nose = ok(0)
    head_top = nose[1] - (max(10.0, (sh[1] - nose[1]) * 0.65) if sh else bh * 0.12) if nose else by
    est_h = 0.0
    foot_x = bx + bw / 2.0
    if hip:
        foot_x = hip[0]
        if knee and knee[1] > hip[1] + 5:
            est_h = (knee[1] - head_top) / 0.72
        else:
            est_h = (hip[1] - head_top) / 0.47
    elif sh and nose and sh[1] > nose[1] + 4:
        foot_x = sh[0]
        est_h = (sh[1] - head_top) / 0.19
    if not est_h or est_h < bh or est_h > H * 4.5:
        return None, False, None, None
    return [round(float(foot_x), 1), round(float(head_top + est_h), 1)], True, round(float(head_top), 1), round(float(est_h), 1)


def dedupe_people(people):
    people.sort(key=lambda d: d["bbox"][2] * d["bbox"][3], reverse=True)
    kp_count = lambda d: sum(1 for k in (d.get("kp") or []) if k[2] > 0.2)
    kept = []
    for d in people:
        match = None
        for k in kept:
            m = box_metrics(k["bbox"], d["bbox"])
            if m["iou"] > 0.22 or m["ioMin"] > 0.38:
                match = k
                break
            kx, ky, kw, kh = k["bbox"]
            dx, dy, dw, dh = d["bbox"]
            small_head = m["ab"] < m["aa"] * 0.55 and dw < kw * 0.9
            x_mid = dx + dw / 2.0
            inside_x = (kx - kw * 0.1 <= x_mid <= kx + kw * 1.1) or m["xo"] > 0.5
            upper_y = (dy + dh >= ky - dh * 0.35) and (dy <= ky + kh * 0.55)
            if small_head and inside_x and upper_y:
                match = k
                break
        if match is None:
            kept.append(d)
            continue
        match["score"] = max(match["score"], d["score"])
        if not match.get("outline") and d.get("outline"):
            match["outline"] = d["outline"]
        if kp_count(d) > kp_count(match):
            match["kp"] = d["kp"]
            if d.get("foot"):
                match["foot"] = d["foot"]
                match["footEst"] = d.get("footEst", False)
                match["estTop"] = d.get("estTop")
                match["estH"] = d.get("estH")
    return kept


def warmup_and_load():
    global SEG_MODEL, POSE_MODEL
    try:
        print(f"Loading YOLO models on {DEVICE_NAME} (cuda={USE_CUDA})...", flush=True)
        SEG_MODEL = YOLO(SEG_WEIGHTS)
        POSE_MODEL = YOLO(POSE_WEIGHTS)
        dummy = np.zeros((384, 384, 3), dtype=np.uint8)
        with INFER_LOCK:
            SEG_MODEL.predict(dummy, imgsz=512, conf=0.25, classes=[0], retina_masks=True, verbose=False, device=DEVICE)
            POSE_MODEL.predict(dummy, imgsz=512, conf=0.2, verbose=False, device=DEVICE)
        STATE["ready"] = True
        print(f"GPU worker READY on {DEVICE_NAME}!", flush=True)
    except Exception as exc:
        STATE["error"] = str(exc)
        print(f"GPU worker failed to load: {exc}", flush=True)


def run_detect(jpeg_bytes, conf=0.25, show_objects=False, want_outline=True):
    if not STATE["ready"]:
        return {"ready": False, "error": STATE["error"], "device": DEVICE_NAME, "dets": [], "w": 0, "h": 0, "ms": 0}
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return {"ready": True, "device": DEVICE_NAME, "dets": [], "w": 0, "h": 0, "ms": 0}
    H, W = img.shape[:2]
    t0 = time.perf_counter()

    person_conf = max(0.40, conf)
    with INFER_LOCK:
        seg_res = SEG_MODEL.predict(
            img,
            imgsz=512,
            conf=conf if show_objects else person_conf,
            classes=None if show_objects else [0],
            retina_masks=True,
            verbose=False,
            device=DEVICE,
        )[0]
        pose_res = POSE_MODEL.predict(
            img,
            imgsz=512,
            conf=0.35,
            verbose=False,
            device=DEVICE,
        )[0]

    people = []
    others = []

    masks_xy = seg_res.masks.xy if (want_outline and seg_res.masks is not None) else None
    if seg_res.boxes is not None and len(seg_res.boxes) > 0:
        xyxy = seg_res.boxes.xyxy.cpu().numpy()
        confs = seg_res.boxes.conf.cpu().numpy()
        clss = seg_res.boxes.cls.cpu().numpy().astype(int)
        for i in range(len(clss)):
            x1, y1, x2, y2 = xyxy[i]
            bw, bh = float(x2 - x1), float(y2 - y1)
            if bw < 18 or bh < 24:
                continue
            bbox = [round(float(x1), 1), round(float(y1), 1), round(bw, 1), round(bh, 1)]
            cls_name = str(seg_res.names[clss[i]])
            score = float(confs[i])
            if cls_name == "person" and score < person_conf:
                continue
            ol = poly_from_mask_xy(masks_xy[i]) if (masks_xy is not None and i < len(masks_xy)) else None
            if cls_name == "person" and want_outline and ol is None:
                continue  # skip amorphous tiny false positives without a real mask
            det = {
                "bbox": bbox,
                "cls": cls_name,
                "score": round(score, 3),
                "kp": None,
                "outline": ol,
                "foot": None,
                "footEst": False,
                "estTop": None,
                "estH": None,
            }
            if cls_name == "person":
                people.append(det)
            elif show_objects:
                others.append(det)

    # Match YOLO pose keypoints onto segmented people (only promote pose-only if high confidence + full joints)
    if pose_res.boxes is not None and pose_res.keypoints is not None and len(pose_res.boxes) > 0:
        pxyxy = pose_res.boxes.xyxy.cpu().numpy()
        pconfs = pose_res.boxes.conf.cpu().numpy()
        pkps = pose_res.keypoints.data.cpu().numpy()
        for i in range(len(pconfs)):
            x1, y1, x2, y2 = pxyxy[i]
            bw, bh = float(x2 - x1), float(y2 - y1)
            if bw < 18 or bh < 28:
                continue
            pb = [round(float(x1), 1), round(float(y1), 1), round(bw, 1), round(bh, 1)]
            kp = [[round(float(kx), 1), round(float(ky), 1), round(float(kc), 2)] for kx, ky, kc in pkps[i]]
            vis_kps = sum(1 for k in kp if k[2] > 0.35)
            if vis_kps < 3:
                continue
            foot, f_est, est_top, est_h = foot_from_kp(kp, pb, H)

            best_p, best_score = None, 0.0
            for p in people:
                m = box_metrics(p["bbox"], pb)
                if m["iou"] > 0.22 or m["ioMin"] > 0.35:
                    s = m["iou"] + 0.5 * m["ioMin"]
                    if s > best_score:
                        best_score = s
                        best_p = p

            if best_p is not None:
                cur_cnt = sum(1 for k in (best_p["kp"] or []) if k[2] > 0.3)
                new_cnt = sum(1 for k in kp if k[2] > 0.3)
                if new_cnt > cur_cnt:
                    best_p["kp"] = kp
                    if foot:
                        best_p["foot"] = foot
                        best_p["footEst"] = f_est
                        best_p["estTop"] = est_top
                        best_p["estH"] = est_h
            elif float(pconfs[i]) >= 0.65 and vis_kps >= 6:
                ol = outline_from_kp_cv(kp, pb) if want_outline else None
                people.append({
                    "bbox": pb,
                    "cls": "person",
                    "score": round(float(pconfs[i]), 3),
                    "kp": kp,
                    "outline": ol,
                    "foot": foot,
                    "footEst": f_est,
                    "estTop": est_top,
                    "estH": est_h,
                })

    people = dedupe_people(people)
    ms = (time.perf_counter() - t0) * 1000.0
    STATE["frames"] += 1
    STATE["ms_ema"] = ms if STATE["frames"] == 1 else (0.85 * STATE["ms_ema"] + 0.15 * ms)
    return {
        "ready": True,
        "device": DEVICE_NAME,
        "cuda": USE_CUDA,
        "w": W,
        "h": H,
        "ms": round(ms, 1),
        "dets": people + others,
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        return  # quiet fast loop

    def _send_json(self, code, obj):
        body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/health":
            return self._send_json(200, STATE)
        return self._send_json(404, {"error": "not found"})

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/detect":
            return self._send_json(404, {"error": "not found"})
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > 8 * 1024 * 1024:
            return self._send_json(400, {"error": "invalid body size"})
        body = self.rfile.read(length)
        qs = parse_qs(parsed.query)
        conf = max(0.12, min(0.85, float(qs.get("conf", ["0.25"])[0])))
        show_objects = qs.get("objects", ["0"])[0] in ("1", "true")
        want_outline = qs.get("outline", ["1"])[0] not in ("0", "false")
        try:
            res = run_detect(body, conf=conf, show_objects=show_objects, want_outline=want_outline)
            return self._send_json(200, res)
        except Exception as exc:
            return self._send_json(500, {"error": str(exc)})


def main():
    threading.Thread(target=warmup_and_load, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"EYE GPU worker listening on http://127.0.0.1:{PORT}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
