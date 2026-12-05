#!/usr/bin/env python3
"""
EYE detection worker: YOLO pose (every frame) + YOLO segmentation (every Nth frame per camera).

- Device: NVIDIA CUDA (half precision, TensorRT engine if built) > Apple GPU (MPS) > CPU.
- Batching: frames from all cameras that arrive while the model is busy are run together as one batch.
- Stale frames are dropped: if a camera sends a new frame before its old one started, the old one is
  answered with {"dropped": true} and only the newest frame is processed.
- Every reply carries per-stage timings (queue, decode, infer, post) in milliseconds.

POST /detect?cam=<id>&conf=..&objects=0|1&outline=0|1   body: JPEG   -> JSON
GET  /health                                                         -> JSON status
Environment: EYE_GPU_PORT, EYE_YOLO_POSE, EYE_YOLO_SEG, EYE_IMGSZ (640), EYE_SEG_EVERY (auto: 1 on NVIDIA, 2 on Apple GPU, 3 on CPU), EYE_RETINA (auto: on for NVIDIA), EYE_OUTLINE_PTS (64),
             EYE_MAX_BATCH (8), EYE_DEVICE (cuda|mps|cpu, default auto).
"""
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(ROOT, "data", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

PORT = int(os.environ.get("EYE_GPU_PORT", "8765"))
SEG_WEIGHTS = os.environ.get("EYE_YOLO_SEG", os.path.join(MODEL_DIR, "yolo11s-seg.pt"))
POSE_WEIGHTS = os.environ.get("EYE_YOLO_POSE", os.path.join(MODEL_DIR, "yolo11n-pose.pt"))
IMGSZ = int(os.environ.get("EYE_IMGSZ", "640"))
SEG_EVERY_ENV = os.environ.get("EYE_SEG_EVERY", "auto").lower()
SEG_EVERY = 3 if SEG_EVERY_ENV == "auto" else max(1, int(SEG_EVERY_ENV))   # "auto": 1 on NVIDIA, 2 on Apple GPU, 3 on CPU
RETINA_ENV = os.environ.get("EYE_RETINA", "auto").lower()                 # full-resolution masks: sharper outline edges
RETINA = RETINA_ENV == "1"
OUTLINE_PTS = max(24, int(os.environ.get("EYE_OUTLINE_PTS", "64")))
MAX_BATCH = max(1, int(os.environ.get("EYE_MAX_BATCH", "8")))
SEG_CACHE_S = 0.6        # reuse a camera's last segmentation outlines for this long
CARRY_SEG_ONLY_S = 0.25  # people found only by segmentation are carried over to pose-only frames this long
LOW_CONF = 0.15          # weak detections are kept only when they continue a person already being tracked
TRACK_KEEP_S = 1.2       # a per-camera track id survives this long without a detection

DEVICE = "cpu"
DEVICE_NAME = "CPU"
HALF = False
PREC = {}  # precision kwargs for predict(): {"quantize": 16} on new Ultralytics, {"half": True} on old

STATE = {
    "ready": False,
    "error": None,
    "device": DEVICE_NAME,
    "cuda": False,
    "half": False,
    "models": [],
    "imgsz": IMGSZ,
    "seg_every": SEG_EVERY,
    "ms_ema": 0.0,
    "batch_ema": 0.0,
    "frames": 0,
    "dropped": 0,
}

SEG_MODEL = None
POSE_MODEL = None
SURVEY = None   # survey map for relocalisation (survey.py), created in main()


def pick_device():
    """CUDA (NVIDIA) > MPS (Apple GPU) > CPU, overridable with EYE_DEVICE."""
    import torch
    want = os.environ.get("EYE_DEVICE", "auto").lower()
    if want in ("auto", "cuda") and torch.cuda.is_available():
        return 0, torch.cuda.get_device_name(0), True
    mps = getattr(torch.backends, "mps", None)
    if want in ("auto", "mps") and mps is not None and mps.is_available():
        return "mps", "Apple GPU (MPS)", False
    return "cpu", "CPU", False


def precision_kwargs(half):
    """Half precision on CUDA. Newer Ultralytics replaced `half` with `quantize`."""
    if not half:
        return {}
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT
        if "quantize" in DEFAULT_CFG_DICT:
            return {"quantize": 16}
    except Exception:
        pass
    return {"half": True}


def weights_for(pt_path, cuda):
    """Use a TensorRT engine next to the .pt file when one has been built (CUDA only)."""
    eng = os.path.splitext(pt_path)[0] + ".engine"
    if cuda and os.path.exists(eng):
        return eng
    return pt_path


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


def poly_from_mask_xy(pts, max_verts=None):
    max_verts = max_verts or OUTLINE_PTS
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
    global SEG_MODEL, POSE_MODEL, DEVICE, DEVICE_NAME, HALF, PREC, SEG_EVERY, RETINA, REID
    REID = load_reid()
    STATE["reid"] = REID is not None
    try:
        from ultralytics import YOLO
        DEVICE, DEVICE_NAME, cuda = pick_device()
        if SEG_EVERY_ENV == "auto":   # a real mask on every frame where the GPU can afford it
            SEG_EVERY = 1 if cuda else 2 if DEVICE == "mps" else 3
        if RETINA_ENV == "auto":
            RETINA = bool(cuda)
        STATE.update(seg_every=SEG_EVERY, retina=RETINA)
        HALF = cuda
        PREC = precision_kwargs(HALF)
        STATE.update(device=DEVICE_NAME, cuda=cuda, half=HALF)
        pose_w, seg_w = weights_for(POSE_WEIGHTS, cuda), weights_for(SEG_WEIGHTS, cuda)
        STATE["models"] = [os.path.basename(pose_w), os.path.basename(seg_w)]
        print(f"Loading {STATE['models']} on {DEVICE_NAME} (half={HALF}, imgsz={IMGSZ}, seg every {SEG_EVERY}, retina masks {RETINA})...", flush=True)
        POSE_MODEL = YOLO(pose_w, task="pose")
        SEG_MODEL = YOLO(seg_w, task="segment")
        dummy = np.zeros((360, 640, 3), dtype=np.uint8)
        for _ in range(2):
            POSE_MODEL.predict([dummy], imgsz=IMGSZ, conf=0.3, verbose=False, device=DEVICE, **PREC)
            SEG_MODEL.predict([dummy], imgsz=IMGSZ, conf=0.3, classes=[0], verbose=False, device=DEVICE, retina_masks=RETINA, **PREC)
        STATE["ready"] = True
        print(f"Detection worker READY on {DEVICE_NAME}", flush=True)
    except Exception as exc:
        STATE["error"] = str(exc)
        print(f"Detection worker failed to load: {exc}", flush=True)


def remap_outline(ol, src, dst):
    """Move an outline drawn for box `src` onto box `dst` (both [x, y, w, h])."""
    sx = dst[2] / max(1e-3, src[2])
    sy = dst[3] / max(1e-3, src[3])
    return [[round(dst[0] + (x - src[0]) * sx, 1), round(dst[1] + (y - src[1]) * sy, 1)] for x, y in ol]


def warp_outline(ol, kp0, kp1, src, dst):
    """Move a mask outline from an earlier frame onto the person's current pose.

    Each outline point follows the body joints near it (inverse-distance weighting of the joints' movement
    between the two frames), so a swinging arm or a stepping leg drags its own part of the outline instead
    of the whole shape only sliding with the box. Falls back to the box move when too few joints are known."""
    if not kp0 or not kp1:
        return remap_outline(ol, src, dst)
    a = np.asarray(kp0, dtype=np.float32)
    b = np.asarray(kp1, dtype=np.float32)
    good = (a[:, 2] > 0.35) & (b[:, 2] > 0.35)
    if int(good.sum()) < 4:
        return remap_outline(ol, src, dst)
    j0, mv = a[good, :2], b[good, :2] - a[good, :2]
    pts = np.asarray(ol, dtype=np.float32)
    soft = (0.10 * float(np.hypot(src[2], src[3]))) ** 2 + 1.0       # keeps the blend smooth between joints
    d2 = ((pts[:, None, :] - j0[None, :, :]) ** 2).sum(axis=2)
    w = 1.0 / (d2 + soft) ** 2
    out = pts + (w[:, :, None] * mv[None, :, :]).sum(axis=1) / w.sum(axis=1, keepdims=True)
    return [[round(float(x), 1), round(float(y), 1)] for x, y in out]


def match_boxes(a_list, b_list, key=lambda d: d["bbox"]):
    """Greedy best-overlap pairing. Returns list of (i, j) index pairs."""
    cand = []
    for i, a in enumerate(a_list):
        for j, b in enumerate(b_list):
            m = box_metrics(key(a), key(b))
            if m["iou"] > 0.22 or m["ioMin"] > 0.35:
                cand.append((m["iou"] + 0.5 * m["ioMin"], i, j))
    cand.sort(reverse=True)
    used_a, used_b, out = set(), set(), []
    for _, i, j in cand:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        out.append((i, j))
    return out


def pose_people(pose_res, H, conf):
    """People from the pose model: box + 17 keypoints + foot point. This is the primary person detector."""
    people = []
    if pose_res is None or pose_res.boxes is None or pose_res.keypoints is None or len(pose_res.boxes) == 0:
        return people
    pxyxy = pose_res.boxes.xyxy.cpu().numpy()
    pconfs = pose_res.boxes.conf.cpu().numpy()
    pkps = pose_res.keypoints.data.cpu().numpy()
    for i in range(len(pconfs)):
        x1, y1, x2, y2 = pxyxy[i]
        bw, bh = float(x2 - x1), float(y2 - y1)
        score = float(pconfs[i])
        if bw < 10 or bh < 20 or score < conf:
            continue
        kp = [[round(float(kx), 1), round(float(ky), 1), round(float(kc), 2)] for kx, ky, kc in pkps[i]]
        if sum(1 for k in kp if k[2] > 0.35) < 3:
            continue
        bbox = [round(float(x1), 1), round(float(y1), 1), round(bw, 1), round(bh, 1)]
        foot, f_est, est_top, est_h = foot_from_kp(kp, bbox, H)
        people.append({"bbox": bbox, "cls": "person", "score": round(score, 3), "kp": kp, "outline": None,
                       "foot": foot, "footEst": f_est, "estTop": est_top, "estH": est_h})
    return people


def seg_dets(seg_res, conf, show_objects, want_outline):
    """People (with mask outlines) and other objects from the segmentation model."""
    people, others = [], []
    if seg_res is None or seg_res.boxes is None or len(seg_res.boxes) == 0:
        return people, others
    masks_xy = seg_res.masks.xy if (want_outline and seg_res.masks is not None) else None
    xyxy = seg_res.boxes.xyxy.cpu().numpy()
    confs = seg_res.boxes.conf.cpu().numpy()
    clss = seg_res.boxes.cls.cpu().numpy().astype(int)
    for i in range(len(clss)):
        x1, y1, x2, y2 = xyxy[i]
        bw, bh = float(x2 - x1), float(y2 - y1)
        score = float(confs[i])
        if bw < 10 or bh < 16 or score < conf:
            continue
        bbox = [round(float(x1), 1), round(float(y1), 1), round(bw, 1), round(bh, 1)]
        name = str(seg_res.names[clss[i]])
        ol = poly_from_mask_xy(masks_xy[i]) if (masks_xy is not None and i < len(masks_xy)) else None
        det = {"bbox": bbox, "cls": name, "score": round(score, 3), "kp": None, "outline": ol,
               "foot": None, "footEst": False, "estTop": None, "estH": None}
        if name == "person":
            people.append(det)
        elif show_objects:
            others.append(det)
    return people, others


class CamState:
    """Per-camera memory: frame counter and the last segmentation result (for frames without segmentation)."""
    def __init__(self):
        self.n = 0
        self.seg_people = []
        self.seg_kp = {}        # index in seg_people -> body joints of that person at segmentation time
        self.seg_t = 0.0
        self.last = time.time()
        self.tracks = []        # per-camera person tracks: {tid, bbox, t, hits}
        self.next_tid = 1
        self.emb = {}           # tid -> (learned appearance vector, frame number it was computed)


def appearance(img, det):
    """Colour signature of the torso (24 numbers, sum about 100): hue x saturation histogram. Cheap, no extra model.
    Used by the hub to tell people apart across cameras and after a gap."""
    if img is None:
        return None
    H, W = img.shape[:2]
    x, y, w, h = det["bbox"]
    kp = det.get("kp")
    if kp and min(kp[5][2], kp[6][2], kp[11][2], kp[12][2]) > 0.35:
        xs, ys = [kp[i][0] for i in (5, 6, 11, 12)], [kp[i][1] for i in (5, 6, 11, 12)]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        pad = 0.12 * (x1 - x0)
        x0, x1 = x0 + pad, x1 - pad
    else:
        x0, x1, y0, y1 = x + 0.28 * w, x + 0.72 * w, y + 0.2 * h, y + 0.55 * h
    x0, x1, y0, y1 = int(max(0, x0)), int(min(W, x1)), int(max(0, y0)), int(min(H, y1))
    if x1 - x0 < 4 or y1 - y0 < 6:
        return None
    hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [8, 3], [0, 180, 0, 256]).flatten()
    tot = float(hist.sum())
    if tot <= 0:
        return None
    return [int(round(v * 100.0 / tot)) for v in hist]


class ReID:
    """Optional learned appearance (re-identification) model, e.g. OSNet exported to ONNX by torchreid.
    Used only if you put the file at data/models/reid.onnx (or EYE_REID=path). It gives a vector per person that
    stays the same under different light and camera angles, much better than the colour signature. The vector is
    reduced to 64 numbers with a fixed random projection (the same in every worker), which keeps the angles
    between vectors, and is sent as `emb`."""
    DIM = 64
    EVERY = int(os.environ.get("EYE_REID_EVERY", "4"))   # recompute each person's vector every N frames

    def __init__(self, path):
        self.net = cv2.dnn.readNetFromONNX(path)
        try:   # use the NVIDIA GPU when this OpenCV build has CUDA
            if cv2.cuda.getCudaEnabledDeviceCount() > 0:
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA_FP16)
        except Exception:
            pass
        self.proj = None
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)

    def embed(self, img, boxes):
        """boxes: [x, y, w, h] in pixels. Returns one 64-number unit vector (or None) per box."""
        H, W = img.shape[:2]
        crops, keep = [], []
        for k, (x, y, w, h) in enumerate(boxes):
            x0, y0, x1, y1 = int(max(0, x)), int(max(0, y)), int(min(W, x + w)), int(min(H, y + h))
            if x1 - x0 < 8 or y1 - y0 < 16:
                continue
            c = cv2.resize(img[y0:y1, x0:x1], (128, 256))[:, :, ::-1].astype(np.float32) / 255.0
            crops.append(((c - self.mean) / self.std).transpose(2, 0, 1))
            keep.append(k)
        out = [None] * len(boxes)
        if not crops:
            return out
        self.net.setInput(np.stack(crops).astype(np.float32))
        feats = self.net.forward().reshape(len(crops), -1)
        if self.proj is None or self.proj.shape[0] != feats.shape[1]:
            self.proj = np.random.default_rng(1234).standard_normal((feats.shape[1], self.DIM)).astype(np.float32)
        z = feats @ self.proj
        z /= np.linalg.norm(z, axis=1, keepdims=True) + 1e-9
        for k, v in zip(keep, z):
            out[k] = [round(float(a), 3) for a in v]
        return out


def load_reid():
    path = os.environ.get("EYE_REID") or os.path.join(MODEL_DIR, "reid.onnx")
    if not os.path.exists(path):
        return None
    try:
        r = ReID(path)
        print(f"Re-identification model loaded: {os.path.basename(path)}", flush=True)
        return r
    except Exception as exc:
        print(f"Re-identification model not usable ({exc}); using the colour signature only.", flush=True)
        return None


REID = None


def add_embeddings(people, img, cam):
    """Learned appearance per person, recomputed every few frames per track and reused in between."""
    if REID is None or img is None or not people:
        return
    cache = cam.emb
    todo = [p for p in people if p.get("tid") is None or p["tid"] not in cache or cam.n - cache[p["tid"]][1] >= REID.EVERY]
    if todo:
        for p, e in zip(todo, REID.embed(img, [p["bbox"] for p in todo])):
            if e is not None and p.get("tid") is not None:
                old = cache.get(p["tid"])
                if old and old[0]:   # smooth: one blurred frame should not change who this is
                    v = np.array(old[0]) * 0.6 + np.array(e) * 0.4
                    e = [round(float(a), 3) for a in v / (np.linalg.norm(v) + 1e-9)]
                cache[p["tid"]] = (e, cam.n)
            p["emb"] = e
    live = {p.get("tid") for p in people}
    for p in people:
        if "emb" not in p and p.get("tid") in cache:
            p["emb"] = cache[p["tid"]][0]
    for tid in [t for t in cache if t not in live and t not in {tr["tid"] for tr in cam.tracks}]:
        del cache[tid]


def assign_ids(people, cam, conf, now):
    """Give each person this camera's own stable id (`tid`). Weak detections (score under the threshold) are
    kept only when they continue an established track, which bridges short dips in confidence."""
    cam.tracks = [t for t in cam.tracks if now - t["t"] < TRACK_KEEP_S]
    pairs = match_boxes(people, cam.tracks)
    by_person = {i: j for i, j in pairs}
    out = []
    for i, p in enumerate(people):
        j = by_person.get(i)
        if j is None:
            if p["score"] < conf:
                continue
            tr = {"tid": cam.next_tid, "bbox": p["bbox"], "t": now, "hits": 1}
            cam.next_tid += 1
            cam.tracks.append(tr)
        else:
            tr = cam.tracks[j]
            if p["score"] < conf and tr["hits"] < 3:
                continue
            tr["bbox"], tr["t"], tr["hits"] = p["bbox"], now, tr["hits"] + 1
        p["tid"] = tr["tid"]
        out.append(p)
    return out


def build_dets(pose_res, seg_res, H, conf, show_objects, want_outline, cam, now, img=None):
    people = pose_people(pose_res, H, min(conf, LOW_CONF))
    others = []
    if seg_res is not None:
        sp, others = seg_dets(seg_res, min(conf, LOW_CONF), show_objects, want_outline)
        others = [o for o in others if o["score"] >= conf]
        cam.seg_people, cam.seg_t, cam.seg_kp = sp, now, {}
        pairs = match_boxes(people, sp)
        matched = set()
        for i, j in pairs:
            matched.add(j)
            cam.seg_kp[j] = people[i]["kp"]
            if sp[j]["outline"]:
                people[i]["outline"] = sp[j]["outline"]
        people += [d for j, d in enumerate(sp) if j not in matched]   # seen by segmentation only
    elif want_outline and cam.seg_people and now - cam.seg_t < SEG_CACHE_S:
        pairs = match_boxes(people, cam.seg_people)
        matched = set()
        for i, j in pairs:
            matched.add(j)
            old = cam.seg_people[j]
            if old["outline"]:
                people[i]["outline"] = warp_outline(old["outline"], cam.seg_kp.get(j), people[i]["kp"], old["bbox"], people[i]["bbox"])
        if now - cam.seg_t < CARRY_SEG_ONLY_S:
            people += [dict(d, carried=True) for j, d in enumerate(cam.seg_people) if j not in matched]
    if want_outline:
        for p in people:
            if not p["outline"] and p["kp"]:
                p["outline"] = outline_from_kp_cv(p["kp"], p["bbox"])
    people = assign_ids(dedupe_people(people), cam, conf, now)
    for p in people:
        p["app"] = appearance(img, p)
    add_embeddings(people, img, cam)
    return people + others


class Job:
    __slots__ = ("cam", "jpeg", "conf", "objects", "outline", "t_in", "event", "result")

    def __init__(self, cam, jpeg, conf, objects, outline):
        self.cam, self.jpeg, self.conf, self.objects, self.outline = cam, jpeg, conf, objects, outline
        self.t_in = time.perf_counter()
        self.event = threading.Event()
        self.result = None

    def finish(self, result):
        self.result = result
        self.event.set()


class Batcher:
    """Collects the newest frame of every camera and runs them through the models together."""
    def __init__(self):
        self.cv = threading.Condition()
        self.pending = {}   # cam -> Job (newest only)
        self.cams = {}      # cam -> CamState

    def submit(self, job):
        with self.cv:
            old = self.pending.get(job.cam)
            if old is not None:
                STATE["dropped"] += 1
                old.finish({"ready": True, "dropped": True, "dets": [], "w": 0, "h": 0})
            self.pending[job.cam] = job
            self.cv.notify()

    def take(self):
        with self.cv:
            while not self.pending:
                self.cv.wait()
            jobs = sorted(self.pending.values(), key=lambda j: j.t_in)[:MAX_BATCH]
            for j in jobs:
                del self.pending[j.cam]
            return jobs

    def run_forever(self):
        while True:
            jobs = self.take()
            try:
                self.run(jobs)
            except Exception as exc:  # never leave a request hanging
                for j in jobs:
                    if not j.event.is_set():
                        j.finish({"ready": True, "error": str(exc), "dets": [], "w": 0, "h": 0})

    def run(self, jobs):
        t0 = time.perf_counter()
        now = time.time()
        if not STATE["ready"]:
            for j in jobs:
                j.finish({"ready": False, "error": STATE["error"], "device": DEVICE_NAME, "dets": [], "w": 0, "h": 0})
            return
        imgs, live = [], []
        for j in jobs:
            img = cv2.imdecode(np.frombuffer(j.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                j.finish({"ready": True, "dets": [], "w": 0, "h": 0, "error": "bad image"})
                continue
            imgs.append(img)
            live.append(j)
        if not live:
            return
        t1 = time.perf_counter()
        min_conf = min(j.conf for j in live)
        pose_out = POSE_MODEL.predict(imgs, imgsz=IMGSZ, conf=min(min_conf, LOW_CONF), verbose=False, device=DEVICE, **PREC)
        seg_idx = []
        for k, j in enumerate(live):
            cs = self.cams.setdefault(j.cam, CamState())
            cs.last = now
            if j.objects or (j.outline and cs.n % SEG_EVERY == 0):
                seg_idx.append(k)
            cs.n += 1
        seg_out = {}
        if seg_idx:
            objects = any(live[k].objects for k in seg_idx)
            res = SEG_MODEL.predict([imgs[k] for k in seg_idx], imgsz=IMGSZ, conf=min(min_conf, LOW_CONF),
                                    classes=None if objects else [0], verbose=False, device=DEVICE, retina_masks=RETINA, **PREC)
            seg_out = dict(zip(seg_idx, res))
        t2 = time.perf_counter()
        infer_ms = (t2 - t1) * 1000.0
        decode_ms = (t1 - t0) * 1000.0
        for k, j in enumerate(live):
            tp = time.perf_counter()
            H, W = imgs[k].shape[:2]
            dets = build_dets(pose_out[k], seg_out.get(k), H, j.conf, j.objects, j.outline, self.cams[j.cam], now, imgs[k])
            post_ms = (time.perf_counter() - tp) * 1000.0
            j.finish({
                "ready": True, "device": DEVICE_NAME, "cuda": STATE["cuda"], "w": W, "h": H,
                "ms": round(infer_ms, 1), "seg": k in seg_out, "batch": len(live), "dets": dets,
                "timing": {"queue": round((t0 - j.t_in) * 1000.0, 1), "decode": round(decode_ms, 1),
                           "infer": round(infer_ms, 1), "post": round(post_ms, 1)},
            })
        STATE["frames"] += len(live)
        a = 0.15
        STATE["ms_ema"] = infer_ms if STATE["frames"] == len(live) else (1 - a) * STATE["ms_ema"] + a * infer_ms
        STATE["batch_ema"] = (1 - a) * STATE["batch_ema"] + a * len(live)
        for cam in [c for c, s in self.cams.items() if now - s.last > 60]:
            del self.cams[cam]


BATCHER = Batcher()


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
            return self._send_json(200, dict(STATE, ms_ema=round(STATE["ms_ema"], 1), batch_ema=round(STATE["batch_ema"], 2),
                                             survey=SURVEY.status() if SURVEY else None))
        if path == "/survey/status":
            return self._send_json(200, SURVEY.status() if SURVEY else {"error": "survey unavailable"})
        return self._send_json(404, {"error": "not found"})

    def _survey(self, path, qs, body):
        """Survey + relocalisation. These run on the CPU in the request's own thread, next to detection."""
        if SURVEY is None:
            return self._send_json(200, {"error": "survey unavailable"})
        def nums(key, n):
            try:
                v = [float(x) for x in qs.get(key, [""])[0].split(",")]
                return v if len(v) == n and all(np.isfinite(v)) else None
            except ValueError:
                return None
        if path == "/survey/build":
            return self._send_json(200, SURVEY.build())
        if path == "/survey/clear":
            SURVEY.clear()
            return self._send_json(200, SURVEY.status())
        img = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR) if body else None
        if img is None:
            return self._send_json(400, {"error": "bad image"})
        K, R, C = nums("K", 4), nums("R", 9), nums("C", 3)
        if path == "/survey/frame":
            if not (K and R and C):
                return self._send_json(400, {"error": "K, R and C are needed"})
            r = SURVEY.add_frame(img, K, np.array(R).reshape(3, 3), C)
            return self._send_json(200, dict(r, **SURVEY.status()))
        fov = nums("fov", 1)
        t0 = time.perf_counter()
        r = SURVEY.relocalize(img, K=K, fov=fov[0] if fov else None)
        r["ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        r["w"], r["h"] = int(img.shape[1]), int(img.shape[0])
        return self._send_json(200, r)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path not in ("/detect", "/reloc", "/survey/frame", "/survey/build", "/survey/clear"):
            return self._send_json(404, {"error": "not found"})
        length = int(self.headers.get("Content-Length") or 0)
        if length < 0 or length > 8 * 1024 * 1024 or (length == 0 and parsed.path in ("/detect", "/reloc", "/survey/frame")):
            return self._send_json(400, {"error": "invalid body size"})
        body = self.rfile.read(length) if length else b""
        qs = parse_qs(parsed.query)
        if parsed.path != "/detect":
            try:
                return self._survey(parsed.path, qs, body)
            except Exception as exc:   # a bad survey request must never take the worker down
                return self._send_json(200, {"error": str(exc)})
        try:
            conf = max(0.12, min(0.85, float(qs.get("conf", ["0.35"])[0])))
        except ValueError:
            conf = 0.35
        job = Job(cam=qs.get("cam", ["?"])[0][:40], jpeg=body, conf=conf,
                  objects=qs.get("objects", ["0"])[0] in ("1", "true"),
                  outline=qs.get("outline", ["1"])[0] not in ("0", "false"))
        if not STATE["ready"]:
            return self._send_json(200, {"ready": False, "error": STATE["error"], "device": STATE["device"], "dets": [], "w": 0, "h": 0})
        BATCHER.submit(job)
        if not job.event.wait(10.0):
            return self._send_json(200, {"ready": True, "error": "timeout", "dets": [], "w": 0, "h": 0})
        return self._send_json(200, job.result)


def main():
    global SURVEY
    try:
        import survey
        SURVEY = survey.SurveyMap(os.path.join(ROOT, "data", "survey"))
        st = SURVEY.status()
        print(f"Survey map: {st['frames']} key images, {st['points']} points", flush=True)
    except Exception as exc:
        print(f"Survey map unavailable: {exc}", flush=True)
    threading.Thread(target=warmup_and_load, daemon=True).start()
    threading.Thread(target=BATCHER.run_forever, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    srv.daemon_threads = True
    print(f"EYE detection worker listening on http://127.0.0.1:{PORT}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
