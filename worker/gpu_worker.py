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

try:
    from online_slam import OnlineAnchor, _parse_pose as parse_slam_pose
except Exception:
    OnlineAnchor = None
    parse_slam_pose = None
try:
    from motion_proof import MotionProof
except Exception:
    MotionProof = None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "data", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

PORT = int(os.environ.get("EYE_GPU_PORT", "8765"))
SEG_WEIGHTS = os.environ.get("EYE_YOLO_SEG", os.path.join(MODEL_DIR, "yolo11s-seg.pt"))
# Outline model: RF-DETR-Seg on an NVIDIA GPU (best outlines in scripts/bench_seg.py), YOLO otherwise or if it cannot be loaded.
# EYE_SEG_MODEL = auto | yolo | a Hugging Face name or folder of another RF-DETR-Seg size.  Setting EYE_YOLO_SEG also means YOLO.
SEG_CHOICE = os.environ.get("EYE_SEG_MODEL", "yolo" if "EYE_YOLO_SEG" in os.environ else "auto")
RFDETR_ID = "Roboflow/rf-detr-seg-medium"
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
LOW_CONF = 0.20          # weak detections are kept only when they continue a person already being tracked
TRACK_KEEP_S = 1.8       # a per-camera track id survives this long without a detection
DORMANT_KEEP_S = 45.0    # long-term appearance memory after turn-away or temporary departure
DEPTH_ON = os.environ.get("EYE_DEPTH", "auto").lower()
DEPTH_MODEL_ID = os.environ.get("EYE_DEPTH_MODEL", "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf")
DEPTH_H = max(140, (int(os.environ.get("EYE_DEPTH_H", "392")) // 14) * 14)
DEPTH_EVERY = max(1, int(os.environ.get("EYE_DEPTH_EVERY", "1")))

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
    "depth": False,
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
DEPTH_MODEL = None
STRONG_SEG = False   # RF-DETR is loaded: a mask it is this sure of is a person, even half hidden (scripts/bench_worker.py)
STRONG_SCORE = 0.60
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
            if k.get("seg_id") is not None and d.get("seg_id") is not None and k["seg_id"] != d["seg_id"] and m["iou"] < 0.7:
                continue                                  # two separate confident masks: two people close together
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


def load_depth(device, half, cuda):
    """Load Depth Anything V2 Metric Indoor Small on GPU when enabled (`EYE_DEPTH=auto|1|0`).
    Caches under data/models/depth-hf so repeated startups load locally with no hub traffic."""
    if DEPTH_ON in ("0", "false", "no", "off"):
        return None
    if DEPTH_ON == "auto" and not cuda:
        return None
    try:
        dm = DepthModel(device, half)
        STATE["depth"] = True
        print(f"Metric depth model loaded: {os.path.basename(DEPTH_MODEL_ID)} ({DEPTH_H}p, half={half})", flush=True)
        return dm
    except Exception as exc:
        print(f"Metric depth model disabled ({exc}); falling back to geometric depth.", flush=True)
        return None


def load_seg(seg_w, cuda):
    """(model, name) for people outlines."""
    from ultralytics import YOLO
    if SEG_CHOICE != "yolo" and (cuda or SEG_CHOICE != "auto"):
        src = RFDETR_ID if SEG_CHOICE == "auto" else SEG_CHOICE
        try:
            from rfdetr_seg import RfDetrLikeYolo
            dev = f"cuda:{DEVICE}" if isinstance(DEVICE, int) else str(DEVICE)
            return RfDetrLikeYolo(src, device=dev, half=HALF, cache_dir=os.path.join(MODEL_DIR, "rfdetr-hf")), os.path.basename(src.rstrip("/\\"))
        except Exception as exc:
            print(f"{src} could not be loaded ({exc}); using {os.path.basename(seg_w)} for outlines.", flush=True)
    return YOLO(seg_w, task="segment"), os.path.basename(seg_w)


def warmup_and_load():
    global STRONG_SEG, SEG_MODEL, POSE_MODEL, DEPTH_MODEL, DEVICE, DEVICE_NAME, HALF, PREC, SEG_EVERY, RETINA, REID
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
        pose_src = POSE_WEIGHTS
        if "EYE_YOLO_POSE" not in os.environ and cuda:
            # best first (scripts/bench_pose.py); the first one is downloaded once if it is missing
            for name in ("yolo26m-pose.pt", "yolo11m-pose.pt"):
                try:
                    YOLO(os.path.join(MODEL_DIR, name), task="pose")
                    pose_src = os.path.join(MODEL_DIR, name)
                    break
                except Exception as exc:
                    print(f"{name} is not available ({exc})", flush=True)
        pose_w, seg_w = weights_for(pose_src, cuda), weights_for(SEG_WEIGHTS, cuda)
        SEG_MODEL, seg_name = load_seg(seg_w, cuda)
        STRONG_SEG = type(SEG_MODEL).__name__ == "RfDetrLikeYolo"
        STATE["models"] = [os.path.basename(pose_w), seg_name]
        print(f"Loading {STATE['models']} on {DEVICE_NAME} (half={HALF}, imgsz={IMGSZ}, seg every {SEG_EVERY}, retina masks {RETINA})...", flush=True)
        POSE_MODEL = YOLO(pose_w, task="pose")
        DEPTH_MODEL = load_depth(DEVICE, HALF, cuda)
        if DEPTH_MODEL is not None:
            STATE["models"].append(os.path.basename(DEPTH_MODEL_ID))
        dummy = np.zeros((360, 640, 3), dtype=np.uint8)
        for _ in range(2):
            POSE_MODEL.predict([dummy], imgsz=IMGSZ, conf=0.3, verbose=False, device=DEVICE, **PREC)
            SEG_MODEL.predict([dummy], imgsz=IMGSZ, conf=0.3, classes=[0], verbose=False, device=DEVICE, retina_masks=RETINA, **PREC)
            if DEPTH_MODEL is not None:
                DEPTH_MODEL.predict_batch([dummy])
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


def valid_human_pose(kp, bbox, score):
    """Reject draped clothes / chairs that trigger noisy skeletons without a real human head or torso layout."""
    bw, bh = bbox[2], bbox[3]
    vis = [k for k in kp if k[2] > 0.35]
    if len(vis) < (7 if score < 0.72 else 6):
        return False
    if sum(1 for j in (0, 5, 6, 11, 12) if kp[j][2] > 0.35) < 2:
        return False
    if score < 0.70 and (sum(k[2] for k in vis) / len(vis)) < 0.50:
        return False
    head_kps = [kp[j] for j in range(5) if kp[j][2] > 0.30]
    sh = [kp[j] for j in (5, 6) if kp[j][2] > 0.38]
    if not head_kps:
        # Allow a high-confidence back-of-head / top-edge person with visible shoulders + head room
        sh_top = min(k[1] for k in sh) if sh else (bbox[1] + bh)
        has_head_room = bbox[1] <= 6.0 or (sh and (sh_top - bbox[1]) >= max(8.0, bh * 0.08))
        if not (score >= 0.75 and len(vis) >= 8 and sh and has_head_room):
            return False
    hip = [kp[j] for j in (11, 12) if kp[j][2] > 0.38]
    if sh and hip:
        sh_y = sum(k[1] for k in sh) / len(sh)
        hip_y = sum(k[1] for k in hip) / len(hip)
        if hip_y < sh_y - max(10.0, bh * 0.05):
            return False
    ys = [k[1] for k in vis]
    if (max(ys) - min(ys)) < bh * 0.25 and score < 0.75:
        return False
    return True


def pose_people(pose_res, H, conf, vouched=()):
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
        bbox = [round(float(x1), 1), round(float(y1), 1), round(bw, 1), round(bh, 1)]
        if not valid_human_pose(kp, bbox, score) and not any(box_metrics(v, bbox)["iou"] > 0.55 for v in vouched):
            continue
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
    """Per-camera memory: frame counter, segmentation cache, active tracks, and dormant appearance memory."""
    def __init__(self):
        self.n = 0
        self.seg_people = []
        self.seg_kp = {}        # index in seg_people -> body joints of that person at segmentation time
        self.seg_t = 0.0
        self.last = time.time()
        self.tracks = []        # per-camera active tracks: {tid, bbox, t, hits, weak, app, emb, depth}
        self.dormant = []       # lost established tracks kept up to DORMANT_KEEP_S for turn-away/pan re-ID
        self.next_tid = 1
        self.emb = {}           # tid -> (learned appearance vector, frame number it was computed)
        self.prev_gray = None   # 240px downsampled previous gray frame for BoT-SORT optical-flow CMC
        self.bg_static = False
        self.pure_rot = False
        self.prev_pose = None
        self.anchor = None
        self.proof = MotionProof() if MotionProof else None

    def anchor_wants_depth(self, pose, now):
        if OnlineAnchor is None or not pose:
            return False
        if self.anchor is None:
            self.anchor = OnlineAnchor()
        return self.anchor.wants_depth(pose, now)

    def anchor_step(self, img, dets, pose, depth_map, now):
        if OnlineAnchor is None or not pose:
            return None
        if self.anchor is None:
            self.anchor = OnlineAnchor()
        people = [d for d in dets if d.get("cls") == "person"]
        return self.anchor.step(img, people, pose, depth_map=depth_map, now=now)


def rotation_homography(prev_pose, curr_pose, W, H):
    """Compute projective pixel homography H_rot = K_c * (R_c * R_p^T) * K_p^-1 for pure camera rotation."""
    if prev_pose is None or curr_pose is None or parse_slam_pose is None:
        return None
    p_prev = parse_slam_pose(prev_pose, W, H)
    p_curr = parse_slam_pose(curr_pose, W, H)
    if p_prev is None or p_curr is None:
        return None
    K_p, _, R_p, _, _ = p_prev
    K_c, _, R_c, _, _ = p_curr
    try:
        return K_c @ (R_c @ R_p.T) @ np.linalg.inv(K_p)
    except np.linalg.LinAlgError:
        return None


def verify_pure_rotation(p0_full, p1_full, H_rot, W):
    """Pirchheim-style pure-rotation homography test: H_rot = K_curr * (R_curr * R_prev^T) * K_prev^-1.
    If static background features follow H_rot within ~5 px (scaled to 640w) despite camera rotation or
    ARCore reported displacement, the camera underwent rotation-only motion with ~0 physical translation."""
    if p0_full is None or p1_full is None or len(p0_full) < 10 or H_rot is None:
        return False
    if float(np.ptp(p0_full[:, 0])) < W * 0.20:
        return False
    p0_h = np.hstack([p0_full, np.ones((len(p0_full), 1), dtype=np.float64)])
    q = (H_rot @ p0_h.T).T
    if not np.all(np.abs(q[:, 2]) > 1e-4):
        return False
    uv_rot = q[:, :2] / q[:, 2:3]
    err_norm = float(np.median(np.linalg.norm(uv_rot - p1_full, axis=1))) * (640.0 / max(1.0, float(W)))
    return err_norm < 5.0


def estimate_cam_motion(prev_gray, img, exclude_boxes, W, H, return_pts=False, H_rot=None):
    """BoT-SORT + Kalal Forward-Backward sparse LK optical-flow Camera Motion Compensation (CMC).
    When `H_rot` is available, seeds PyrLK with the predicted pure-rotation flow so rapid whip-pans
    (10-40 deg/frame) track sub-pixel cleanly without losing track or faking `bg_static`."""
    if img is None or W < 48 or H < 48:
        return (None, False, prev_gray, None, None) if return_pts else (None, False, prev_gray)
    ws = 240
    hs = max(48, int(round(ws * H / max(1, W))))
    small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (ws, hs), interpolation=cv2.INTER_AREA)
    if prev_gray is None or prev_gray.shape != small.shape:
        return (None, False, small, None, None) if return_pts else (None, False, small)
    mask = np.full((hs, ws), 255, dtype=np.uint8)
    sx, sy = ws / float(W), hs / float(H)
    for bx, by, bw, bh in exclude_boxes or ():
        x0 = max(0, int((bx - 0.12 * bw) * sx))
        y0 = max(0, int((by - 0.12 * bh) * sy))
        x1 = min(ws, int((bx + 1.12 * bw) * sx))
        y1 = min(hs, int((by + 1.12 * bh) * sy))
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = 0
    pts0 = cv2.goodFeaturesToTrack(prev_gray, maxCorners=100, qualityLevel=0.02, minDistance=8, mask=mask)
    if pts0 is None or len(pts0) < 8:
        return (None, False, small, None, None) if return_pts else (None, False, small)
    S_up = np.array([[1.0 / sx, 0.0, 0.0], [0.0, 1.0 / sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    S_dn = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    lk_kw = {"winSize": (21, 21), "maxLevel": 4}
    init1 = None
    flags_fw = 0
    if H_rot is not None:
        H_s = S_dn @ H_rot @ S_up
        p0_2 = pts0.reshape(-1, 2).astype(np.float64)
        q = (H_s @ np.hstack([p0_2, np.ones((len(p0_2), 1))]).T).T
        ok_q = np.abs(q[:, 2]) > 1e-4
        if int(ok_q.sum()) >= 12:
            uv_s = np.where(ok_q[:, None], q[:, :2] / np.where(ok_q[:, None], q[:, 2:3], 1.0), p0_2)
            in_b = (uv_s[:, 0] >= 1) & (uv_s[:, 0] < ws - 1) & (uv_s[:, 1] >= 1) & (uv_s[:, 1] < hs - 1)
            if int(in_b.sum()) >= 10:
                pts0 = pts0[in_b]
                init1 = uv_s[in_b].reshape(-1, 1, 2).astype(np.float32)
                flags_fw = cv2.OPTFLOW_USE_INITIAL_FLOW
    pts1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_gray, small, pts0, init1, flags=flags_fw, **lk_kw)
    if pts1 is None or st1 is None:
        return (None, False, small, None, None) if return_pts else (None, False, small)
    pts_b, st2, _ = cv2.calcOpticalFlowPyrLK(small, prev_gray, pts1, pts0.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk_kw)
    if pts_b is None or st2 is None:
        return (None, False, small, None, None) if return_pts else (None, False, small)
    fb_err = np.linalg.norm(pts_b.reshape(-1, 2) - pts0.reshape(-1, 2), axis=1)
    ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err < 2.2)
    if int(ok.sum()) < 8:
        return (None, False, small, None, None) if return_pts else (None, False, small)
    p0 = pts0[ok].reshape(-1, 2)
    p1 = pts1[ok].reshape(-1, 2)
    med_px = float(np.median(np.linalg.norm(p1 - p0, axis=1)))
    bg_static = (med_px / sx) < 4.5
    M_s, _ = cv2.estimateAffine2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=2.5)
    if M_s is None:
        M_s, _ = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=2.5)
    if M_s is None:
        return (None, bg_static, small, None, None) if return_pts else (None, bg_static, small)
    M3 = np.vstack([M_s, [0.0, 0.0, 1.0]])
    M = (S_up @ M3 @ S_dn)[:2, :]
    if return_pts:
        scale_vec = np.array([[1.0 / sx, 1.0 / sy]], dtype=np.float64)
        return M, bg_static, small, p0.astype(np.float64) * scale_vec, p1.astype(np.float64) * scale_vec
    return M, bg_static, small


def warp_box(bbox, M):
    """Project a bounding box [x, y, w, h] forward using affine CMC matrix M."""
    if M is None:
        return bbox
    x, y, w, h = bbox
    pts = np.array([[x, y, 1.0], [x + w, y + h, 1.0]], dtype=np.float64) @ M.T
    nw, nh = float(pts[1, 0] - pts[0, 0]), float(pts[1, 1] - pts[0, 1])
    if not (nw > 4 and nh > 4 and np.isfinite(pts).all()):
        return bbox
    return [float(pts[0, 0]), float(pts[0, 1]), nw, nh]


class DepthModel:
    """Monocular metric indoor depth estimator (Depth Anything V2 Metric Indoor Small).
    Runs in FP16 alongside YOLO so each detection gets absolute metric depth (`depth`) and background contrast (`depthBg`)."""

    def __init__(self, device, half):
        import torch
        import torch.nn.functional as F
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from transformers import AutoModelForDepthEstimation
        cache_dir = os.path.join(MODEL_DIR, "depth-hf")
        dtype = torch.float16 if half else torch.float32
        try:
            self.model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_ID, cache_dir=cache_dir, local_files_only=True, dtype=dtype)
        except Exception:
            self.model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_ID, cache_dir=cache_dir, dtype=dtype)
        self.dev = f"cuda:{device}" if isinstance(device, int) else str(device)
        self.dtype = dtype
        self.model = self.model.to(self.dev).eval()
        self.torch = torch
        self.F = F
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev, dtype=dtype).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.dev, dtype=dtype).view(1, 3, 1, 1)

    def predict_batch(self, imgs):
        if not imgs:
            return []
        out = [None] * len(imgs)
        groups = {}
        for idx, img in enumerate(imgs):
            H, W = img.shape[:2]
            ht = DEPTH_H
            wt = max(14, int(round((ht * W / max(1, H)) / 14.0)) * 14)
            groups.setdefault((ht, wt), []).append((idx, img))
        with self.torch.inference_mode():
            for (ht, wt), items in groups.items():
                tensors = [
                    self.torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).to(self.dev, dtype=self.dtype).permute(2, 0, 1) / 255.0
                    for _, im in items
                ]
                x = self.torch.stack(tensors, dim=0)
                x = self.F.interpolate(x, size=(ht, wt), mode="bicubic", align_corners=False)
                x = (x - self.mean) / self.std
                pred = self.model(pixel_values=x).predicted_depth.float().cpu().numpy()
                for k, (idx, _) in enumerate(items):
                    out[idx] = pred[k]
        return out


def sample_det_depth(depth_map, det, W, H):
    """Sample clean foreground metric depth (m) on a person's torso + adjacent background depth (m).
    Uses trimmed lower-mid percentiles inside the mask/torso to avoid wall bleed and stretched hands."""
    if depth_map is None or W <= 0 or H <= 0:
        return None, None
    Hd, Wd = depth_map.shape[:2]
    sx, sy = Wd / float(W), Hd / float(H)
    bx, by, bw, bh = det["bbox"]
    x0, y0 = max(0, int(round(bx * sx))), max(0, int(round(by * sy)))
    x1, y1 = min(Wd, int(round((bx + bw) * sx))), min(Hd, int(round((by + bh) * sy)))
    pw, ph = x1 - x0, y1 - y0
    if pw < 3 or ph < 4:
        return None, None
    patch = depth_map[y0:y1, x0:x1]
    m_ol = None
    ol = det.get("outline")
    if ol and len(ol) >= 6:
        poly = np.array([[int(round(px * sx)) - x0, int(round(py * sy)) - y0] for px, py in ol], dtype=np.int32)
        m = np.zeros((ph, pw), dtype=np.uint8)
        cv2.fillPoly(m, [poly], 1)
        if min(pw, ph) >= 10:
            m = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=1)
        upper_h = max(2, int(round(ph * 0.62)))
        upper = m.copy()
        upper[upper_h:, :] = 0
        m_ol = (upper > 0) if int(upper.sum()) >= 12 else ((m > 0) if int(m.sum()) >= 8 else None)

    m_kp = None
    kp = det.get("kp")
    pts = [kp[i] for i in (5, 6, 11, 12) if kp and i < len(kp) and kp[i][2] > 0.35]
    if len(pts) < 2 and kp:
        pts = [kp[i] for i in (0, 5, 6) if i < len(kp) and kp[i][2] > 0.35]
    if len(pts) >= 2:
        tx0 = int(round((min(p[0] for p in pts) * sx) - x0))
        tx1 = int(round((max(p[0] for p in pts) * sx) - x0))
        ty0 = int(round((min(p[1] for p in pts) * sy) - y0))
        ty1 = int(round((max(p[1] for p in pts) * sy) - y0))
        pad_x = max(1, int(0.1 * max(1, tx1 - tx0)))
        tx0, tx1 = max(0, tx0 + pad_x), min(pw, tx1 - pad_x)
        ty0, ty1 = max(0, ty0), min(ph, max(ty0 + 2, ty1))
        if tx1 - tx0 >= 2 and ty1 - ty0 >= 2:
            m_kp = np.zeros((ph, pw), dtype=bool)
            m_kp[ty0:ty1, tx0:tx1] = True

    if m_ol is not None and m_kp is not None and int((m_ol & m_kp).sum()) >= 8:
        mask = m_ol & m_kp
    elif m_ol is not None:
        mask = m_ol
    elif m_kp is not None:
        mask = m_kp
    else:
        mask = np.zeros((ph, pw), dtype=bool)
        mask[int(0.15 * ph):max(int(0.15 * ph) + 2, int(0.55 * ph)), int(0.25 * pw):max(int(0.25 * pw) + 2, int(0.75 * pw))] = True
    vals = patch[mask]
    vals = vals[(vals > 0.18) & (vals < 19.5)]
    if len(vals) < 6 and m_ol is not None:
        vals = patch[m_ol]
        vals = vals[(vals > 0.18) & (vals < 19.5)]
    if len(vals) < 6:
        return None, None
    lo, hi = np.percentile(vals, [15, 45])
    core = vals[(vals >= lo) & (vals <= hi)]
    fg = float(np.median(core if len(core) else vals))

    # Local background border right outside box (left, right, top strips)
    margin = max(3, int(round(0.14 * max(pw, ph))))
    bg_parts = []
    if x0 >= 3:
        bg_parts.append(depth_map[y0:y1, max(0, x0 - margin):x0].ravel())
    if Wd - x1 >= 3:
        bg_parts.append(depth_map[y0:y1, x1:min(Wd, x1 + margin)].ravel())
    if y0 >= 3:
        bg_parts.append(depth_map[max(0, y0 - margin):y0, x0:x1].ravel())
    bg = None
    if bg_parts:
        bg_all = np.concatenate(bg_parts)
        bg_all = bg_all[(bg_all > 0.18) & (bg_all < 19.5)]
        if len(bg_all) >= 10:
            bg = round(float(np.percentile(bg_all, 65)), 2)
    return round(fg, 2), bg


def app_sim(a, b):
    """Bhattacharyya similarity in [0, 1] between two HSV colour histograms."""
    if not a or not b or len(a) != len(b):
        return None
    sa = float(sum(a)) or 100.0
    sb = float(sum(b)) or 100.0
    return float(sum(np.sqrt(max(0.0, (x / sa) * (y / sb))) for x, y in zip(a, b)))


def blend_app(old, new, keep=0.65):
    if not new:
        return old
    if not old or len(old) != len(new):
        return list(new)
    return [int(round(keep * o + (1.0 - keep) * n)) for o, n in zip(old, new)]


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
    by_tid = {tr["tid"]: tr for tr in cam.tracks}
    for p in people:
        tid = p.get("tid")
        if "emb" not in p and tid in cache:
            p["emb"] = cache[tid][0]
        if tid in by_tid and p.get("emb"):
            by_tid[tid]["emb"] = p["emb"]
    dormant_tids = {d["tid"] for d in getattr(cam, "dormant", ())}
    for tid in [t for t in cache if t not in live and t not in by_tid and t not in dormant_tids]:
        del cache[tid]


def _recover_track(p, candidates, used_tids):
    """Match an unmatched high-confidence person back to an unused active track (whip-pan) or dormant
    memory (turn away & back) using appearance similarity, box scale, and metric depth consistency."""
    best, best_score = None, -1.0
    _, _, _, ph = p["bbox"]
    avail = [c for c in candidates if c["tid"] not in used_tids]
    single_room = len(avail) <= 1 and len(candidates) <= 2
    for c in avail:
        ch = max(1.0, c["bbox"][3])
        if max(ph, ch) / max(1.0, min(ph, ch)) > (2.35 if single_room else 2.0):
            continue
        if p.get("depth") is not None and c.get("depth") is not None and abs(p["depth"] - c["depth"]) > 2.5:
            continue
        se = float(np.dot(p["emb"], c["emb"])) if (p.get("emb") and c.get("emb")) else None
        sa = app_sim(p.get("app"), c.get("app"))
        min_sa = 0.72 if single_room else 0.78
        if se is not None:
            if se < 0.76 or (sa is not None and sa < 0.68):
                continue
            sc = se
        elif sa is not None:
            if sa < min_sa:
                continue
            sc = sa
        else:
            continue
        if sc > best_score:
            best_score, best = sc, c
    return best


def _person_anchor_pt(p):
    """Central torso structural point + vertical torso span (Zhan et al. central-axis representation)."""
    kp = p.get("kp")
    bx, by, bw, bh = p["bbox"]
    if kp:
        core = [kp[i] for i in (5, 6, 11, 12) if i < len(kp) and kp[i][2] > 0.35]
        if len(core) >= 2:
            tx = sum(k[0] for k in core) / len(core)
            ty = sum(k[1] for k in core) / len(core)
            ys = [k[1] for k in core]
            span = max(36.0, max(ys) - min(ys), float(bh) * 0.38)
            return tx, ty, span
    return float(bx) + float(bw) * 0.5, float(by) + float(bh) * 0.38, max(36.0, float(bh) * 0.42)


def _smooth_track_depth(tr, p, now):
    """Reject sudden background-bleed depth spikes using both short-term smoothness and long-horizon
    scale-invariant pinhole reference (depth * torso_px = const across pan-aways)."""
    fg = p.get("depth")
    if fg is None:
        return
    bh = float(p["bbox"][3])
    _, _, span = _person_anchor_pt(p)
    d_ref = tr.get("d_ref")
    if d_ref and (now - d_ref[2]) < 30.0 and d_ref[1] > 10.0:
        expected_d = d_ref[0] * (d_ref[1] / max(18.0, span))
        if 0.45 <= expected_d <= 12.0 and (fg < expected_d * 0.56 or fg > expected_d * 1.72):
            if p.get("sceneStatic") or tr.get("hits", 0) >= 2:
                p["depth"] = round(expected_d, 2)
                tr["depth"] = p["depth"]
                return
    hist = tr.setdefault("d_hist", [])
    recent = [h for h in hist if now - h[2] < 2.5]
    if len(recent) >= 2:
        med_d = float(np.median([h[0] for h in recent]))
        med_bh = float(np.median([h[1] for h in recent]))
        scale_ratio = max(bh, med_bh) / max(1.0, min(bh, med_bh))
        if abs(fg - med_d) > 0.55 and (now - recent[-1][2]) < 0.65 and scale_ratio < 1.18:
            p["depth"] = round(med_d, 2)
            tr["depth"] = p["depth"]
            return
        if abs(fg - med_d) < 0.45:
            sm = 0.45 * med_d + 0.55 * fg
            p["depth"] = round(sm, 2)
    recent.append((fg, bh, now))
    tr["d_hist"] = recent[-5:]
    tr["depth"] = p["depth"]
    if len(recent) >= 2:
        med_val = float(np.median([h[0] for h in recent]))
        if d_ref is None:
            tr["d_ref"] = (med_val, span, now)
        else:
            tr["d_ref"] = (0.75 * d_ref[0] + 0.25 * med_val, 0.75 * d_ref[1] + 0.25 * span, now)


def assign_ids(people, cam, conf, now, M=None, img=None, H_rot=None):
    """Give each person this camera's own stable id (`tid`). Weak detections (score under the threshold) are
    kept only when they continue an established track, which bridges short dips in confidence.
    Before matching, previous track boxes are compensated for camera rotation/pan using affine CMC `M`
    (BoT-SORT strategy), and lost established tracks stay in `cam.dormant` up to DORMANT_KEEP_S."""
    kept_tracks = []
    dormant = list(getattr(cam, "dormant", []))
    for t in cam.tracks:
        if now - t["t"] < TRACK_KEEP_S:
            kept_tracks.append(t)
        elif t.get("hits", 0) >= 3 and (t.get("app") or t.get("emb")):
            dormant.append(t)
    cam.tracks = kept_tracks
    cam.dormant = [d for d in dormant if now - d["t"] < DORMANT_KEEP_S]

    pred_tracks = [{"bbox": warp_box(t["bbox"], M), "tid": t["tid"]} for t in cam.tracks] if M is not None else cam.tracks
    pairs = match_boxes(people, pred_tracks)
    by_person = {i: j for i, j in pairs}
    used_tids = {cam.tracks[j]["tid"] for j in by_person.values()}

    # Lazy neural Re-ID only on unmatched high-confidence candidates needing pan/turn recovery
    cands = [t for t in cam.tracks if t["tid"] not in used_tids] + cam.dormant
    if REID is not None and img is not None and cands:
        unmatched = [people[i] for i, p in enumerate(people) if i not in by_person and p["score"] >= conf and not p.get("emb")]
        if unmatched:
            for p, e in zip(unmatched, REID.embed(img, [p["bbox"] for p in unmatched])):
                if e is not None:
                    p["emb"] = e

    out = []
    for i, p in enumerate(people):
        tx_c, ty_c, span_c = _person_anchor_pt(p)
        j = by_person.get(i)
        if j is not None:
            tr = cam.tracks[j]
            if p["score"] < conf:
                tr["weak"] = tr.get("weak", 0) + 1
                if tr["hits"] < 3 or tr["weak"] > 2:
                    continue
                p["weak"] = True
            else:
                tr["weak"] = 0
                tr["hits"] += 1
                if p.get("app"):
                    tr["app"] = blend_app(tr.get("app"), p["app"])
                if p.get("emb"):
                    tr["emb"] = p["emb"]
                if (M is not None or H_rot is not None) and tr.get("prev_pt") is not None and (now - tr["t"]) < 0.85:
                    px_o, py_o = tr["prev_pt"]
                    errs = []
                    if M is not None:
                        wx = float(M[0, 0] * px_o + M[0, 1] * py_o + M[0, 2])
                        wy = float(M[1, 0] * px_o + M[1, 1] * py_o + M[1, 2])
                        errs.append(float(np.hypot(tx_c - wx, ty_c - wy)))
                    if H_rot is not None and getattr(cam, "pure_rot", False):
                        qh = H_rot @ np.array([px_o, py_o, 1.0], dtype=np.float64)
                        if abs(float(qh[2])) > 1e-4:
                            errs.append(float(np.hypot(tx_c - float(qh[0] / qh[2]), ty_c - float(qh[1] / qh[2]))))
                    if errs:
                        rel_shift = min(errs) / max(32.0, span_c)
                        bh_o = float(tr.get("prev_bh") or p["bbox"][3])
                        scale_rel = abs(float(p["bbox"][3]) - bh_o) / max(32.0, bh_o)
                        ema = 0.55 * float(tr.get("bg_shift_ema", rel_shift)) + 0.45 * rel_shift
                        tr["bg_shift_ema"] = ema
                        if tr["hits"] >= 3 and ema < 0.075 and scale_rel < 0.14:
                            p["sceneStatic"] = True
                _smooth_track_depth(tr, p, now)
            tr["bbox"], tr["t"] = p["bbox"], now
            tr["prev_pt"], tr["prev_bh"] = (tx_c, ty_c), float(p["bbox"][3])
        else:
            if p["score"] < conf:
                continue
            rec = _recover_track(p, [t for t in cam.tracks] + cam.dormant, used_tids)
            if rec is not None:
                if rec in cam.dormant:
                    cam.dormant.remove(rec)
                    cam.tracks.append(rec)
                tr = rec
                tr["bbox"], tr["t"] = p["bbox"], now
                tr["weak"] = 0
                tr["hits"] = tr.get("hits", 0) + 1
                tr["bg_shift_ema"] = 0.0
                tr["prev_pt"], tr["prev_bh"] = (tx_c, ty_c), float(p["bbox"][3])
                if p.get("app"):
                    tr["app"] = blend_app(tr.get("app"), p["app"], 0.75)
                if p.get("emb"):
                    tr["emb"] = p["emb"]
                _smooth_track_depth(tr, p, now)
            else:
                tr = {"tid": cam.next_tid, "bbox": p["bbox"], "t": now, "hits": 1, "weak": 0,
                      "app": p.get("app"), "emb": p.get("emb"), "depth": p.get("depth"),
                      "prev_pt": (tx_c, ty_c), "prev_bh": float(p["bbox"][3]),
                      "d_hist": [(p["depth"], float(p["bbox"][3]), now)] if p.get("depth") is not None else []}
                cam.next_tid += 1
                cam.tracks.append(tr)
            used_tids.add(tr["tid"])
        p["tid"] = tr["tid"]
        out.append(p)
    return out


def build_dets(pose_res, seg_res, H, conf, show_objects, want_outline, cam, now, img=None, depth_map=None, pose=None):
    sp, others = seg_dets(seg_res, min(conf, LOW_CONF), show_objects, want_outline) if seg_res is not None else ([], [])
    if STRONG_SEG:
        for j, d in enumerate(sp):
            if d["score"] >= STRONG_SCORE:
                d["seg_id"] = j
    people = pose_people(pose_res, H, min(conf, LOW_CONF), [d["bbox"] for d in sp if d.get("seg_id") is not None])
    if seg_res is not None:
        others = [o for o in others if o["score"] >= conf]
        cam.seg_people, cam.seg_t, cam.seg_kp = sp, now, {}
        pairs = match_boxes(people, sp)
        matched, matched_pose = set(), set()
        for i, j in pairs:
            matched.add(j)
            matched_pose.add(i)
            cam.seg_kp[j] = people[i]["kp"]
            if sp[j]["outline"]:
                people[i]["outline"] = sp[j]["outline"]
            if sp[j].get("seg_id") is not None:
                people[i]["seg_id"], people[i]["sure"] = j, True
                people[i]["score"] = max(people[i]["score"], sp[j]["score"])
        if img is not None:
            # Drop low-confidence pose hallucinations that lack both clear face joints and segmentation mask agreement
            people = [
                p for i, p in enumerate(people)
                if i in matched_pose or p["score"] >= 0.62
                or sum(1 for k in p["kp"][:5] if k[2] > 0.32) >= 2
            ]
            # On real camera frames, seg-only detections without skeleton pose must clear a strict human bar (blocks clothes on chairs)
            extra_idx = {
                j for j, d in enumerate(sp)
                if j not in matched and (d.get("seg_id") is not None or (d["score"] >= max(conf, 0.86) and d["bbox"][3] >= d["bbox"][2] * 1.15))
            }
            # Re-index cached masks & pose joints together so intermediate warp_outline stays aligned
            kept_idx = [j for j in range(len(sp)) if j in matched or j in extra_idx]
            old_kp = cam.seg_kp
            cam.seg_people = [sp[j] for j in kept_idx]
            cam.seg_kp = {nj: old_kp[oj] for nj, oj in enumerate(kept_idx) if oj in old_kp}
            people += [dict(sp[j], sure=True) if sp[j].get("seg_id") is not None else sp[j] for j in sorted(extra_idx)]
        else:
            people += [d for j, d in enumerate(sp) if j not in matched and d["score"] >= max(conf, 0.68)]   # seen by segmentation only (strict threshold avoids cloth/furniture ghosts)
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
    people = dedupe_people(people)
    W = img.shape[1] if img is not None else 0
    if W > 0:
        # Filter low-confidence partial doorway/arm edge crops that lack torso keypoints and poison range
        cleaned = []
        for p in people:
            kp = p.get("kp")
            core_kp = sum(1 for idx in (5, 6, 11, 12) if kp and idx < len(kp) and kp[idx][2] > 0.35)
            bx, _, bw, _ = p["bbox"]
            at_edge = bx < W * 0.03 or (bx + bw) > W * 0.97
            if at_edge and core_kp < 2 and not p.get("sure") and p["score"] < max(conf, 0.56):
                continue
            cleaned.append(p)
        people = cleaned
    if depth_map is not None and W > 0:
        kept = []
        for p in people:
            fg, bg = sample_det_depth(depth_map, p, W, H)
            if fg is not None:
                p["depth"] = fg
            if bg is not None:
                p["depthBg"] = bg
            # Suppress flat wall / folded cloth seg-only ghosts that lack pose skeleton AND blend flat with background
            if not p.get("kp") and fg is not None and bg is not None and (bg - fg) < 0.28 and p["score"] < (0.75 if p.get("sure") else 0.88):
                continue
            kept.append(p)
        people = kept
    M, H_rot = None, None
    if img is not None and W >= 48 and H >= 48:
        excl = [p["bbox"] for p in people] + [t["bbox"] for t in cam.tracks]
        H_rot = rotation_homography(getattr(cam, "prev_pose", None), pose, W, H)
        M, cam.bg_static, cam.prev_gray, p0_f, p1_f = estimate_cam_motion(
            getattr(cam, "prev_gray", None), img, excl, W, H, return_pts=True, H_rot=H_rot
        )
        cam.pure_rot = bool(cam.bg_static) or verify_pure_rotation(p0_f, p1_f, H_rot, W)
        cam.prev_pose = pose if pose is not None else None
    else:
        cam.pure_rot = False
    for p in people:
        p["app"] = appearance(img, p)
    people = assign_ids(people, cam, conf, now, M=M, img=img, H_rot=H_rot)
    add_embeddings(people, img, cam)
    for p in people:
        p.pop("seg_id", None)
    return people + others


class Job:
    __slots__ = ("cam", "jpeg", "conf", "objects", "outline", "pose", "t_in", "event", "result")

    def __init__(self, cam, jpeg, conf, objects, outline, pose=None):
        self.cam, self.jpeg, self.conf, self.objects, self.outline, self.pose = cam, jpeg, conf, objects, outline, pose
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
        td = time.perf_counter()
        depth_out = {}
        if DEPTH_MODEL is not None:
            depth_idx = [
                k for k, j in enumerate(live)
                if (
                    ((self.cams[j.cam].n - 1) % DEPTH_EVERY == 0
                     and ((pose_out[k] and len(pose_out[k].boxes) > 0) or (k in seg_out and len(seg_out[k].boxes) > 0)))
                    or (j.pose is not None and self.cams[j.cam].anchor_wants_depth(j.pose, now))
                )
            ]
            if depth_idx:
                d_maps = DEPTH_MODEL.predict_batch([imgs[k] for k in depth_idx])
                depth_out = dict(zip(depth_idx, d_maps))
        t2 = time.perf_counter()
        infer_ms = (td - t1) * 1000.0
        depth_ms = (t2 - td) * 1000.0
        decode_ms = (t1 - t0) * 1000.0
        for k, j in enumerate(live):
            tp = time.perf_counter()
            H, W = imgs[k].shape[:2]
            dets = build_dets(pose_out[k], seg_out.get(k), H, j.conf, j.objects, j.outline, self.cams[j.cam], now, imgs[k], depth_map=depth_out.get(k), pose=j.pose)
            pose_fix = self.cams[j.cam].anchor_step(imgs[k], dets, j.pose, depth_out.get(k), now) if j.pose else None
            drift = self.cams[j.cam].proof.step(imgs[k], [d["bbox"] for d in dets if d.get("cls") == "person"], j.pose, j.t_in) if (j.pose and self.cams[j.cam].proof) else None
            post_ms = (time.perf_counter() - tp) * 1000.0
            res_obj = {
                "ready": True, "device": DEVICE_NAME, "cuda": STATE["cuda"], "w": W, "h": H,
                "ms": round(infer_ms + depth_ms, 1), "seg": k in seg_out, "depth": k in depth_out,
                "bgStatic": bool(getattr(self.cams[j.cam], "bg_static", False)),
                "pureRot": bool(getattr(self.cams[j.cam], "pure_rot", False)),
                "batch": len(live), "dets": dets,
                "timing": {"queue": round((t0 - j.t_in) * 1000.0, 1), "decode": round(decode_ms, 1),
                           "infer": round(infer_ms, 1), "depth": round(depth_ms, 1), "post": round(post_ms, 1)},
            }
            if pose_fix is not None:
                res_obj["poseFix"] = pose_fix
            if drift is not None:
                res_obj["drift"] = drift
            j.finish(res_obj)
        STATE["frames"] += len(live)
        a = 0.15
        STATE["ms_ema"] = (infer_ms + depth_ms) if STATE["frames"] == len(live) else (1 - a) * STATE["ms_ema"] + a * (infer_ms + depth_ms)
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
            anchors = {cid: cs.anchor.status() for cid, cs in BATCHER.cams.items() if cs.anchor is not None}
            return self._send_json(200, dict(STATE, ms_ema=round(STATE["ms_ema"], 1), batch_ema=round(STATE["batch_ema"], 2),
                                             survey=SURVEY.status() if SURVEY else None, anchors=anchors))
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
        run, aR, aC = qs.get("run", [""])[0][:80], nums("aR", 9), nums("aC", 3)      # the same moment in the phone's own tracking
        own = (run, aR, aC) if run and aR and aC else None
        if path == "/survey/frame":
            if not (K and R and C):
                return self._send_json(400, {"error": "K, R and C are needed"})
            own = (own,) if own and hasattr(SURVEY, "glue") else ()
            r = SURVEY.add_frame(img, K, np.array(R).reshape(3, 3), C, *own)
            return self._send_json(200, dict(r, **SURVEY.status()))
        fov = nums("fov", 1)
        t0 = time.perf_counter()
        kw = {}
        if hasattr(SURVEY, "glue"):
            pr, pc, up = nums("pR", 9), nums("pC", 3), nums("up", 3)
            kw = {"prior": {"R": pr, "C": pc} if pr and pc else None, "up": up, "track": own}
        r = SURVEY.relocalize(img, K=K, fov=fov[0] if fov else None, **kw)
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
        try:
            pose = json.loads(qs["pose"][0]) if "pose" in qs and qs["pose"] else None
        except (ValueError, TypeError):
            pose = None
        job = Job(cam=qs.get("cam", ["?"])[0][:40], jpeg=body, conf=conf,
                  objects=qs.get("objects", ["0"])[0] in ("1", "true"),
                  outline=qs.get("outline", ["1"])[0] not in ("0", "false"),
                  pose=pose)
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
        want = os.environ.get("EYE_SURVEY_FEATURES", "auto").lower()       # auto | room (learned matching, GPU) | sift | disk
        if want in ("auto", "room") and pick_device()[2]:
            try:
                from room_map import RoomMap
                SURVEY = RoomMap(os.path.join(os.environ.get("EYE_DATA") or os.path.join(ROOT, "data"), "survey"))
            except Exception as exc:
                print(f"Learned room matching unavailable ({exc}); using SIFT.", flush=True)
        if SURVEY is None:
            SURVEY = survey.SurveyMap(os.path.join(os.environ.get("EYE_DATA") or os.path.join(ROOT, "data"), "survey"), features="disk" if want == "disk" else "sift")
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
