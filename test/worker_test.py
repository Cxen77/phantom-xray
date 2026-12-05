"""Run: .venv/bin/python test/worker_test.py   (needs numpy + opencv only, no models or GPU)"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import gpu_worker as W  # noqa: E402

fails = 0


def ok(cond, msg):
    global fails
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails += 1


class T:  # tensor-like: .cpu().numpy()
    def __init__(self, a):
        self.a = np.asarray(a, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self.a

    def __len__(self):
        return len(self.a)


class Boxes:
    def __init__(self, xyxy, conf, cls=None):
        self.xyxy, self.conf = T(xyxy), T(conf)
        self.cls = T(cls if cls is not None else [0] * len(conf))

    def __len__(self):
        return len(self.conf)


class Kp:
    def __init__(self, data):
        self.data = T(data)


class Masks:
    def __init__(self, xy):
        self.xy = xy


class PoseRes:
    def __init__(self, boxes, kps):
        self.boxes, self.keypoints = boxes, Kp(kps)


class SegRes:
    def __init__(self, boxes, masks):
        self.boxes, self.masks, self.names = boxes, Masks(masks), {0: "person"}


def standing_kp(x, y, h):
    """17 COCO keypoints of a person standing with feet at (x, y + h)."""
    pts = [(0, 0.06), (-0.02, 0.05), (0.02, 0.05), (-0.04, 0.06), (0.04, 0.06), (-0.1, 0.18), (0.1, 0.18),
           (-0.13, 0.33), (0.13, 0.33), (-0.14, 0.47), (0.14, 0.47), (-0.07, 0.52), (0.07, 0.52),
           (-0.07, 0.74), (0.07, 0.74), (-0.07, 0.97), (0.07, 0.97)]
    return [[x + dx * h, y + dy * h, 0.9] for dx, dy in pts]


# 1. stale frames are dropped, only the newest frame per camera waits
b = W.Batcher()
j1, j2, j3 = W.Job("a", b"1", 0.3, False, True), W.Job("a", b"2", 0.3, False, True), W.Job("b", b"3", 0.3, False, True)
b.submit(j1)
b.submit(j2)
b.submit(j3)
ok(j1.event.is_set() and j1.result.get("dropped"), "older frame from the same camera is answered as dropped")
jobs = b.take()
ok(sorted(j.cam for j in jobs) == ["a", "b"] and any(j is j2 for j in jobs), "batch holds the newest frame of every camera")

# 2. outline from the last segmentation is moved onto the new pose box
ol = W.remap_outline([[10, 10], [20, 10], [20, 30]], [10, 10, 10, 20], [110, 60, 20, 40])
ok(ol == [[110.0, 60.0], [130.0, 60.0], [130.0, 100.0]], "outline remapped to the new box")

# 3. build_dets: pose is the main detector; segmentation adds outlines and people pose missed
H = 480
kpA = standing_kp(200, 100, 300)
pose = PoseRes(Boxes([[150, 95, 250, 400]], [0.8]), [kpA])
mask = np.array([[160, 100], [240, 100], [245, 250], [235, 398], [165, 398], [155, 250]], dtype=np.float32)
mask_b = np.array([[400, 200], [440, 200], [445, 300], [400, 300], [398, 250]], dtype=np.float32)
seg = SegRes(Boxes([[155, 98, 248, 399], [398, 200, 446, 300]], [0.9, 0.7]), [mask, mask_b])
cam = W.CamState()
now = time.time()
d = W.build_dets(pose, seg, H, 0.35, False, True, cam, now)
people = [x for x in d if x["cls"] == "person"]
withkp = [x for x in people if x["kp"]]
ok(len(people) == 2 and len(withkp) == 1, f"pose person + segmentation-only person ({len(people)} people)")
ok(withkp and withkp[0]["outline"] and len(withkp[0]["outline"]) >= 5, "pose person gets the mask outline")
ok(withkp and withkp[0]["foot"] and not withkp[0]["footEst"], "foot point from real ankles")

# 4. next frame without segmentation: cached outline is reused and moved with the person
pose2 = PoseRes(Boxes([[170, 95, 270, 400]], [0.8]), [standing_kp(220, 100, 300)])
d2 = W.build_dets(pose2, None, H, 0.35, False, True, cam, now + 0.05)
p2 = [x for x in d2 if x["kp"]]
xs = [p[0] for p in p2[0]["outline"]] if p2 and p2[0]["outline"] else []
ok(p2 and xs and min(xs) >= 174.5 and max(xs) <= 265.5 and min(xs) < 176 and max(xs) > 264, "pose-only frame reuses the cached outline, shifted to the new box")
ok(any(x.get("carried") for x in d2), "segmentation-only person carried over for a short time")
d3 = W.build_dets(pose2, None, H, 0.35, False, True, cam, now + 1.0)
ok(not any(x.get("carried") for x in d3) and all(x["outline"] for x in d3), "old cache expires; outline falls back to the pose shape")

# 4b. the outline follows the body between segmentation frames: a raised arm drags its own part of the shape
kp0 = standing_kp(200, 100, 300)
kp1 = [k[:] for k in kp0]
kp1[10] = [kp0[10][0] + 60, kp0[10][1] - 120, 0.9]   # right wrist goes up and out
kp1[8] = [kp0[8][0] + 30, kp0[8][1] - 50, 0.9]       # right elbow follows
hand, foot_pt, head = [kp0[10][0] + 6, kp0[10][1]], [kp0[15][0] - 5, kp0[15][1] + 8], [kp0[0][0], kp0[0][1] - 15]
wo = W.warp_outline([hand, foot_pt, head], kp0, kp1, [150, 95, 100, 305], [150, 95, 100, 305])
ok(wo[0][0] - hand[0] > 35 and hand[1] - wo[0][1] > 70, f"outline near the hand follows the hand ({wo[0]})")
ok(abs(wo[1][0] - foot_pt[0]) < 4 and abs(wo[1][1] - foot_pt[1]) < 4 and abs(wo[2][1] - head[1]) < 8, "outline at the foot and head stays put")
ok(W.warp_outline([[10, 10], [20, 10], [20, 30]], None, kp1, [10, 10, 10, 20], [110, 60, 20, 40]) == [[110.0, 60.0], [130.0, 60.0], [130.0, 100.0]],
   "without joints the outline falls back to moving with the box")

# 5. low-confidence pose detections are rejected
d4 = W.build_dets(PoseRes(Boxes([[150, 95, 250, 400]], [0.2]), [kpA]), None, H, 0.35, False, True, W.CamState(), now)
ok(len(d4) == 0, "detections under the confidence threshold are dropped")

# 6. per-camera ids: stable while a person moves, weak detections continue a track, appearance signature
cam6 = W.CamState()
img = np.zeros((480, 640, 3), dtype=np.uint8)
img[:, :320] = (0, 0, 220)      # left half red, right half blue
img[:, 320:] = (220, 0, 0)
ids, t6 = [], now + 10
for k, sc in enumerate([0.8, 0.8, 0.8, 0.22, 0.8]):   # 4th frame: confidence dips under the threshold
    x = 100 + k * 12
    dd = W.build_dets(PoseRes(Boxes([[x, 95, x + 100, 400]], [sc]), [standing_kp(x + 50, 100, 300)]), None, H, 0.35, False, False, cam6, t6 + k * 0.05, img)
    ids.append(dd[0]["tid"] if dd else None)
ok(ids[0] is not None and len(set(ids)) == 1, f"one person keeps one camera id through a confidence dip ({ids})")
two = W.build_dets(PoseRes(Boxes([[60, 95, 160, 400], [420, 95, 520, 400]], [0.8, 0.8]), [standing_kp(110, 100, 300), standing_kp(470, 100, 300)]),
                   None, H, 0.35, False, False, W.CamState(), t6, img)
a0, a1 = two[0]["app"], two[1]["app"]
ok(two[0]["tid"] != two[1]["tid"] and a0 and a1 and len(a0) == 24 and sum(min(u, v) for u, v in zip(a0, a1)) < 20,
   "two people get different ids and clearly different colour signatures")
ok(W.build_dets(PoseRes(Boxes([[150, 95, 250, 400]], [0.2]), [kpA]), None, H, 0.35, False, True, W.CamState(), now) == [], "a weak detection alone still starts nothing")

# 7. optional learned re-identification model (ONNX): a tiny stand-in network exported here checks the plumbing
try:
    import tempfile
    import torch
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 16, 4, stride=4), torch.nn.ReLU(), torch.nn.AvgPool2d((16, 8)), torch.nn.Flatten(),
                              torch.nn.Linear(256, 256))
    onnx_path = os.path.join(tempfile.mkdtemp(), "reid.onnx")
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
      torch.onnx.export(net.eval(), torch.zeros(1, 3, 256, 128), onnx_path, input_names=["x"], output_names=["f"],
                        dynamic_axes={"x": {0: "n"}, "f": {0: "n"}}, dynamo=False)
    have_torch = True
except Exception as exc:   # torch / onnx exporter missing: skip, the worker runs without a re-ID model
    print(f"SKIP re-identification test ({exc})")
    have_torch = False
if have_torch:
    W.REID = W.ReID(onnx_path)
    cam7 = W.CamState()
    rng = np.random.default_rng(5)
    img7 = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    img7[:, :320] = cv2.GaussianBlur(img7[:, :320], (0, 0), 6)       # the two people look different
    seq = []
    for k in range(6):
        cam7.n = k
        dd = W.build_dets(PoseRes(Boxes([[60, 95, 160, 400], [420, 95, 520, 400]], [0.8, 0.8]), [standing_kp(110, 100, 300), standing_kp(470, 100, 300)]),
                          None, H, 0.35, False, False, cam7, t6 + 1 + k * 0.05, img7)
        seq.append(dd)
    e0, e1 = np.array(seq[-1][0]["emb"]), np.array(seq[-1][1]["emb"])
    first = np.array(seq[0][0]["emb"])
    ok(len(e0) == 64 and abs(np.linalg.norm(e0) - 1) < 0.01, "re-ID model gives each person a 64-number unit vector")
    ok(float(e0 @ first) > 0.99 and float(e0 @ e1) < float(e0 @ first) - 0.02, f"same person keeps the same vector, the other person differs (same {e0 @ first:.3f}, other {e0 @ e1:.3f})")
    ok(len(cam7.emb) == 2, "vectors are cached per camera track and reused between recomputations")
    W.REID = None
    ok("emb" not in W.build_dets(PoseRes(Boxes([[60, 95, 160, 400]], [0.8]), [standing_kp(110, 100, 300)]), None, H, 0.35, False, False, W.CamState(), t6, img7)[0],
       "without a re-ID model no vector is sent (colour signature only)")

# 8. Metric depth map sampling ignores wall bleed and suppresses flat seg-only cloth ghosts
dmap = np.full((H, 640), 3.55, dtype=np.float32)
dmap[115:360, 165:235] = 1.45     # foreground torso
dmap[200:240, 235:250] = 0.80     # stretched arm/hand
dmap[120:320, 420:520] = 3.45     # flat background wall/cloth
seg8 = SegRes(Boxes([[420, 120, 520, 320]], [0.71]), [np.array([[420, 120], [520, 120], [520, 320], [420, 320]], dtype=np.float32)])
d8 = W.build_dets(PoseRes(Boxes([[150, 95, 250, 400]], [0.82]), [standing_kp(200, 100, 300)]),
                  seg8, H, 0.35, False, False, W.CamState(), t6 + 20, img, depth_map=dmap)
ok(len(d8) == 1 and d8[0].get("depth") is not None and abs(d8[0]["depth"] - 1.45) < 0.12 and (d8[0].get("depthBg") or 0) > 2.8,
   f"metric depth samples torso cleanly and suppresses flat cloth ghost (count={len(d8)}, depth={d8 and d8[0].get('depth')}, bg={d8 and d8[0].get('depthBg')})")

# 9. Dormant appearance recovery keeps the same tid across a 3.2s turn-away gap and zero-IoU pan
cam9 = W.CamState()
img9 = np.zeros((H, 640, 3), dtype=np.uint8)
img9[:, :] = (20, 180, 30)   # vivid green shirt colour signature across pan positions
tid_init = None
for k in range(4):
    dd = W.build_dets(PoseRes(Boxes([[80, 95, 180, 400]], [0.85]), [standing_kp(130, 100, 300)]),
                      None, H, 0.35, False, False, cam9, t6 + 30 + k * 0.1, img9)
    tid_init = dd[0]["tid"]
# 3.2s gap (> TRACK_KEEP_S=1.8s), person reappears on opposite side of frame
dd_back = W.build_dets(PoseRes(Boxes([[420, 95, 520, 400]], [0.85]), [standing_kp(470, 100, 300)]),
                       None, H, 0.35, False, False, cam9, t6 + 33.5, img9)
ok(tid_init == 1 and len(dd_back) == 1 and dd_back[0]["tid"] == 1,
   f"dormant appearance memory restores same tid after 3.2s turn-away (init={tid_init}, recovered={dd_back and dd_back[0]['tid']})")

# 10. BoT-SORT sparse optical-flow CMC preserves tid across a fast pan + 20s turn-away + edge crop filter
cam10 = W.CamState()
rng10 = np.random.default_rng(17)
bg_pan = rng10.integers(0, 220, (H, 900, 3), dtype=np.uint8)
for gy in range(20, H - 20, 40):
    for gx in range(20, 880, 60):
        cv2.rectangle(bg_pan, (gx, gy), (gx + 16, gy + 16), (int(gx % 255), 200, int((gy * 2) % 255)), -1)
f0 = bg_pan[:, 0:640].copy()
cv2.rectangle(f0, (320, 140), (420, 360), (20, 180, 30), -1)
for k in range(3):
    dd0 = W.build_dets(PoseRes(Boxes([[320, 95, 420, 400]], [0.85]), [standing_kp(370, 100, 300)]),
                       None, H, 0.35, False, False, cam10, t6 + 50 + k * 0.1, f0)
# Simulate a rapid 140 px pan (box shifts 320..420 -> 180..280 -> zero original IoU)
f1 = bg_pan[:, 140:780].copy()
cv2.rectangle(f1, (180, 140), (280, 360), (20, 180, 30), -1)
dd_pan = W.build_dets(PoseRes(Boxes([[180, 95, 280, 400]], [0.85]), [standing_kp(230, 100, 300)]),
                      None, H, 0.35, False, False, cam10, t6 + 50.35, f1)
# Also verify 20s turn-away keeps tid=1 (< DORMANT_KEEP_S=45s) and partial low-conf left-edge ghost is dropped
kp_edge = [[0, 0, 0.1] for _ in range(17)]
dd_edge = W.build_dets(PoseRes(Boxes([[2, 120, 50, 340]], [0.49]), [kp_edge]),
                       None, H, 0.35, False, False, cam10, t6 + 71.0, f1)
dd_back20 = W.build_dets(PoseRes(Boxes([[180, 95, 280, 400]], [0.85]), [standing_kp(230, 100, 300)]),
                         None, H, 0.35, False, False, cam10, t6 + 71.5, f1)
ok(len(dd_pan) == 1 and dd_pan[0]["tid"] == 1 and len(dd_edge) == 0 and len(dd_back20) == 1 and dd_back20[0]["tid"] == 1,
   f"BoT-SORT optical-flow CMC + 20s turn-away + edge ghost filter passed (pan_tid={dd_pan and dd_pan[0]['tid']}, edge_n={len(dd_edge)}, back20_tid={dd_back20 and dd_back20[0]['tid']})")

# 11. Temporal depth spike guard rejects sudden wall bleed when box scale stays constant + OSNet Re-ID check
cam11 = W.CamState()
dmap_calm = np.full((H, 640), 1.80, dtype=np.float32)
dmap_spike = np.full((H, 640), 2.95, dtype=np.float32)
depths11 = []
for k in range(5):
    dm = dmap_spike if k == 4 else dmap_calm
    d11 = W.build_dets(PoseRes(Boxes([[150, 95, 250, 400]], [0.85]), [standing_kp(200, 100, 300)]),
                       None, H, 0.35, False, False, cam11, t6 + 80 + k * 0.15, img, depth_map=dm)
    depths11.append(d11[0].get("depth"))
reid_real = W.load_reid()
reid_ok = True if reid_real is None else (len(reid_real.embed(img, [[150, 95, 250, 400]])[0] or []) == 64)
ok(abs(depths11[-1] - 1.80) < 0.15 and reid_ok,
   f"temporal depth smoother rejects sudden wall spike at constant scale (depths={depths11}, osnet_loaded={reid_real is not None})")

print(f"\n{fails} FAILED" if fails else "\nall worker tests passed")
sys.exit(1 if fails else 0)
