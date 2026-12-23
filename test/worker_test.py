"""Run: .venv/bin/python test/worker_test.py   (needs numpy + opencv only, no models or GPU)"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "worker"))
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

# 12. Anti-cloth gating rejects sleeveless/headless chair cloth poses & seg-only coats on live images, keeping seated people
cam12 = W.CamState()
kp_cloth = [[0, 0, 0.1] for _ in range(17)]
for j, (kx, ky, kc) in [(5, (180, 160, 0.55)), (6, (220, 160, 0.55)), (7, (175, 220, 0.50)), (8, (225, 220, 0.50)),
                        (11, (185, 270, 0.52)), (12, (215, 270, 0.52)), (9, (170, 250, 0.45))]:
    kp_cloth[j] = [kx, ky, kc]   # headless hanging jacket / shirt on chair
kp_upside = standing_kp(200, 100, 300)
kp_upside[11][1], kp_upside[12][1] = 110.0, 110.0   # hips impossibly above shoulders (154)
kp_seated = [[200, 125, 0.85], [194, 120, 0.8], [206, 120, 0.8], [186, 125, 0.7], [214, 125, 0.7],
             [170, 165, 0.85], [230, 165, 0.85], [160, 220, 0.7], [240, 220, 0.7],
             [165, 250, 0.6], [235, 250, 0.6], [178, 260, 0.8], [222, 260, 0.8],
             [175, 330, 0.5], [225, 330, 0.5], [0, 0, 0.1], [0, 0, 0.1]]
mask_coat = np.array([[420, 140], [500, 140], [505, 310], [415, 310]], dtype=np.float32)
pose12 = PoseRes(Boxes([[150, 110, 250, 310], [150, 95, 250, 400], [150, 110, 250, 360]], [0.60, 0.65, 0.74]),
                 [kp_cloth, kp_upside, kp_seated])
seg12 = SegRes(Boxes([[415, 140, 505, 310]], [0.76]), [mask_coat])
d12 = W.build_dets(pose12, seg12, H, 0.35, False, True, cam12, t6 + 90.0, img)
# Next frame without seg should NOT resurrect the filtered seg-only coat either
d12_next = W.build_dets(PoseRes(Boxes([[150, 110, 250, 360]], [0.74]), [kp_seated]), None, H, 0.35, False, True, cam12, t6 + 90.06, img)
ok(len(d12) == 1 and d12[0]["score"] == 0.74 and len(d12_next) == 1,
   f"cloth/upside-down/seg-only coat rejected on live image while seated person kept (n1={len(d12)}, n2={len(d12_next)})")

# 13. OnlineAnchor single-phone RGB-D loop closure recovers injected ARCore yaw + XY drift
from online_slam import OnlineAnchor
rng13 = np.random.default_rng(42)
tex_wall = np.full((700, 900, 3), 235, dtype=np.uint8)
for k in range(140):
    # Keep each landmark compact (~20-55px) and locally unique so ORB descriptors aren't periodic
    c0 = rng13.integers([30, 30], [860, 660])
    poly = c0 + rng13.integers(-28, 29, size=(int(rng13.integers(3, 6)), 2))
    col = tuple(int(c) for c in rng13.integers(15, 195, 3))
    cv2.fillPoly(tex_wall, [poly], col)
    cv2.polylines(tex_wall, [poly], True, (20, 20, 20), 2)
    if k % 3 == 0:
        cv2.line(tex_wall, tuple(int(v) for v in c0 - [18, 0]), tuple(int(v) for v in c0 + [18, 12]), (245, 245, 245), 2)

def render_wall_view(R_cam, C_cam, fx=520.0, fy=520.0, cx=320.0, cy=240.0, W_img=640, H_img=480):
    # Wall at X = 2.6m: texture (sx, sy) -> world [2.6, (sx - 450)/200, 1.5 - (sy - 350)/200]
    K3 = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]], dtype=np.float64)
    A_w = np.array([[0.0, 0.0, 2.6], [1.0 / 200.0, 0.0, -450.0 / 200.0], [0.0, -1.0 / 200.0, 1.5 + 350.0 / 200.0]], dtype=np.float64)
    t = (-R_cam @ C_cam).reshape(3, 1)
    H_tex_to_img = K3 @ np.hstack([R_cam, t]) @ np.vstack([A_w, [[0.0, 0.0, 1.0]]])
    frame = cv2.warpPerspective(tex_wall, H_tex_to_img, (W_img, H_img), flags=cv2.INTER_LINEAR, borderValue=(210, 210, 210))
    # Exact metric depth Z_cam for wall X = 2.6m at every pixel
    xs, ys = np.meshgrid(np.arange(W_img, dtype=np.float64), np.arange(H_img, dtype=np.float64))
    rays_c = np.stack([(xs - cx) / fx, (ys - cy) / fy, np.ones_like(xs)], axis=-1)
    rays_w = rays_c @ R_cam   # since R^T @ ray_c
    z_depth = (2.6 - C_cam[0]) / np.maximum(0.05, rays_w[..., 0])
    return frame, z_depth.astype(np.float32)

def rz(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]], dtype=np.float64)

R_base = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=np.float64)   # looking along +X
C_kf = np.array([0.0, 0.0, 1.5], dtype=np.float64)
img_kf, dm_kf = render_wall_view(R_base, C_kf)
anchor = OnlineAnchor(min_age_s=3.0)
pose_kf = {"K": [520.0, 520.0, 320.0, 240.0], "R": R_base.ravel().tolist(), "C": C_kf.tolist(), "turnRate": 0.0}
fix0 = anchor.step(img_kf, [], pose_kf, depth_map=dm_kf, now=100.0)
# Camera moves slightly in real world (C_true, R_true), while ARCore drifts +0.65m X, -0.45m Y, +8 deg yaw
R_true = R_base @ rz(-2.0)
C_true = np.array([0.12, 0.08, 1.5], dtype=np.float64)
img_later, _ = render_wall_view(R_true, C_true)
R_drift = R_true @ rz(-8.0)   # camera forward drifted +8 deg CCW in XY (so R_cam = R_true @ Rz(-8))
C_drift = C_true + np.array([0.65, -0.45, 0.0], dtype=np.float64)
pose_drift = {"K": [520.0, 520.0, 320.0, 240.0], "R": R_drift.ravel().tolist(), "C": C_drift.tolist(), "turnRate": 0.0}
fix1 = anchor.step(img_later, [], pose_drift, depth_map=None, now=104.0)   # 1st observation -> arms 2-frame agreement
fix2 = anchor.step(img_later, [], pose_drift, depth_map=None, now=104.2)   # 2nd confirming frame -> returns damped correction
if fix2:
    cs, sn = np.cos(fix2["dtheta"]), np.sin(fix2["dtheta"])
    cx_new = cs * C_drift[0] - sn * C_drift[1] + fix2["dx"]
    cy_new = sn * C_drift[0] + cs * C_drift[1] + fix2["dy"]
    # Invert 0.45 damping to check full recovered pose & forward vector direction
    err_before = float(np.hypot(C_drift[0] - C_true[0], C_drift[1] - C_true[1]))
    err_step = float(np.hypot(cx_new - C_true[0], cy_new - C_true[1]))
    cx_full = C_drift[0] + (cx_new - C_drift[0]) / 0.45
    cy_full = C_drift[1] + (cy_new - C_drift[1]) / 0.45
    err_full = float(np.hypot(cx_full - C_true[0], cy_full - C_true[1]))
    yaw_full_deg = float(np.degrees(fix2["dtheta"]) / 0.45)
    # Rotating R_drift.T[:2,:2] (world forward) by +yaw_full_deg must align back onto R_true[2][:2]
    c_f, s_f = np.cos(np.radians(yaw_full_deg)), np.sin(np.radians(yaw_full_deg))
    fx_d, fy_d = R_drift[2, 0], R_drift[2, 1]
    fwd_err = float(np.hypot((c_f * fx_d - s_f * fy_d) - R_true[2, 0], (s_f * fx_d + c_f * fy_d) - R_true[2, 1]))
else:
    err_before = err_step = err_full = fwd_err = 99.0
    yaw_full_deg = 0.0
ok(len(anchor.keyframes) == 1 and fix0 is None and fix1 is None and fix2 is not None
   and fix2["inliers"] >= 24 and err_full < 0.12 and abs(yaw_full_deg + 8.0) < 1.2 and fwd_err < 0.02 and err_step < err_before,
   f"OnlineAnchor RGB-D loop closure recovered ARCore drift cleanly (inl={fix2 and fix2['inliers']}, err_full={err_full:.3f}m, yaw={yaw_full_deg:.2f}deg, fwd_err={fwd_err:.4f})")

# 14. Pure-rotation homography verifier (H_rot = K * R_rel * K^-1) + sceneStatic lock + 30s scale-invariant depth
cam14 = W.CamState()
R_p0 = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=np.float64)
R_p1 = R_p0 @ rz(-10.0)   # pure +10 deg pan around optical center (C unchanged in reality)
C_fixed = np.array([0.0, 0.0, 1.5], dtype=np.float64)
f_rot0, _ = render_wall_view(R_p0, C_fixed)
f_rot1, _ = render_wall_view(R_p1, C_fixed)
# Overlay a stationary seated torso in front of the scene rotated via exact same view transform
p_rot0 = {"K": [520.0, 520.0, 320.0, 240.0], "R": R_p0.ravel().tolist(), "C": C_fixed.tolist(), "turnRate": 0.0}
p_rot1 = {"K": [520.0, 520.0, 320.0, 240.0], "R": R_p1.ravel().tolist(), "C": [0.35, -0.25, 1.5], "turnRate": 28.0}
dm_18 = np.full((H, 640), 1.80, dtype=np.float32)
dm_bad = np.full((H, 640), 0.67, dtype=np.float32)
kp_sit0 = standing_kp(340, 140, 240)
# Project frame 0 torso into frame 1 cleanly using pure rotation R_p1 @ R_p0^T
K3_14 = np.array([[520.0, 0, 320.0], [0, 520.0, 240.0], [0, 0, 1.0]], dtype=np.float64)
H_01 = K3_14 @ (R_p1 @ R_p0.T) @ np.linalg.inv(K3_14)
def warp_kp(kps, Hm):
    out_k = []
    for kx, ky, kc in kps:
        q = Hm @ np.array([kx, ky, 1.0], dtype=np.float64)
        out_k.append([round(float(q[0] / q[2]), 1), round(float(q[1] / q[2]), 1), kc])
    return out_k
def box_from_kp(kps):
    xs = [k[0] for k in kps if k[2] > 0.3]
    ys = [k[1] for k in kps if k[2] > 0.3]
    return [min(xs) - 18, min(ys) - 15, max(xs) + 18, max(ys) + 15]
kp_sit1 = warp_kp(kp_sit0, H_01)
for k in range(3):
    W.build_dets(PoseRes(Boxes([box_from_kp(kp_sit0)], [0.88]), [kp_sit0]), None, H, 0.35, False, False, cam14, t6 + 110 + k * 0.1, f_rot0, depth_map=dm_18, pose=p_rot0)
d14_rot = W.build_dets(PoseRes(Boxes([box_from_kp(kp_sit1)], [0.88]), [kp_sit1]), None, H, 0.35, False, False, cam14, t6 + 110.35, f_rot1, depth_map=dm_18, pose=p_rot1)
# 6s later (> old 2.5s cap), spurious 0.67m depth arrives at constant torso span -> d_ref blocks it cleanly
d14_6s = W.build_dets(PoseRes(Boxes([box_from_kp(kp_sit1)], [0.88]), [kp_sit1]), None, H, 0.35, False, False, cam14, t6 + 116.5, f_rot1, depth_map=dm_bad, pose=p_rot1)
ok(cam14.pure_rot and d14_rot and d14_rot[0].get("sceneStatic") and d14_6s and abs((d14_6s[0].get("depth") or 0) - 1.80) < 0.22,
   f"pureRot homography + sceneStatic + 30s scale-invariant depth passed (pureRot={cam14.pure_rot}, sceneStatic={d14_rot and d14_rot[0].get('sceneStatic')}, depth_6s={d14_6s and d14_6s[0].get('depth')})")

print(f"\n{fails} FAILED" if fails else "\nall worker tests passed")
sys.exit(1 if fails else 0)
