"""Run: .venv/bin/python test/survey_test.py   (numpy + opencv only)
Renders a textured room from known camera positions, builds the survey map, then checks that a new camera
(different place, unknown lens) finds its position, direction and lens angle from one picture."""
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import survey as S  # noqa: E402

fails = 0


def ok(cond, msg):
    global fails
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails += 1


W, H = 640, 480
rng = np.random.default_rng(3)


def texture(seed, tw=900, th=420):
    r = np.random.default_rng(seed)
    img = np.zeros((th, tw), np.float32)
    for s in (3, 9, 27):                                   # noise at several scales: corners and blobs at every size
        n = r.random((th // s + 2, tw // s + 2)).astype(np.float32)
        img += cv2.resize(n, (tw, th), interpolation=cv2.INTER_CUBIC) * (s / 27.0 + 0.3)
    img = cv2.normalize(img, None, 0, 200, cv2.NORM_MINMAX)
    for _ in range(60):
        c = (int(r.integers(0, tw)), int(r.integers(0, th)))
        cv2.ellipse(img, c, (int(r.integers(6, 30)), int(r.integers(6, 30))), float(r.integers(0, 180)), 0, 360,
                    float(r.integers(0, 255)), -1)
    for _ in range(25):
        p = (int(r.integers(0, tw)), int(r.integers(0, th)))
        cv2.rectangle(img, p, (p[0] + int(r.integers(8, 50)), p[1] + int(r.integers(8, 50))), float(r.integers(0, 255)), -1)
    return cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_GRAY2BGR)


# walls: origin (bottom-left), horizontal axis, width, height
WALLS = [
    {"O": [-4, 6, 0], "U": [1, 0, 0], "w": 8, "h": 3},     # back wall
    {"O": [-4, 2.5, 0], "U": [0, 1, 0], "w": 3.5, "h": 3},  # left wall
    {"O": [4, 6, 0], "U": [0, -1, 0], "w": 3.5, "h": 3},   # right wall
    {"O": [-1.2, 4.2, 0], "U": [1, -0.2, 0], "w": 1.6, "h": 1.1},  # a cupboard standing in the room
]
for i, wl in enumerate(WALLS):
    wl["tex"] = texture(10 + i)


def look_at(C, T):
    C, T = np.array(C, float), np.array(T, float)
    f = T - C
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    return np.vstack([r, d, f])                             # rows: camera axes in world  (= cam <- world)


def render(C, T, fov):
    K = S.kmat(S.k_from_fov(W, H, fov))
    R = look_at(C, T)
    t = -R @ np.array(C, float)
    img = np.full((H, W, 3), 90, np.uint8)
    order = []
    for wl in WALLS:
        O, U = np.array(wl["O"], float), np.array(wl["U"], float)
        U /= np.linalg.norm(U)
        corners = [O, O + U * wl["w"], O + U * wl["w"] + [0, 0, wl["h"]], O + [0, 0, wl["h"]]]
        depths = [(R @ c + t)[2] for c in corners]
        if min(depths) < 0.1:
            continue
        order.append((-np.mean(depths), wl, O, U))
    for _, wl, O, U in sorted(order, key=lambda o: o[0]):
        th, tw = wl["tex"].shape[:2]
        # texture pixel (s, q) -> world O + U * s * w / tw + z * (1 - q / th) * h
        M = np.array([[U[0] * wl["w"] / tw, 0, O[0]], [U[1] * wl["w"] / tw, 0, O[1]],
                      [0, -wl["h"] / th, O[2] + wl["h"]], [0, 0, 1]])
        Hm = K @ np.hstack([R, t[:, None]]) @ M
        layer = cv2.warpPerspective(wl["tex"], Hm, (W, H), flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(np.full((th, tw), 255, np.uint8), Hm, (W, H))
        img[mask > 0] = layer[mask > 0]
    noise = rng.normal(0, 3, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8), K, R


def ang_err(R1, R2):
    c = (np.trace(np.asarray(R1) @ np.asarray(R2).T) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


root = tempfile.mkdtemp(prefix="eye-survey-")
m = S.SurveyMap(root)
ok(m.relocalize(np.zeros((H, W, 3), np.uint8)).get("error") == "no survey map yet", "relocalisation says so when there is no map")

# survey walk: a phone moves across the room looking around (poses known from AR tracking)
path = [((-2.0 + 0.55 * i, 0.4 + 0.12 * (i % 3), 1.45), (-1.5 + 0.5 * i + 0.6 * np.sin(i), 6, 1.2 + 0.2 * np.cos(i))) for i in range(9)]
path += [((-1.0, 1.0, 1.5), (-4, 4.5, 1.4)), ((1.0, 1.0, 1.5), (4, 4.5, 1.4)), ((0.0, 2.0, 1.6), (-1.5, 6, 1.0))]
t0 = time.time()
for C, T in path:
    img, K, R = render(C, T, 70)
    m.add_frame(img, (K[0, 0], K[1, 1], K[0, 2], K[1, 2]), R, C)
info = m.build()
t2 = time.time(); m.build(); rebuild_s = time.time() - t2
print(f"  map: {info} ({time.time() - t0:.1f} s incl. rendering)")
ok(rebuild_s < 2, f"building the map after the walk is quick ({rebuild_s:.2f} s)")
ok(info["points"] > 1500, f"survey builds a 3D map ({info['points']} points from {info['pairs']} image pairs)")

# map points lie on the real walls
P = m.points
def wall_dist(p):
    d = [abs(p[1] - 6) if -4 <= p[0] <= 4 else 9, abs(p[0] + 4) if 2.5 <= p[1] <= 6 else 9, abs(p[0] - 4) if 2.5 <= p[1] <= 6 else 9]
    n = np.array([0.2, 1, 0]) / np.linalg.norm([0.2, 1, 0])
    d.append(abs((p - np.array([-1.2, 4.2, 0])) @ n))
    return min(d)
dd = np.array([wall_dist(p) for p in P[:: max(1, len(P) // 2000)]])
ok(np.median(dd) < 0.03 and np.mean(dd < 0.1) > 0.9, f"map points sit on the walls (median {np.median(dd) * 100:.1f} cm off)")

# relocalise new cameras: unknown lens, places the survey never stood
cases = [((0.6, 1.4, 1.2), (1.0, 6, 1.6), 62, "new place, narrower lens"),
         ((-1.6, 0.2, 1.7), (-0.5, 6, 0.8), 84, "corner, wide lens, looking down"),
         ((1.5, 0.8, 1.3), (3.8, 5.0, 1.5), 72, "looking at the side wall")]
for C, T, fov, name in cases:
    img, K, R = render(C, T, fov)
    t1 = time.time()
    r = m.relocalize(img)
    ms = (time.time() - t1) * 1000
    if "error" in r:
        ok(False, f"{name}: {r}")
        continue
    pe = float(np.linalg.norm(np.array(r["C"]) - C))
    ae = ang_err(r["R"], R)
    print(f"  {name}: position {pe * 100:.1f} cm, direction {ae:.2f} deg, lens {r['fov']:.1f} vs {fov} deg, "
          f"{r['inliers']} of {r['matches']} matches, {ms:.0f} ms")
    ok(pe < 0.10 and ae < 1.5 and abs(r["fov"] - fov) < 3, f"{name}: camera finds itself from one picture")

# known lens (AR phone): faster and at least as accurate
img, K, R = render((0.2, 0.9, 1.5), (-0.3, 6, 1.4), 66)
r = m.relocalize(img, K=(K[0, 0], K[1, 1], K[0, 2], K[1, 2]))
ok("error" not in r and np.linalg.norm(np.array(r["C"]) - [0.2, 0.9, 1.5]) < 0.06, "known lens: pose within 6 cm")

# a picture of somewhere else is rejected, not answered with a wrong pose
other = cv2.cvtColor(texture(99, 640, 480), cv2.COLOR_GRAY2BGR) if texture(99, 640, 480).ndim == 2 else texture(99, 640, 480)
r = m.relocalize(other)
ok("error" in r, f"a picture of another place is rejected ({r.get('error')})")

# the map survives a restart
m2 = S.SurveyMap(root)
ok(m2.status()["points"] == info["points"] and m2.status()["frames"] == len(path), "map and key images are saved to disk and loaded again")
m2.clear()
ok(S.SurveyMap(root).status()["points"] == 0, "clearing the map removes it from disk")

print(f"\n{fails} FAILED" if fails else "\nall survey tests passed")
sys.exit(1 if fails else 0)
