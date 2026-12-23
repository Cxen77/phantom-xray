"""Check a person re-identification model before the worker uses it.
Run:  .venv/bin/python scripts/check_reid.py [path]      (default data/models/reid.onnx)
Prints PASS/FAIL lines and exits 1 on failure. A model passes when OpenCV can run it on 256x128 person crops, it
gives one vector per crop, and the same crop slightly changed stays closer than a different picture."""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "worker"))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import gpu_worker as W  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(W.MODEL_DIR, "reid.onnx")
fails = 0


def ok(cond, msg):
    global fails
    print(("PASS " if cond else "FAIL ") + msg)
    fails += 0 if cond else 1


if not os.path.exists(path):
    print(f"FAIL no file at {path}")
    sys.exit(1)
try:
    r = W.ReID(path)
except Exception as exc:
    print(f"FAIL OpenCV cannot load the model: {exc}")
    sys.exit(1)

rng = np.random.default_rng(0)
img = np.zeros((480, 640, 3), np.uint8)
# two "people": different textures and colours
a = cv2.resize(rng.integers(0, 255, (24, 12, 3), dtype=np.uint8), (100, 300), interpolation=cv2.INTER_NEAREST)
b = cv2.GaussianBlur(rng.integers(0, 255, (300, 100, 3), dtype=np.uint8), (0, 0), 5)
b[:, :, 2] = 200
img[100:400, 50:150] = a
img[100:400, 400:500] = b
shifted = np.roll(img, 3, axis=1)
shifted = np.clip(shifted.astype(np.int16) + 12, 0, 255).astype(np.uint8)   # moved 3 px and a bit brighter

t0 = time.perf_counter()
e = r.embed(img, [[50, 100, 100, 300], [400, 100, 100, 300]])
ms = (time.perf_counter() - t0) * 1000
e2 = r.embed(shifted, [[53, 100, 100, 300]])
ok(all(v is not None and len(v) == W.ReID.DIM for v in e + e2), f"one {W.ReID.DIM}-number vector per person")
if fails == 0:
    va, vb, va2 = (np.array(v) for v in (e[0], e[1], e2[0]))
    same, other = float(va @ va2), float(va @ vb)
    ok(same > 0.9, f"same person, slightly changed picture: similarity {same:.3f} (needs > 0.9)")
    ok(same - other > 0.05, f"different people are further apart: {other:.3f} vs {same:.3f}")
print(f"  2 people in {ms:.0f} ms on {'CUDA' if cv2.cuda.getCudaEnabledDeviceCount() > 0 else 'CPU'} (OpenCV)")
print("\nre-ID model OK: the worker will use it at its next start" if not fails else f"\n{fails} FAILED: the worker would not use this model well")
sys.exit(1 if fails else 0)
