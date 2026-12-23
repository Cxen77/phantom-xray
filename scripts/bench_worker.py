"""The whole detection worker, measured from outside: JPEG in, outlines out (what the phones really get).

    python scripts/bench_worker.py data/bench/coco            new models
    python scripts/bench_worker.py data/bench/coco old        YOLO11 models used before"""
import json
import os
import subprocess
import sys
import time
import urllib.request

import cv2
import numpy as np

root, old = sys.argv[1], len(sys.argv) > 2 and sys.argv[2] == "old"
here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
port = 18990 + old
env = dict(os.environ, EYE_GPU_PORT=str(port))
if old:
    env.update(EYE_SEG_MODEL="yolo", EYE_YOLO_POSE=os.path.join(here, "data", "models", "yolo11m-pose.pt"))
p = subprocess.Popen([sys.executable, os.path.join(here, "worker", "gpu_worker.py")], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
url = f"http://127.0.0.1:{port}"
try:
    for _ in range(240):
        time.sleep(0.5)
        try:
            h = json.load(urllib.request.urlopen(url + "/health", timeout=2))
            if h["ready"] or h["error"]:
                break
        except OSError:
            pass
    print(h["models"], "error:", h["error"])
    from pycocotools import mask as mu
    d = json.load(open(os.path.join(root, "people.json")))
    anns = {}
    for a in d["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)
    ious, extra, wrong, ms, lat = [], 0, [], [], []
    for k, i in enumerate(d["images"]):
        img = cv2.imread(os.path.join(root, "img", f"{i['id']}.jpg"))
        jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        t = time.perf_counter()
        r = json.load(urllib.request.urlopen(urllib.request.Request(f"{url}/detect?cam=b{k}&conf=0.48", data=jpg), timeout=20))
        lat.append((time.perf_counter() - t) * 1e3); ms.append(r["ms"])
        use = []
        for x in r["dets"]:
            if x["cls"] == "person" and x.get("outline") and not x.get("weak"):
                m = np.zeros(img.shape[:2], np.uint8); cv2.fillPoly(m, [np.round(np.array(x["outline"])).astype(np.int32)], 1); use.append(m > 0)
        G = [mu.decode(mu.merge(mu.frPyObjects(a["segmentation"], i["height"], i["width"]))) > 0 for a in anns[i["id"]]]
        taken = set()
        for g in G:
            v = [(0 if j in taken else (g & m).sum() / (g | m).sum()) for j, m in enumerate(use)]
            j = int(np.argmax(v)) if v else -1
            if j < 0 or v[j] < 0.3:
                ious.append(0.0); continue
            taken.add(j); ious.append(v[j])
        extra += len(use) - len(taken)
    ghosts = 0
    for k, i in enumerate(d.get("empty", [])):
        jpg = cv2.imencode(".jpg", cv2.imread(os.path.join(root, "img", f"{i}.jpg")), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        r = json.load(urllib.request.urlopen(urllib.request.Request(f"{url}/detect?cam=e{k}&conf=0.48", data=jpg), timeout=20))
        ghosts += sum(x["cls"] == "person" and not x.get("weak") for x in r["dets"])
    print(f"empty rooms {len(d.get('empty', []))}: {ghosts} ghosts")
    o = np.array(ious)
    print(f"people {len(o)}: missed {(o == 0).sum()}, false {extra}, outline overlap {o.mean():.3f} (found people {o[o > 0].mean():.3f}), models {np.median(ms[10:]):.0f} ms, whole request {np.median(lat[10:]):.0f} ms (95%: {np.percentile(lat[10:], 95):.0f})")
finally:
    p.kill()
