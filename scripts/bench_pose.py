"""Which skeleton model finds body joints best? Same pictures as bench_seg.py.

    python scripts/bench_pose.py data/bench/coco data/bench/weights yolo11m-pose yolo26m-pose yolo26l-pose

  AP / AP75 : COCO keypoint AP.   joint% : average joint error in % of the person's height (found people, visible joints)."""
import contextlib
import io
import json
import os
import sys
import time
import zipfile

import cv2
import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

ROOT, WEIGHTS, NAMES = sys.argv[1], sys.argv[2], sys.argv[3:]
with open(os.path.join(ROOT, "people.json")) as f:
    ids = [i["id"] for i in json.load(f)["images"]]
with zipfile.ZipFile(os.path.join(ROOT, "ann.zip")) as z:
    d = json.loads(z.read(next(m for m in z.namelist() if m.endswith("person_keypoints_val2017.json"))))
keep = set(ids)
d["images"] = [i for i in d["images"] if i["id"] in keep]
d["annotations"] = [a for a in d["annotations"] if a["image_id"] in keep]
quiet = lambda: contextlib.redirect_stdout(io.StringIO())
with quiet():
    gt = COCO(); gt.dataset = d; gt.createIndex()
imgs = {i: cv2.imread(os.path.join(ROOT, "img", f"{i}.jpg")) for i in ids}
print(f"{'model':16s} {'AP':>6s} {'AP75':>6s} {'joint%':>7s} {'ms':>6s}")
for name in NAMES:
    m = YOLO(os.path.join(WEIGHTS, name + ".pt"))
    run = lambda im: m.predict([im], imgsz=640, conf=0.05, verbose=False, device=0, quantize=16)[0]
    for i in ids[:10]:
        run(imgs[i])
    res, ms, err = [], [], []
    for i in ids:
        t = time.perf_counter(); r = run(imgs[i]); k = r.keypoints.data.float().cpu().numpy(); s = r.boxes.conf.float().cpu().numpy(); ms.append((time.perf_counter() - t) * 1e3)
        res += [{"image_id": i, "category_id": 1, "keypoints": kk.ravel().astype(float).tolist(), "score": float(ss)} for kk, ss in zip(k, s)]
        for a in gt.imgToAnns[i]:
            g = np.array(a["keypoints"], float).reshape(17, 3); v = g[:, 2] > 1
            if v.sum() < 6 or not len(k):
                continue
            e = np.linalg.norm(k[:, v, :2] - g[None, v, :2], axis=2).mean(1).min() / a["bbox"][3]
            if e < 0.2:
                err.append(100 * e)
    with quiet():
        ev = COCOeval(gt, gt.loadRes(res), "keypoints"); ev.evaluate(); ev.accumulate(); ev.summarize()
    print(f"{name:16s} {100*ev.stats[0]:6.1f} {100*ev.stats[2]:6.1f} {np.mean(err):7.2f} {np.median(ms):6.1f}", flush=True)
