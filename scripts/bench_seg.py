"""Which model draws people best, on this computer? Same pictures, same rules for every model.

    python scripts/bench_seg_data.py ...            (once, fetches the pictures)
    python scripts/bench_seg.py data/bench/coco data/bench/weights yolo11s-seg yolo26l-seg rf-detr-seg-large ...

  AP       COCO mask AP for "person" (finds everybody + mask quality), AP75 = strict masks only
  IoU      overlap of the mask with the hand-drawn person at the working threshold (missed people count as 0)
  edge     how far the outline is from the true one, on average, in % of the person's height (found people only)
  missed / extra   people not found, and detections that are nobody, at the working threshold
  ms       time per picture including masks, one picture at a time
"""
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

ROOT, WEIGHTS, NAMES = sys.argv[1], sys.argv[2], sys.argv[3:]
CONF = 0.4
with open(os.path.join(ROOT, "people.json")) as f:
    GT = json.load(f)
IMGS = [(i, cv2.imread(os.path.join(ROOT, "img", f"{i['id']}.jpg"))) for i in GT["images"]]


def yolo(name):
    from ultralytics import YOLO
    m = YOLO(os.path.join(WEIGHTS, name + ".pt"))

    def run(img):
        r = m.predict([img], imgsz=640, conf=0.05, classes=[0], verbose=False, device=0, retina_masks=True, quantize=16)[0]
        if r.masks is None:
            return np.zeros(0), np.zeros((0,) + img.shape[:2], bool)
        return r.boxes.conf.float().cpu().numpy(), (r.masks.data > 0.5).cpu().numpy()
    return run


def rfdetr(name):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "worker"))
    from rfdetr_seg import RfDetrSeg
    m = RfDetrSeg(os.path.join(WEIGHTS, name), device="cuda:0", half=True)
    return lambda img: m.people(img, conf=0.05)


def edge_points(mask):
    c, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    e = np.ones(mask.shape, np.uint8)
    for k in c:
        e[k[:, 0, 1], k[:, 0, 0]] = 0
    return e


def main():
    from pycocotools import mask as mu
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = {"info": {}, **GT}
        coco.createIndex()
    gt = {i["id"]: [coco.annToMask(a).astype(bool) for a in coco.imgToAnns[i["id"]]] for i in GT["images"]}
    print(f"{len(IMGS)} pictures, {sum(map(len, gt.values()))} people, {torch.cuda.get_device_name(0)}")
    print(f"{'model':20s} {'AP':>6s} {'AP75':>6s} {'IoU':>6s} {'edge%':>6s} {'missed':>6s} {'extra':>6s} {'ms':>6s} {'MB':>6s}")
    for name in NAMES:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        run = (rfdetr if name.startswith("rf-detr") else yolo)(name)
        for _, img in IMGS[:12]:
            run(img)
        res, ious, edges, ms, extra = [], [], [], [], 0
        for info, img in IMGS:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            sc, mk = run(img)
            ms.append((time.perf_counter() - t0) * 1e3)
            for s, m in zip(sc, mk):
                r = mu.encode(np.asfortranarray(m.astype(np.uint8)))
                res.append({"image_id": info["id"], "category_id": 1, "segmentation": r, "score": float(s)})
            use = [m for s, m in zip(sc, mk) if s >= CONF]
            G = gt[info["id"]]
            I = np.array([[(g & m).sum() / max(1, (g | m).sum()) for m in use] for g in G]).reshape(len(G), len(use))
            taken = set()
            for g_i in np.argsort(-I.max(1)) if len(use) else range(len(G)):
                j = max((j for j in range(len(use)) if j not in taken), key=lambda j: I[g_i, j], default=None)
                if j is None or I[g_i, j] < 0.3:
                    ious.append(0.0)
                    continue
                taken.add(j)
                ious.append(float(I[g_i, j]))
                eg, em = edge_points(G[g_i]), edge_points(use[j])
                h = np.ptp(np.where(G[g_i])[0]) + 1
                dg, dm = cv2.distanceTransform(eg, cv2.DIST_L2, 5), cv2.distanceTransform(em, cv2.DIST_L2, 5)
                edges.append(50.0 * (dg[em == 0].mean() + dm[eg == 0].mean()) / h)
            extra += len(use) - len(taken)
        with contextlib.redirect_stdout(io.StringIO()):
            ev = COCOeval(coco, coco.loadRes(res), "segm")
            ev.evaluate(); ev.accumulate(); ev.summarize()
        print(f"{name:20s} {100*ev.stats[0]:6.1f} {100*ev.stats[2]:6.1f} {np.mean(ious):6.3f} {np.mean(edges):6.2f} {sum(v == 0 for v in ious):6d} {extra:6d} {np.median(ms):6.1f} {torch.cuda.max_memory_allocated()/1e6:6.0f}", flush=True)
        del run


main()
