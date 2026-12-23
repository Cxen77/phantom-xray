"""RF-DETR instance segmentation (Roboflow, Apache 2.0) through Hugging Face transformers.

A transformer detector: no overlapping duplicate boxes, and masks that follow hair, hands and legs more closely than the
YOLO masks at a similar speed (see scripts/bench_seg.py for numbers measured on your own computer).
"""
import json
import os

import cv2
import numpy as np

COCO91 = {1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane", 6: "bus", 7: "train", 8: "truck", 9: "boat", 16: "bird", 17: "cat", 18: "dog",
          27: "backpack", 28: "umbrella", 31: "handbag", 33: "suitcase", 37: "sports ball", 44: "bottle", 46: "wine glass", 47: "cup", 49: "knife", 51: "bowl",
          62: "chair", 63: "couch", 64: "potted plant", 65: "bed", 67: "dining table", 70: "toilet", 72: "tv", 73: "laptop", 74: "mouse", 75: "remote", 76: "keyboard",
          77: "cell phone", 78: "microwave", 79: "oven", 80: "toaster", 81: "sink", 82: "refrigerator", 84: "book", 85: "clock", 86: "vase", 87: "scissors", 88: "teddy bear",
          89: "hair drier", 90: "toothbrush"}


class RfDetrSeg:
    def __init__(self, source, device="cuda:0", half=True, cache_dir=None):
        import torch
        from transformers import RfDetrForInstanceSegmentation
        self.torch = torch
        self.dtype = torch.float16 if half else torch.float32
        kw = {"dtype": self.dtype, "use_safetensors": True}
        if os.path.isdir(source):
            self.model = RfDetrForInstanceSegmentation.from_pretrained(source, local_files_only=True, **kw)
            with open(os.path.join(source, "preprocessor_config.json")) as f:
                size = json.load(f).get("size", {})
        else:
            from huggingface_hub import hf_hub_download
            try:
                self.model = RfDetrForInstanceSegmentation.from_pretrained(source, cache_dir=cache_dir, local_files_only=True, **kw)
            except Exception:
                self.model = RfDetrForInstanceSegmentation.from_pretrained(source, cache_dir=cache_dir, **kw)
            with open(hf_hub_download(source, "preprocessor_config.json", cache_dir=cache_dir)) as f:
                size = json.load(f).get("size", {})
        self.size = (int(size.get("height", 432)), int(size.get("width", 432)))
        self.model = self.model.to(device).eval()
        self.dev = device
        names = getattr(self.model.config, "id2label", None) or {}
        names = {int(k): str(v).lower() for k, v in names.items()}
        self.names = names if "person" in names.values() else COCO91
        self.person = next(k for k, v in self.names.items() if v == "person")
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def _forward(self, imgs):
        """imgs: list of BGR pictures (any sizes). Returns (class scores, boxes cx cy w h 0..1, mask logits)."""
        t = self.torch
        F = t.nn.functional
        batch = []
        for im in imgs:
            x = t.from_numpy(im).to(self.dev, non_blocking=True).permute(2, 0, 1)[None].flip(1).float() / 255.0
            batch.append(F.interpolate(x, size=self.size, mode="bilinear", align_corners=False, antialias=True))
        x = ((t.cat(batch) - self.mean) / self.std).to(self.dtype)
        with t.inference_mode():
            o = self.model(pixel_values=x)
        return o.logits.float().sigmoid(), o.pred_boxes.float(), o.pred_masks.float()

    def predict(self, imgs, conf=0.25, people_only=True, max_det=40):
        """[(scores, labels, boxes xyxy, masks bool HxW on the GPU)] for each picture."""
        t = self.torch
        F = t.nn.functional
        P, B, M = self._forward(imgs)
        out = []
        for k, im in enumerate(imgs):
            h, w = im.shape[:2]
            if people_only:
                s, lab = P[k][:, self.person], None
            else:
                s, lab = P[k].max(1)
            keep = t.nonzero(s >= conf).ravel()
            keep = keep[s[keep].argsort(descending=True)][:max_det]
            b = B[k][keep]
            xy = t.stack([(b[:, 0] - b[:, 2] / 2) * w, (b[:, 1] - b[:, 3] / 2) * h, (b[:, 0] + b[:, 2] / 2) * w, (b[:, 1] + b[:, 3] / 2) * h], 1)
            m = F.interpolate(M[k][keep][None], size=(h, w), mode="bicubic", align_corners=False)[0] > 0 if len(keep) else t.zeros((0, h, w), dtype=t.bool)
            labels = np.full(len(keep), self.person) if lab is None else lab[keep].cpu().numpy()
            out.append((s[keep].cpu().numpy(), labels, xy.clamp(min=0).cpu().numpy(), m))
        return out

    def people(self, img, conf=0.25):
        s, _, _, m = self.predict([img], conf)[0]
        return s, m.cpu().numpy()


def largest_outline(mask):
    """Outer contour of a mask (its largest piece) as float points, or None."""
    c, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not c:
        return None
    k = max(c, key=cv2.contourArea)
    return k[:, 0, :].astype(np.float32) if len(k) >= 5 else None


class _Boxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = xyxy, conf, cls

    def __len__(self):
        return len(self.conf)


class _Masks:
    def __init__(self, xy):
        self.xy = xy


class _Result:
    def __init__(self, boxes, masks, names):
        self.boxes, self.masks, self.names = boxes, masks, names


class RfDetrLikeYolo(RfDetrSeg):
    """Same call and same result fields as an Ultralytics segmentation model, so the rest of the worker does not care."""

    def predict(self, imgs, conf=0.25, classes=None, **_):
        t = self.torch
        out = []
        for s, lab, xy, m in RfDetrSeg.predict(self, imgs, conf, people_only=classes is not None):
            m = m.cpu().numpy()
            keep, lines = [], []
            for i in range(len(s)):
                ol = largest_outline(m[i])
                if int(lab[i]) in self.names:
                    keep.append(i)
                    lines.append(ol if ol is not None else np.zeros((0, 2), np.float32))
            out.append(_Result(_Boxes(t.from_numpy(xy[keep]), t.from_numpy(s[keep]), t.from_numpy(np.asarray(lab)[keep])), _Masks(lines), self.names))
        return out
