#!/usr/bin/env python3
"""
Build TensorRT engines for the detection worker (NVIDIA GPU only). Run once on the GPU laptop:

    .venv/bin/python scripts/build_engines.py            (Linux)
    .venv\\Scripts\\python scripts\\build_engines.py       (Windows)

Writes data/models/<model>.engine next to each .pt file. gpu_worker.py uses an engine automatically
when it exists and CUDA is available. Engines are tied to the GPU and TensorRT version they were built
with: rebuild after changing either. Settings come from the same environment variables as the worker
(EYE_YOLO_POSE, EYE_YOLO_SEG, EYE_IMGSZ, EYE_MAX_BATCH).
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "worker"))
import gpu_worker as W  # noqa: E402  (same paths and settings as the worker)


def main():
    import torch
    from ultralytics import YOLO
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU found: TensorRT engines can only be built on an NVIDIA GPU.")
    prec = W.precision_kwargs(True)
    print(f"GPU: {torch.cuda.get_device_name(0)} · imgsz {W.IMGSZ} · max batch {W.MAX_BATCH} · {prec}")
    for pt, task in ((W.POSE_WEIGHTS, "pose"), (W.SEG_WEIGHTS, "segment")):
        if not os.path.exists(pt):
            print(f"downloading {os.path.basename(pt)} ...")
        model = YOLO(pt, task=task)
        t = time.time()
        out = model.export(format="engine", imgsz=W.IMGSZ, dynamic=True, batch=W.MAX_BATCH, device=0,
                           simplify=True, workspace=4, **prec)
        print(f"built {out} in {time.time() - t:.0f} s")
    print("Done. Restart the hub (node server.js); the worker will report the .engine models in /health.")


if __name__ == "__main__":
    main()
