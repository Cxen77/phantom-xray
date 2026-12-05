"""Export an OSNet person re-identification model to data/models/reid.onnx for the worker.

  1. Install torchreid (on the GPU laptop):
       .venv/bin/pip install "git+https://github.com/KaiyangZhou/deep-person-reid.git"
  2. Download re-ID weights from the OFFICIAL model zoo only:
       https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO  ->  section "Same-domain ReID" or "Multi-source domain
       generalization", e.g. osnet_x0_25 / osnet_x1_0 trained on MSMT17.  Save the .pth file in data/models/.
  3. .venv/bin/python scripts/export_reid.py --arch osnet_x0_25 --weights data/models/<file>.pth
  4. .venv/bin/python scripts/check_reid.py

Weights are read with torch.load(weights_only=True): plain tensors only, no code from the file is run.
Without --weights a randomly initialised network is exported (only useful to test this script).
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="osnet_x0_25", help="torchreid model name, e.g. osnet_x0_25, osnet_x1_0, osnet_ain_x1_0")
    ap.add_argument("--weights", help="path to the .pth from the official model zoo")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "models", "reid.onnx"))
    a = ap.parse_args()

    import torch
    try:
        import torchreid
    except ImportError:
        sys.exit('torchreid is not installed: .venv/bin/pip install "git+https://github.com/KaiyangZhou/deep-person-reid.git"')
    model = torchreid.models.build_model(name=a.arch, num_classes=1000, pretrained=False)
    if a.weights:
        sd = torch.load(a.weights, map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
        own = model.state_dict()
        use = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        skipped = [k for k in sd if k not in use]
        model.load_state_dict(use, strict=False)
        missing = [k for k in own if k not in use and not k.startswith("classifier")]
        print(f"loaded {len(use)} tensors; skipped {len(skipped)} (classifier: {sum(k.startswith('classifier') for k in skipped)})")
        if missing:
            sys.exit(f"these model parts were not in the weights file (wrong --arch?): {missing[:5]} ...")
    else:
        print("WARNING: no --weights given: exporting an untrained network (for testing this script only)")
    model.eval()   # in eval mode torchreid models return the feature vector, not class scores
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    x = torch.zeros(1, 3, 256, 128)
    with torch.no_grad():
        f = model(x)
    print(f"feature size {tuple(f.shape)}")
    torch.onnx.export(model, x, a.out, input_names=["x"], output_names=["f"], opset_version=12,
                      dynamic_axes={"x": {0: "n"}, "f": {0: "n"}}, dynamo=False)
    print(f"saved {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB). Now run: .venv/bin/python scripts/check_reid.py")


if __name__ == "__main__":
    main()
