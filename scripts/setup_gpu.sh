#!/usr/bin/env bash
# One-command setup for the detection worker on an NVIDIA GPU machine (Linux), or Apple GPU / CPU (macOS).
#   bash scripts/setup_gpu.sh            # install, check the GPU, build TensorRT engines (NVIDIA)
#   SKIP_ENGINES=1 bash scripts/setup_gpu.sh
#   TORCH_CUDA=cu126 bash scripts/setup_gpu.sh   # pick the PyTorch CUDA build (default cu128)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
command -v node >/dev/null || { echo "Install Node.js 22+ first (https://nodejs.org)"; exit 1; }
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/python -m pip install -q --upgrade pip
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "NVIDIA GPU found:"; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  .venv/bin/pip install -q torch torchvision --index-url "https://download.pytorch.org/whl/${TORCH_CUDA:-cu128}"
fi
.venv/bin/pip install -q -r requirements.txt
.venv/bin/python - <<'PY'
import torch
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available(), "| MPS:", getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available())
if torch.cuda.is_available(): print("GPU:", torch.cuda.get_device_name(0))
PY
if command -v nvidia-smi >/dev/null 2>&1 && [ -z "${SKIP_ENGINES:-}" ]; then
  .venv/bin/pip install -q "onnx>=1.12" "onnxslim" "tensorrt" || echo "TensorRT install failed: the worker will use PyTorch half precision instead."
  .venv/bin/python scripts/build_engines.py || echo "Engine build failed: the worker will use PyTorch half precision instead."
fi
node scripts/vendor_fallback.js || echo "Backup detector not saved locally: phones will load it from the internet when the GPU worker is off."
npm test
echo; echo "Ready. Start with:  node server.js     then benchmark with:  node scripts/bench.js --cams 4"
