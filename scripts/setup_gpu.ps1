# One-command setup for the detection worker on a Windows laptop with an NVIDIA GPU.
#   powershell -ExecutionPolicy Bypass -File scripts\setup_gpu.ps1
#   $env:SKIP_ENGINES=1; $env:TORCH_CUDA="cu126"   (optional, before running)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
if (-not (Get-Command node -ErrorAction SilentlyContinue)) { Write-Error "Install Node.js 22+ first (https://nodejs.org)" }
if (-not (Test-Path .venv)) { python -m venv .venv }
$py = ".venv\Scripts\python.exe"
& $py -m pip install -q --upgrade pip
$cuda = if ($env:TORCH_CUDA) { $env:TORCH_CUDA } else { "cu128" }
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  & $py -m pip install -q torch torchvision --index-url "https://download.pytorch.org/whl/$cuda"
}
& $py -m pip install -q -r requirements.txt
& $py -c "import torch; print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0)) if torch.cuda.is_available() else None"
if ((Get-Command nvidia-smi -ErrorAction SilentlyContinue) -and -not $env:SKIP_ENGINES) {
  & $py -m pip install -q "onnx>=1.12" onnxslim tensorrt
  if ($LASTEXITCODE -ne 0) { Write-Warning "TensorRT install failed: the worker will use PyTorch half precision instead." }
  else { & $py scripts\build_engines.py; if ($LASTEXITCODE -ne 0) { Write-Warning "Engine build failed: the worker will use PyTorch half precision instead." } }
}
node scripts/vendor_fallback.js
if ($LASTEXITCODE -ne 0) { Write-Host "Backup detector not saved locally: phones will load it from the internet when the GPU worker is off." }
npm test
Write-Host "`nReady. Start with:  node server.js     then benchmark with:  node scripts\bench.js --cams 4"
