# Setup and configuration

## Requirements

| Component | Requirement |
|---|---|
| Hub | Node.js 18 or newer (22 or newer for the scripts). No npm packages needed. |
| GPU worker | Python with the packages in [requirements.txt](../requirements.txt). An NVIDIA GPU is recommended; development uses an RTX 4060 Laptop with 8 GB. |
| AR phones | Android with ARCore and Chrome, over HTTPS |
| Other phones | Any modern mobile browser, including Safari on iOS, using markers and motion sensors |

Without an NVIDIA GPU the worker runs on Apple Silicon or the CPU with lighter models. Without the worker, phones detect people themselves in the browser, with reduced features.

## Connecting phones

Choose **Add phone** on the dashboard and scan the QR code. On the phone, choose **Start AR mode** to walk around, or **Start as fixed camera** for a phone on a stand.

Mobile browsers allow camera access only over HTTPS. There are two ways to provide it:

- **ngrok (simplest).** Install [ngrok](https://ngrok.com) and sign in once with `ngrok config add-authtoken <token>`. The hub opens the tunnel and puts its address in the QR code. Traffic then passes through ngrok.
- **Local network only.** Create a certificate with [`scripts/make_certs.sh`](../scripts/make_certs.sh) and use the `https://<hub-ip>:8443` link printed in the terminal. Set `EYE_NGROK=0` to keep the tunnel off.

## Setting up a space

All tools are on the dashboard's **Setup** page.

| Method | Best for | What to do |
|---|---|---|
| **Markers** | Any phone, including iOS | Print the markers, put them up, and walk past them with an AR phone |
| **Room scan** | AR phones and fixed cameras | Walk slowly through every room once with an AR phone, pointing it at the walls |
| **Auto-calibrate** | Several cameras with overlapping views | One or more people walk through the views for 30 to 60 seconds |
| **Floor points** | Cameras on tripods | Tap four or more measured points on the floor |

For the best result:

1. Put markers on both sides of each wall and next to doors, and walk past them **there and back**.
2. Scan every room you want to use.
3. Run the **Accuracy** check and note the result.

The accuracy check cannot detect an error that moves or scales the whole map. If that matters, compare one known distance.

## Settings

Settings are environment variables. All are optional.

### Hub

| Variable | Default | Description |
|---|---|---|
| `HTTP_PORT`, `HTTPS_PORT` | `8080`, `8443` | Dashboard and camera ports |
| `EYE_GPU` | on | `0` runs without the Python worker |
| `EYE_GPU_PORT` | `8765` | Local port of the worker |
| `EYE_TOKEN` | generated, stored in `data/token.txt` | Token needed to join |
| `EYE_OPEN` | `0` | `1` lets anyone who can reach the hub join without a token |
| `EYE_NGROK` | on | `0` keeps the ngrok tunnel off |
| `EYE_CERT`, `EYE_KEY` | files in `certs/` | TLS certificate and private key |
| `EYE_DATA` | `data/` | Folder for the map, room scan, logs and recordings |
| `EYE_SIM` | `0` | `1` starts with the simulator on |
| `EYE_RECORD` | `0` | `1` records the session from the start |
| `EYE_LOG` | on | `0` turns off the diagnostic log |

<details>
<summary><strong>GPU worker</strong></summary>

| Variable | Default | Description |
|---|---|---|
| `EYE_DEVICE` | `auto` | `cuda`, `mps` or `cpu` |
| `EYE_SEG_MODEL` | `auto` | Outline model: RF-DETR-Seg medium on CUDA, otherwise YOLO. Accepts `yolo` or another RF-DETR-Seg name or folder |
| `EYE_YOLO_SEG` | `data/models/yolo11s-seg.pt` | YOLO outline weights; setting this also selects YOLO |
| `EYE_YOLO_POSE` | `yolo26m-pose.pt` on CUDA, otherwise `yolo11n-pose.pt` | Skeleton weights |
| `EYE_IMGSZ` | `640` | Picture size for detection |
| `EYE_MAX_BATCH` | `8` | Most cameras processed in one step |
| `EYE_SEG_EVERY` | `auto` | Compute outlines every N frames (every frame on CUDA) |
| `EYE_RETINA` | `auto` | High-resolution outlines |
| `EYE_OUTLINE_PTS` | `64` | Most points per outline |
| `EYE_DEPTH` | `auto` | Depth estimation on or off |
| `EYE_DEPTH_MODEL` | `Depth-Anything-V2-Metric-Indoor-Small-hf` | Depth model |
| `EYE_DEPTH_H` | `392` | Picture height for depth, a multiple of 14 |
| `EYE_DEPTH_EVERY` | `1` | Compute depth every N frames |
| `EYE_REID` | `data/models/reid.onnx` | Appearance model (optional) |
| `EYE_REID_EVERY` | `4` | Compute appearance every N frames |
| `EYE_SURVEY_FEATURES` | `auto` | Room scan matching: `room` (learned, needs a GPU), `sift` or `disk` |

</details>

## Endpoints

| Endpoint | Content |
|---|---|
| `GET /health` | Models, GPU status and uptime |
| `GET /api/stats` | Delay from camera to display |
| `GET /api/logs` | Recent diagnostic log entries |
