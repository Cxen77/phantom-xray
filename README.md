# EYE

**See where people are, even when a wall is in the way, using ordinary phones.**

EYE connects phones and fixed cameras in one shared 3D map. When any camera sees a person, every other phone draws that person's outline at the right place in its own view, including behind walls. All processing runs on one computer you control. Phones need only a web browser: no app and no LiDAR.

> **Status: working prototype.** Accuracy has been measured on real recorded pictures with simulated phone drift, not yet with real phones in a building. See [Accuracy](#accuracy).

## Contents

- [Features](#features)
- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Setting up a space](#setting-up-a-space)
- [Accuracy](#accuracy)
- [Configuration](#configuration)
- [Testing and benchmarks](#testing-and-benchmarks)
- [Project structure](#project-structure)
- [Limitations](#limitations)
- [Privacy and responsible use](#privacy-and-responsible-use)
- [License](#license)

## Features

- **Shared x-ray view.** People appear as outlines and skeletons on every connected phone, with direction indicators for anyone outside the view.
- **Markerless tracking on Android.** Phones track their position with ARCore through the browser (WebXR).
- **Room scan.** Walk through the rooms once with one AR phone. Other cameras can then find their position from a single picture, and AR phones keep correcting their drift.
- **Self-placing markers.** Printed markers can go anywhere. The hub works out where they are when an AR phone walks past.
- **3D skeletons.** When several cameras see the same person, their joints are triangulated in 3D.
- **Consistent identities.** People keep their number when they turn away or are briefly hidden. Matching by appearance is optional and needs a Re-ID model.
- **Built-in accuracy check.** Phones aim at the same spot and the dashboard reports how far apart their answers are. No tape measure needed.
- **Live dashboard.** Floor map, camera views, setup tools, delay measurements and session recording.
- **Simulator.** Try the system with virtual cameras, without any phone.

## How it works

```mermaid
flowchart LR
    Phones["Phones and cameras<br/>browser, ARCore or markers"]
    Hub["Hub (Node.js)<br/>connections, fusion, alignment"]
    Worker["GPU worker (Python)<br/>people, depth, room scan"]
    Dash["Dashboard<br/>map, setup, performance"]

    Phones -- "pictures and position" --> Hub
    Hub -- "pictures" --> Worker
    Worker -- "outlines, joints, position fixes" --> Hub
    Hub -- "shared 3D people" --> Phones
    Hub --> Dash
```

1. **Locate each phone.** ARCore, printed markers, the room scan or a calibration walk gives each camera's position and direction in the shared map.
2. **Find people.** The GPU worker detects outlines (RF-DETR-Seg) and joints (YOLO26 pose), and estimates depth (Depth Anything V2).
3. **Combine the views.** The hub merges what all cameras see into one set of people in 3D.
4. **Draw the overlay.** Each phone projects those people into its own live view.

**Positioning without LiDAR.** The room scan matches learned image features (ALIKED and LightGlue) and refines all scan pictures together. A walking phone is then placed from its last eight pictures and its own motion between them, solved in one step. The approach builds on [LaMAR](https://arxiv.org/abs/2210.10770), [SplatTether](https://arxiv.org/abs/2611.35452) and [Keystone](https://arxiv.org/abs/2611.39121). [PLAN.md](PLAN.md) records what was tried and why.

## Requirements

| Component | Requirement |
|---|---|
| Hub | Node.js 18 or newer (22 or newer for the scripts). No npm packages needed. |
| GPU worker | Python with the packages in [requirements.txt](requirements.txt). An NVIDIA GPU is recommended; development uses an RTX 4060 Laptop with 8 GB. |
| AR phones | Android with ARCore and Chrome, over HTTPS |
| Other phones | Any modern mobile browser, including Safari on iOS, using markers and motion sensors |

Without an NVIDIA GPU the worker runs on Apple Silicon or the CPU with lighter models. Without the worker, phones detect people themselves in the browser, with reduced features.

## Quick start

**1. Get the code**

```bash
git clone https://github.com/Cxen77/phantom-xray.git
cd phantom-xray
```

**2. Install the GPU worker** (recommended). This creates `.venv`, installs the packages and downloads the models.

```bash
# Linux and macOS
bash scripts/setup_gpu.sh
```

```powershell
# Windows
powershell -ExecutionPolicy Bypass -File scripts\setup_gpu.ps1
```

**3. Start the hub.** It starts the GPU worker automatically.

```bash
node server.js
```

**4. Open the dashboard** at <http://localhost:8080> and choose **Add phone** to show the QR code. On the phone, choose **Start AR mode** to walk around, or **Start as fixed camera** for a phone on a stand.

To try it without phones, turn on **Simulation** in the dashboard menu, or open <http://localhost:8080/sim>.

### HTTPS for phones

Mobile browsers allow camera access only over HTTPS. There are two ways to provide it:

- **ngrok (simplest).** Install [ngrok](https://ngrok.com) and sign in once with `ngrok config add-authtoken <token>`. The hub opens the tunnel and puts its address in the QR code. Traffic then passes through ngrok.
- **Local network only.** Create a certificate with [`scripts/make_certs.sh`](scripts/make_certs.sh) and use the `https://<hub-ip>:8443` link printed in the terminal. Set `EYE_NGROK=0` to keep the tunnel off.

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

## Accuracy

**These figures do not come from real phones.** They use real pictures and motion-capture ground truth from the TUM RGB-D recordings, with ARCore drift simulated. Expect different values in your building, and use the built-in accuracy check to measure them.

### Phone position

| Measurement | Median | 95% within | Worst | Source |
|---|---|---|---|---|
| Position of a walking phone | 2.0 cm | 4.1 cm | 5 cm | `scripts/e2e.js` |
| Position of a point 4 m ahead, where an outline is drawn | 2.8 cm | 6.1 cm | 7 cm | `scripts/e2e.js` |
| The same phone without corrections | 15 to 16 cm | 26 cm | 27 cm | `scripts/e2e.js` |
| Room scan with four times the usual drift | 1.5 cm | not measured | 5 cm | `scripts/bench_track.py` |
| One picture on its own (57 of 60 located) | 1.8 cm | not measured | 10 cm | `scripts/bench_reloc.py` |

The end-to-end figures come from a single run on an otherwise idle computer; repeated runs differ by one to two centimetres. Errors are measured inside the shared map, because an error that moves the whole map affects all phones equally.

Self-placed markers have only been tested in simulation: 10.7 cm after one walk, 7.2 cm there and back, and 3.7 cm with three phones.

### Person detection

| Measurement | Result |
|---|---|
| People missed | 41 of 456 |
| False detections in pictures with people | 9 |
| False detections in pictures of empty rooms | 5 |

Measured on COCO pictures with `scripts/bench_worker.py`.

## Configuration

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

### Endpoints

| Endpoint | Content |
|---|---|
| `GET /health` | Models, GPU status and uptime |
| `GET /api/stats` | Delay from camera to display |
| `GET /api/logs` | Recent diagnostic log entries |

## Testing and benchmarks

The commands below use Linux and macOS paths. On Windows, replace `.venv/bin/python` with `.venv\Scripts\python.exe`.

```bash
npm test                                    # hub, geometry, markers, fusion and alignment

.venv/bin/python test/worker_test.py        # detection worker
.venv/bin/python test/motion_proof_test.py  # drift detection
.venv/bin/python test/seqloc_test.py        # positioning from several pictures
.venv/bin/python test/survey_test.py        # room scan on the CPU
.venv/bin/python test/survey_test.py room   # room scan with learned matching (GPU)
```

**Delay and replay.** The hub must be running.

```bash
node scripts/bench.js --cams 4 --secs 20
node scripts/replay.js data/sessions/<timestamp> --loop
```

**Positioning accuracy.** Download the `freiburg1_desk` and `freiburg1_desk2` sequences from the [TUM RGB-D dataset](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) and unpack them as `data/bench/tum/fr1_desk/rgbd_dataset_freiburg1_desk` and `data/bench/tum/fr1_desk2/rgbd_dataset_freiburg1_desk2`.

```bash
node scripts/e2e.js data/bench/tum                             # whole system, simulated ARCore drift
.venv/bin/python scripts/bench_track.py data/bench/tum         # walking phone; add drift=4 for a long scan walk
.venv/bin/python scripts/bench_reloc.py data/bench/tum room    # single pictures
```

The end-to-end run plays in real time. Close other programs that use the graphics card first, or the results will look worse than they are.

## Project structure

```text
server.js           Hub: web server, WebSocket connections, worker supervision
gpu_worker.py       Detection, depth, re-identification and room scan service
rfdetr_seg.py       Outline model
room_map.py         Room scan with learned matching
bundle.py           Joint refinement of the scan pictures
seqloc.py           Position of a walking phone from its last pictures
survey.py           Room scan on the CPU (fallback)
online_slam.py      Drift correction for a phone without a room scan
motion_proof.py     Detects motion that ARCore reported but did not happen
lib/                Fusion, alignment, calibration, 3D skeletons, recording
public/             Dashboard, phone page, marker sheets, simulator
scripts/            Setup, benchmarks, replay and model tools
test/               Node.js and Python tests
```

Further reading: [PLAN.md](PLAN.md) (development log and sources), [RESEARCH.md](RESEARCH.md) (background) and [GPU_LAPTOP_STEPS.md](GPU_LAPTOP_STEPS.md) (laptop test guide).

## Limitations

- **No field results yet.** The system has not been measured with real phones in a real building.
- **Someone has to see the person.** EYE shows people that at least one connected camera sees or has just seen. It does not sense through walls.
- **iOS has no browser AR.** iPhones use markers and motion sensors, and need to see a marker regularly.
- **Plain surfaces are difficult.** Blank walls and dark rooms give ARCore and the room scan little to work with. Markers help.
- **One camera gives a flat outline.** A true 3D skeleton needs at least two cameras that see the person.

## Privacy and responsible use

EYE locates and follows people. Use it only where you are allowed to, and with the knowledge and consent of the people in view. Check the rules on video and tracking that apply to you.

Detection runs on your own hub. Sessions are recorded only when you turn recording on. The map, logs and recordings stay in the `data/` folder, which is not part of the repository. Keep the join token private, because anyone who has it can connect.

EYE is a research prototype. Do not rely on it for safety or in an emergency.

## License

EYE is released under the [MIT License](LICENSE).

The models and libraries it uses have their own licenses. In particular, the skeleton model uses Ultralytics YOLO, which is AGPL-3.0 or requires a commercial license from Ultralytics. RF-DETR-Seg is Apache 2.0. Check these terms before using EYE in a closed or commercial product.

## Acknowledgements

EYE was inspired by the shared awareness concept of Anduril's EagleEye. It is an independent project and is not affiliated with Anduril.
