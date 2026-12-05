# EYE — multi-camera "see through walls" prototype

Inspired by Anduril's EagleEye helmet: many cameras share one map of the world. Any person that **any**
camera sees is shown in **yellow** on **every** camera. If they are hidden from you (behind a wall), you see a
glowing yellow **x-ray silhouette with their real pose** drawn at their true 3D position in your view.
Phones join by opening a link, with no app install.

```
 phone A ─┐  camera → pose tracking (where am I?) + person detection (skeleton + outline)
 phone B ─┼─► hub (node server.js): fuses everyone into one 3D map of people ──► back to every phone
 phone C ─┘                                                                     each phone re-projects
 laptop: dashboard (top-down map, live feeds)                                    people into its own view
```

## Quick start

```bash
git clone https://github.com/Cxen77/phantom-xray.git
cd phantom-xray
node server.js          # Node 18+ (22+ for the scripts and tests); no npm install needed
```

1. Open the **dashboard** on the computer: http://localhost:8080
2. Scan the QR code or open the printed `https://<your-ip>:8443/c` link on each phone (same Wi-Fi).
   The certificate is self-signed: tap **Advanced → Proceed** once.
3. **Try without phones:** http://localhost:8080/sim runs 3 virtual cameras (helmet, corner, drone) through the same pipeline.

**Any network via ngrok (recommended for testing):** install once with `brew install ngrok`, then
`ngrok config add-authtoken <token>` (free token at dashboard.ngrok.com). After that, EYE starts ngrok **by itself**.
The dashboard shows the public `https://….ngrok-free.app/c` link and QR code, so phones on any Wi-Fi or 4G can join
with no certificate warning. ngrok shows a "Visit Site" page once per phone; tap it. (Live video previews between
phones on different networks may not connect without a TURN server; detection, tracking and x-ray all go through the hub and work.)

**Simulation is OFF by default**; the dashboard shows only real phones. Turn it on with the *Simulation* button to test with virtual cameras.

## Server detection (recommended) and testing on the GPU laptop

Phones send camera frames to the hub over their WebSocket; the hub passes them to `gpu_worker.py`, which runs
YOLO pose on every frame and YOLO segmentation (body outline) on every 3rd frame per camera. Frames from all
cameras are processed together in one batch, and a camera's older frame is dropped when a newer one arrives.
If the worker is off, phones fall back to in-browser detection (below).

| Machine | Detector runs on |
|---|---|
| NVIDIA GPU (Windows / Linux) | CUDA, half precision, TensorRT engines if built |
| Mac with Apple silicon | Apple GPU (MPS) |
| anything else | CPU (slow) |

**One-command setup on the GPU laptop** (after `git pull`):

```bash
bash scripts/setup_gpu.sh                                   # Linux
powershell -ExecutionPolicy Bypass -File scripts\setup_gpu.ps1   # Windows
```

It creates `.venv`, installs PyTorch with CUDA, checks the GPU, builds TensorRT engines and runs the tests.

**Measure it** (hub running in another terminal; needs Node 22+):

```bash
node scripts/bench.js --cams 4 --secs 20      # 4 virtual cameras through the real path; prints p50/p95 per stage
```

The dashboard's **Latency** page shows the same numbers live for real phones, including
**e2e**: a person captured by one camera → shown on another phone.

**Record and replay**: press **Record session** on the dashboard (or start with `EYE_RECORD=1`). Everything the
cameras send is saved to `data/sessions/<time>/`, frames included. Replay it later with no phones:

```bash
node scripts/replay.js data/sessions/<time> --loop      # re-sends poses + detections with the original timing
node scripts/bench.js --session data/sessions/<time>    # benchmark detection on the recorded frames
```

Worker settings (environment): `EYE_DEVICE` (cuda / mps / cpu), `EYE_IMGSZ` (640), `EYE_SEG_EVERY` (auto: a real mask every frame on NVIDIA, every 2nd on Apple GPU, every 3rd on CPU), `EYE_RETINA` (auto: full-resolution masks on NVIDIA), `EYE_OUTLINE_PTS` (64),
`EYE_MAX_BATCH` (8), `EYE_YOLO_POSE`, `EYE_YOLO_SEG`. Hub: `EYE_GPU=0` (no worker), `EYE_NGROK=0`, `EYE_SIM=1`, `EYE_RECORD=1`.

Tests: `npm test` (Node) and `.venv/bin/python test/worker_test.py` (worker logic, no GPU needed).
The plan for the remaining work is in [PLAN.md](PLAN.md).

## Auto-calibrate: no markers, no tape (recommended first)

Like dropping an AR anchor: the cameras work out where they are from a person walking through them.

1. Put the phones where they'll stay (tripod, shelf, wall). Keep them **still** and allow the motion sensor.
2. Dashboard → **Auto-calibrate**: pick the **origin** camera (the world's (0, 0) is on the floor under it, x points where it looks) and type the walker's real height.
3. Press **Start**. One person walks slowly through every camera's view for 30–60 s. Overlapping views link the cameras; a camera without overlap with the origin links through others.
4. When cameras show **✓ solved**, press **Apply**. Every phone now knows its real height, position and direction.

How it works: each phone gets its tilt from gravity, and its height from the walker's known height (or, for overhead
cameras, from matching tracks). The hub time-matches the walker's footsteps between cameras and finds each camera's
position and rotation (RANSAC + 2D similarity fit), chained to the origin. Simulation test: cameras placed within
9–14 cm and heights within 2–6%. AR-mode phones can join the same way and stay calibrated while walking.

## Making every phone know where it is (tracking)

Accurate x-ray needs every camera's exact 3D position and rotation in one shared frame. Three ways, best first:

| Mode | Phones | How | Accuracy (measured in tests) |
|---|---|---|---|
| **AR mode** (WebXR + ARCore) | Android Chrome with ARCore | Markerless SLAM, like EagleEye. Aligned to the shared map once, automatically when it sees a marker or by aiming at 2+ floor points. Walk anywhere after that. | ARCore-grade (cm); not testable in my sandbox, see limits |
| **Markers + IMU** (default) | all phones incl. iPhone | Printed EYE markers at known spots → full 6-DoF pose every frame one is visible. The motion sensor supplies gravity (removes the planar-marker ambiguity) and rotation between sightings. | 1.5–9 cm, < 0.5° from one 15–25 cm marker at 1–3 m |
| **Floor calibration** | all | Tape 4+ marks on the floor and tap them in the image. For fixed cameras (tripod). The IMU lets you turn but not walk. | ~5–15 cm |

**Markers setup:** dashboard → *Tracking markers* → add each marker (id, x, y, height z, facing yaw, wall/floor) → **Print markers**
(100% scale) → measure the black square and type its size → stick them up. Put them where the phones will look
(e.g. 1.3 m high on walls). More markers means fewer gaps.

**Coordinates:** pick a corner of the room as (0, 0), x along one wall, y along the other, in metres. The floor
calibration points (A, B, C, D…) and the markers all use this frame.

## Detection: body parts + outline

Runs on each phone in the browser (TensorFlow.js, loaded from a CDN, so phones need internet):

- **MoveNet MultiPose**: up to 6 people, a box plus **17 body keypoints** (nose, eyes, ears, shoulders, elbows,
  wrists, hips, knees, ankles). This is the in-browser equivalent of YOLO-pose. Ankles give the exact ground-contact point.
- **BodyPix** segmentation gives a person mask, traced into each person's **outline**.
- **COCO-SSD** (optional, Settings → "People + all objects"): 80 other classes such as cars and dogs.

Skeleton and outline are normalised and shared through the hub, so another phone draws the hidden person's
**real pose**, mirrored when it views them from the other side.

## How it works (pipeline)

1. **Pose:** markers / ARCore / floor taps give the camera matrix `P = K[R|t]` in the shared world (`geom.js`, `markers.js`, `tracker.js`, `xr.js`).
2. **Detect:** keypoints + outline per person (`detector.js`).
3. **Lift to 3D:** the ray through the feet meets the floor, giving (x, y). The ray through the head top meets the vertical line above, giving height.
   Steep overhead (drone) views use the box centre at mid-body height instead.
4. **Fuse (hub):** gated nearest-neighbour association plus an alpha-beta filter (`lib/fusion.js`). Each track records
   which cameras currently see it (`seenBy`) and keeps the best recent shape.
5. **Render:** every camera projects every track into its own view. Seen by me: solid yellow outline + skeleton.
   Not seen by me: x-ray silhouette (+ "via CAM-x"). Off-screen: edge arrow with bearing + distance.
   Tap a ghost to open the live video of the camera that sees it (WebRTC picture-in-picture).

## Files

```
server.js            HTTPS/HTTP + WebSocket hub, frames → detector, WebRTC signalling, layout, world broadcast (on arrival, ≤ 30 Hz)
gpu_worker.py        detection worker: batched YOLO pose + segmentation (CUDA / Apple GPU / CPU)
lib/ws.js            dependency-free WebSocket server (text + binary)
lib/fusion.js        multi-camera track fusion (tentative → confirmed → coasting "last seen" → lost)
lib/stats.js         rolling latency percentiles (/api/stats, dashboard panel)
lib/recorder.js      session recording to data/sessions/
scripts/             bench.js, replay.js, build_engines.py, setup_gpu.sh / .ps1
lib/autocal.js       walk-around auto-calibration solver
public/js/autocal.js     per-phone auto-calibration (height, level frame, footsteps)
public/camera.html   phone page (video mode + AR mode)
public/index.html    dashboard: map, feeds, QR, layout + marker editor
public/sim.html      simulator: virtual cameras, walls, markers, walking people
public/markers.html  printable markers
public/js/geom.js        homography, camera pose, projection, gyro propagation
public/js/markers.js     fiducial dictionary, detector (sub-pixel corners), IMU-aided pose solver
public/js/tracker.js     markers + IMU fusion, Web Worker detection
public/js/xr.js          WebXR / ARCore mode
public/js/detector.js    MoveNet + BodyPix + COCO-SSD
public/js/hud.js         yellow overlays, x-ray ghosts, minimap
test/                    node test/geom.test.js ; node test/markers.test.js
```

## Known limits

- **AR mode was written against the WebXR spec but could not be run on a real device here.** It needs Chrome on an
  ARCore Android phone over HTTPS. Detection inside AR also needs the `camera-access` feature (recent Chrome);
  without it you still get tracking and x-ray ghosts, but that phone won't detect people itself.
- iPhones have no WebXR AR in Safari, so they use markers + IMU. Between marker sightings they can turn freely, but walking
  drifts until the next marker is seen.
- Shapes are drawn on a camera-facing "billboard" at the person's 3D position, not as a full 3D body mesh.
- Detection speed depends on the phone (roughly 8–20 fps on recent phones).

## Shared-map accuracy, team positions and access (0.7)

- **Join token.** The QR code and the links printed at start contain `?k=<token>`. Phones and remote dashboards need it; the
  hub computer itself does not. The token is kept in `data/token.txt`; set `EYE_TOKEN` to choose one, `EYE_OPEN=1` to turn it off.
- **Anchors.** A camera that sees a printed marker, was calibrated on floor points, or has **Fixed camera** switched on (⚙︎ on the
  phone) is an anchor: it defines the map and is never moved. Use at least one.
- **AR phones align themselves.** Start AR mode and walk through the view of any camera already on the map. The hub matches the
  phone's own motion to the person that camera sees ("mutual sighting") and aligns it in a few seconds. No marker needed.
- **Drift is corrected all the time.** Once a second the hub compares where different cameras put the same person and sends
  small corrections to non-anchor cameras. The phone's status line counts them.
- **Team positions.** Every aligned AR phone reports where its wearer is, so teammates are drawn through walls even when no
  camera sees them (label `TEAM <name>`). Turn off "I carry this phone" in ⚙︎ for an AR phone on a stand.
- **Lens angle.** With two markers in view the phone measures its real lens angle and stops using the 68° guess.
- **Walk-around calibration** accepts several people walking, solves all cameras together and applies itself when stable.
- **Health:** `GET /health`. The detection worker is restarted automatically if it stops.

New files: `lib/align.js` (alignment solver), `test/align.test.js`. Licence note: the detector uses Ultralytics YOLO (AGPL-3.0).

## Survey map, 3D bodies, floors (0.8)

- **Survey map (cameras place themselves).** Dashboard → Calibration → Survey map: pick a phone in AR mode that is already
  aligned, press **Start walk**, walk slowly through every room pointing it at the walls, then **Finish & build**. After that
  any camera that sees part of a surveyed wall finds its own position, direction and lens from one picture: no marker, no
  walker. Needs the detection worker; the map is saved in `data/survey/` (**Clear map** deletes it).
- **3D bodies.** When two or more cameras see the same person from different sides, their joints are triangulated in 3D. Every
  phone then draws that person's real body from its own angle (label "3D from 2 cameras"), and their height is measured.
- **Floors.** Calibration → Floors: one row per floor with its height (e.g. Ground 0, Floor 1 3.2). People on another floor are
  labelled "↑ 1 floor up" in the x-ray and the map has a floor filter.
- **Re-identification model (optional).** Put an ONNX person re-ID model (e.g. OSNet exported with torchreid) at
  `data/models/reid.onnx` (or set `EYE_REID=path`) to tell people apart across cameras by appearance much better than by
  clothing colour. `EYE_REID_EVERY` (default 4) sets how often each person's vector is recomputed.
- **No security warning on phones.** `bash scripts/make_certs.sh` (needs mkcert) makes a trusted certificate; each phone installs
  its authority once from `https://<hub-ip>:8443/ca.crt`. Or set `EYE_CERT` and `EYE_KEY` to your own certificate files.
- **Backup detector without internet.** `node scripts/vendor_fallback.js` (the setup scripts run it) saves the phone's
  backup detector (30 MB) on the hub, so phones load it from there.

## What is left
See **[GPU_LAPTOP_STEPS.md](GPU_LAPTOP_STEPS.md)**: a step-by-step list for the GPU laptop and phones (any AI assistant can follow it).

## License

MIT. See [LICENSE](LICENSE).
