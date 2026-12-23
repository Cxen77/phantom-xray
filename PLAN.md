# EYE — plan to make it accurate, fast and production-ready

Written 2026-12-05 from a full read of the code at commit `da73653` plus a literature check.
Nothing here has been tested with real phones yet: the causes below come from reading the code, so
**Phase 0 (measure first) exists to confirm them before larger changes are built.**

## Progress

### Round 1 (2026-12-05, branch `improve/phase0-1`) — done and tested on the Mac

**Phase 0 (measure)**
- Latency stamps at every hop; `/api/stats` and a dashboard **Latency** page (p50 / p95), including
  e2e: capture at one camera → shown on another phone.
- Session recorder (dashboard button or `EYE_RECORD=1`) → `data/sessions/`; `scripts/replay.js` replays it with no phones.
- `scripts/bench.js`: N virtual cameras through the real phone → hub → worker path.
- Worker picks CUDA → Apple GPU (MPS) → CPU automatically.
- Tests: `test/hub.test.js` (real hub + fake worker), `test/worker_test.py` (worker logic, no GPU); GitHub Actions workflow.

**Phase 1 (latency)**
- Frames go over the phone's existing WebSocket as binary (no new HTTP request per frame); the hub keeps a pool of
  open connections to the worker; every worker call has a firm 8 s deadline.
- Worker batches the newest frame of every camera and drops stale ones; pose model on every frame,
  segmentation every 3rd frame per camera (outline reused and moved in between); full-resolution masks off;
  half precision + TensorRT engines on NVIDIA (`scripts/build_engines.py`, `scripts/setup_gpu.sh|.ps1`).
- Hub sends the world as soon as detections arrive (≤ 30 Hz, at least every 100 ms); camera list ≤ 5 Hz;
  outlines only when they changed (full resend once a second).
- Phones draw tracks moved forward to "now" with their velocity, smoothed with a One-Euro filter.
- Clock offset from the fastest ping instead of a running average.

**Pulled forward from later phases**
- E1/E2: detection at 640 px, JPEG quality 0.8, pose model is the main person detector (no "must have a mask"
  rule), default confidence 0.35.
- A3 / Phase 4.2: tracks are kept up to 8 s as dashed "last seen" figures with a growing uncertainty ring on phones
  and the dashboard; a person who re-appears near their last position keeps the same id.
- A2 / Phase 4.4: a phone with no pose now says "this camera is not on the map yet" and how many people other cameras track.

**Measured on this Mac** (`scripts/bench.js`, sample photos, hub + worker on the same machine, so no Wi-Fi in the numbers):

| | Original code (CPU) | New code (CPU) | New code (Apple GPU) |
|---|---|---|---|
| 1 camera: detections/s | 18.2 | 24.3 | 37.7 |
| 1 camera: send → result, median | 60 ms | 26 ms | 17 ms |
| 4 cameras: detections/s per camera | 4.8 | 4.7 | 12–13 |
| 4 cameras: send → result, median | 206 ms | 183 ms | 68 ms |

On the CPU, 4 cameras gain nothing: the processor is the limit. The batching and TensorRT gains are for the
NVIDIA laptop and **have not been measured yet**. The upload saving (one WebSocket instead of an HTTP request per
frame, which matters most over ngrok) also needs real phones to measure.

**Not done yet:** Phase 1.8 (WebRTC upload, only if needed), Phase 2 (survey walk + server relocalisation — the
fix for cameras behind walls), Phase 3 (per-camera tracker, appearance matching, 3D triangulation), Phase 4.1/4.3,
Phase 5. Nothing has been tested with real phones yet.

### Round 2 (2026-12-05) — body outline accuracy, not yet measured on a GPU
- Between mask frames the outline now follows the body joints (arm and leg parts move on their own) instead of sliding with the box.
- On NVIDIA the mask runs on every frame at full resolution by default; Apple GPU every 2nd frame; CPU every 3rd. Override with `EYE_SEG_EVERY`, `EYE_RETINA`.
- Outline detail raised from 56 to 64 points (`EYE_OUTLINE_PTS`).
- To check on the GPU laptop: Latency page "Detector" row with 4 cameras; if over ~25 ms set `EYE_SEG_EVERY=2`.

### Round 3 (2026-12-05) — rest of the plan: calibration, tracking, x-ray, hardening
Built and covered by simulated tests (`npm test`, `test/worker_test.py`). **Not yet run with real phones or an NVIDIA GPU.**

| Plan item | What now exists | Simulated result |
|---|---|---|
| 2b.1 Mutual sightings | `lib/align.js`: an AR phone is aligned from its own motion path vs the person other cameras see carrying it | aligned after 5 s of walking, 2 cm / 0.3° off |
| 2b.2 Continuous joint correction | Hub sends each non-anchor camera a small turn + shift (`align-correct`) once a second; anchors (markers, floor points, fixed cameras) never move | 32 cm drift pulled to 1 cm in 2 corrections |
| 2b.4 Fixed cameras as anchors | "Fixed camera" switch on the phone: pose locked, sensor drift ignored, warning if the phone is bumped | — |
| 2b.5 Clock offset from motion | Per-camera offset learnt and added to its time stamps | 150 ms offset found as 135 ms |
| 2b.6 / B2 Real lens value | Measured from two markers in view (`Markers.estimateFov`); AR already uses the real value | 82° → 80.5°, 90° → 88.5° |
| 2.3 / D2 AR resets | WebXR `reset` handled: alignment kept when the browser says how the map moved, dropped and re-found otherwise | — |
| 2.7 / B1, B6, B8 Walk-around calibration | Several walkers at once, all cameras solved together, applied automatically when stable | 3 cameras, 2 walkers: under 1 cm in simulation |
| Team positions ("blue force") | Every aligned AR phone reports its wearer; they are on the map and drawn through walls with no camera seeing them | hub test |
| 3.2 Per-camera tracker | Worker gives each person a stable id per camera; weak detections continue a track | worker test |
| 3.3 Appearance | Colour signature of the torso (no extra model; OSNet not added) | worker test |
| 3.4 Best overall matching | Hungarian assignment using position + camera id + appearance | 2 people crossing 25 cm apart: 0 swaps |
| 4.1 Hidden decided in the image | X-ray is not drawn when one of my own detections covers the figure | — |
| 5 Hardening | Join token in the QR link, per-connection rate and size limits, input cleaning, `/health`, worker auto-restart (max 4 in 2 min), QR + fonts shipped locally | hub test |

### Round 4 (2026-12-05) — the items that were still open
Built on the Mac and covered by simulated tests. **Not yet run with real phones or an NVIDIA GPU.**

| Item | What now exists | Simulated result |
|---|---|---|
| 2.1–2.2 Survey walk + relocalisation | `survey.py` in the worker: an aligned AR phone walks the building once and sends key images with their poses; matching wall features are triangulated into a 3D point map (SIFT, CPU). Any camera then finds its position, direction **and lens angle** from one picture (PnP + RANSAC). Dashboard: Calibration → Survey map. Map saved in `data/survey/`. | 12 key images → 32 k map points on the walls (0.4 cm off); 3 new cameras with unknown lenses placed to 0.3 cm / 0.03° / exact lens, 0.7–1 s each; a picture of another place is rejected |
| 3.6 / 4.3 True 3D skeletons | `lib/skeleton3d.js`: phones send each joint's image position and their camera; when 2+ cameras see a person every joint is triangulated (bad joints outvoted, bone lengths checked). Every phone draws the real 3D body from its own angle ("3D from 2 cameras"); the person's height is measured | 17 joints, 1.4 cm mean error; height 1.83 m vs 1.78 true; simulator shows 3D bodies |
| 2b.3 Floors | Floors list in the layout (Calibration → Floors). Cameras place people on their own floor; wearers by device height; 3D skeletons by where the feet are. People on different floors are never merged; x-ray says "↑ 1 floor up"; the map has a floor filter | all floor tests pass |
| OSNet appearance | Optional: put an ONNX re-ID model (e.g. OSNet exported with torchreid) at `data/models/reid.onnx`; the worker sends a 64-number vector per person and the hub matches on it (and refuses to merge clearly different people). No model = colour signature as before | look-alike people crossing with no camera ids: 0 swaps |
| Certificates | Your own certificate is used when present (`EYE_CERT`/`EYE_KEY` or `certs/custom/`); `scripts/make_certs.sh` makes one with mkcert; phones install the authority from `/ca.crt` | — |
| Backup detector offline | `scripts/vendor_fallback.js` (run by the setup scripts) saves TensorFlow.js + the 3 models (30 MB) on the hub; phones load them from there. Also fixed: BodyPix was loaded from an address that no longer exists and under the wrong name, so the backup outline never worked | headless Chrome: all 3 models load from the hub, 0 internet requests |

**Still open:** everything left is listed, step by step, in **[GPU_LAPTOP_STEPS.md](GPU_LAPTOP_STEPS.md)** (install, measure with
phones, optional upgrades). The hardware is one NVIDIA GPU laptop and phones, so **UWB ranging (2b.7) and a native app
(2b.8) are dropped**: phones stay in the browser (Android: AR mode in Chrome; iPhone: camera mode placed by markers or
the survey map).
- **Plain walls**: if the survey map cannot place cameras, `EYE_SURVEY_SIFT_CONTRAST=0.01` or `EYE_SURVEY_FEATURES=disk`
  (learned DISK features via kornia; written but only testable on the laptop) — steps in the laptop guide.
- **An OSNet ONNX file** is not included: `scripts/export_reid.py` makes one from the official torchreid weights on the laptop and `scripts/check_reid.py` checks it (the export script could not be run on the Mac).
- **Licence**: Ultralytics YOLO is AGPL-3.0; a closed or commercial product needs their licence or another model.

### Round 5 (2026-12-23) — accuracy without LiDAR, better models, new screens
Built and tested on the GPU laptop (RTX 4060). **Not yet run with real phones.** Results are in the README, "How accurate is it?".

- **AR tracking**: the filter no longer removes real motion; the real lens and a measured floor are used; a phone shows its own error in cm.
- **Markers place themselves** (`lib/marker_map.js`), no measuring.
- **Room scan** with ALIKED + LightGlue and bundle adjustment (`room_map.py`, `bundle.py`); SIFT stays as the fallback.
- **Outlines and skeletons**: RF-DETR-Seg medium and YOLO26m-pose. Fewer people are missed; false people in pictures with people went from 4 to 9.
- **Accuracy check** on the Calibration page (`lib/aim_test.js`), no tape measure.
- **End-to-end run** on a real recording with simulated drift (`scripts/e2e.js`).
- **Screens**: setup guide, position error on the overview, one instruction at a time on the phone, messages now visible in AR, QR code with the Wi-Fi address instead of a virtual network card.

### Round 6 (2026-12-24) — what recent papers do better, tried on our recordings
Built and measured on recordings with simulated ARCore drift. **Not yet run with real phones.**

| Idea | From | On our data | Kept |
|---|---|---|---|
| Solve the last pictures and the motion between them together, instead of averaging one position per picture | LaMAR, SplatTether | a point 4 m ahead: middle 6.0 → 2.8 cm, 95% 11.4 → 6.1 cm (end to end) | yes, `seqloc.py` |
| Tie scan pictures by the motion between them, not by the place the phone reported | LaMAR | no change after a short walk; with 4 times the drift, together with the next line, the map error falls from 7 to about 2 cm | yes, `bundle.py` |
| Look at all matches again after every round of refinement | Keystone | see above | yes, `room_map.py` |
| Whole-scene networks (VGGT and similar) for the map | several | not tried: papers report coarser poses than feature matching when views overlap well | no |
| 3D Gaussian Splatting map | SplatTether | not tried: needs a long training step per room | no |
| Phones finding each other by mutual sightings | Co-located Mobile AR | already there (`lib/align.js`); the paper's frames drift by 6° in the middle, the room scan is far better | as before |

- **The old accuracy check was partly wrong.** The motion-capture clock of the recordings is 10–15 ms off the picture clock (`scripts/bench_clock.py`), and errors were counted in the lab's axes instead of inside the shared map. Most of the "1° direction error" came from there. Old and new numbers in the README use the same corrected check.
- A phone asks for a new fix after 0.4 m instead of 0.8 m.

**Next:** two or three real phones: markers there and back, scan the rooms, run the accuracy check, note the number here.

### Next test on the GPU laptop
1. `git pull`, then `bash scripts/setup_gpu.sh` (or `scripts\setup_gpu.ps1` on Windows).
2. `node server.js`, then `node scripts/bench.js --cams 4 --secs 20` → copy the table here.
3. Calibration check: one phone on a tripod with **Fixed camera** on and a printed marker in view (anchor); a second phone in
   **AR mode** carried by a person who walks through the first phone's view. It should say "Another camera saw you — aligned"
   within about 10 s, and "drift fixes" should appear in its status line over time. Tape 6 points on the floor and note the error.
   Survey check: Calibration → Survey map → pick the AR phone → Start walk; walk every room slowly (2–3 min) → Finish & build.
   Then open a new phone in normal camera mode with no marker: it should say "Placed from the survey map". Note its error.
   3D check: two phones seeing the same person from ~90° apart; a third phone behind a wall should show "3D from 2 cameras".
4. Two to four phones on the same Wi-Fi; press **Record session** on the dashboard; walk through the views for 2–3 minutes; note the
   dashboard latency panel (especially **e2e**). Copy the `data/sessions/<time>` folder back for replay on the Mac.

## 1. What EYE is supposed to do

Several cameras (phones, fixed cameras) share one 3D map. A person seen by any camera is placed on that
map. Every other camera draws that person in its own view, and if the person is hidden behind a wall it
draws a yellow x-ray figure at the true position. For that to work, four things must all be right:

1. **Every camera knows exactly where it is** in one shared coordinate frame (position, direction, lens).
2. **Every person is detected and tracked** reliably, with one stable identity across cameras.
3. **Results arrive fast** enough that the figure is where the person is now, not where they were.
4. **The viewer decides correctly** that a person is hidden, and draws them.

Today all four are weak, and the first one blocks the others.

## 2. Why each problem happens (found in the code)

### A. The x-ray person does not appear on the other side of the wall

This is the most important finding, and it is a design problem rather than a small bug.

| # | Cause | Where |
|---|---|---|
| A1 | **Calibration needs both cameras to see the same walking person at the same moment.** Two cameras on opposite sides of a wall never do. So the exact case EYE is built for is the case that cannot be calibrated. Cameras only link through overlapping views. | `lib/autocal.js:23-62` (time-matched pairs, needs ≥ 7 shared sightings and 0.6 m spread) |
| A2 | A camera with no pose draws no ghosts at all, and its detections are thrown away by the hub. One uncalibrated phone means nothing shows. | `public/js/hud.js:92`, `server.js:232` |
| A3 | A track is deleted 2.2 s after the last sighting and only counts as "seen" for 1.1 s. At low frame rates the person flickers in and out, and the moment nobody sees them they vanish instead of staying as "last seen here". | `lib/fusion.js:37-38`, `:165` |
| A4 | "Hidden" is decided only by "my camera is not in the track's seen-by list". The walls drawn on the dashboard are never used. If my own detector fires on anything within 1.2 m of the track, the ghost is suppressed. | `public/js/hud.js:100`, `:222` |
| A5 | The ghost is a flat picture pasted at the person's position and flipped by a rule of thumb, not a real 3D pose. Small position errors make it look wrong or land inside the wall. | `public/js/hud.js:104-140` |

### B. Calibration is slow, and some devices never calibrate

| # | Cause | Where |
|---|---|---|
| B1 | Footsteps are only recorded when **exactly one** person is in view. A second person anywhere stops progress. | `public/js/autocal.js:69`, `:85` |
| B2 | The lens field of view is a **fixed guess of 68°** for every phone. Real phones range from about 60° to 120°. A wrong value bends every distance, so matches fail or come out wrong. | `public/camera.html:121` |
| B3 | Needs the motion sensor. Phones or browsers that do not deliver it cannot calibrate at all. | `public/camera.html:300` |
| B4 | The origin camera must see the walker head to toe to learn its own height before anything else can solve. | `lib/autocal.js:85-90` |
| B5 | Samples arrive at the detection rate. On CPU that is 1–2 per second, so collecting enough takes a long time. | follows from section C |
| B6 | Cameras are linked one by one in a chain, so errors add up along the chain. There is no joint solve. | `lib/autocal.js:95-115` |
| B7 | Clocks are matched with a simple running average of ping replies. Over ngrok the jitter is tens of milliseconds, which shifts the footsteps being matched. | `public/js/eye-client.js:55` |
| B8 | The operator must press Start, wait, then Apply by hand. | `server.js:263-285` |

### C. Latency

Each frame today goes through this path, one frame at a time per phone:

`canvas → JPEG → new HTTP request → Node (buffers whole body) → second HTTP request → Python → two models one after the other → JSON → Node → phone → WebSocket → hub → wait for the next 66 ms tick → every phone`

| # | Cause | Where |
|---|---|---|
| C1 | A fresh HTTP request per frame, proxied twice. Through ngrok each frame goes out to the internet and back. | `public/camera.html:226-228`, `server.js:84-116` |
| C2 | **One global lock**: all phones wait in a single queue, so frame rate is divided by the number of phones. No batching. | `gpu_worker.py:31` |
| C3 | Two models run back to back on every frame (segmentation, then pose), with full-resolution masks switched on, which is the slow option. No half precision, no TensorRT. | `gpu_worker.py:260-276` |
| C4 | Stale frames are not dropped. If the server is slow the phone simply waits. | `public/camera.html:292-306` |
| C5 | The hub sends the world on a fixed 15 Hz timer, adding up to 66 ms, and resends every outline and skeleton each time. | `server.js:317-320` |
| C6 | Phones draw tracks exactly where the last message put them. No smoothing or prediction between messages. | `public/js/hud.js` |
| C7 | On this Mac the worker uses the CPU even though the Apple GPU is available. | `gpu_worker.py:27-29` |

### D. AR mapping is less accurate than real SLAM

| # | Cause | Where |
|---|---|---|
| D1 | Each AR phone tracks well inside **its own private map**. Joining it to the shared map is a single 2D fit (a turn and a shift) done once, from noisy footstep matches accepted up to 45 cm error, or from "hold the phone next to the other one", which guesses the direction. | `server.js:167`, `public/js/xr.js:83-98` |
| D2 | After that one fit it is **never corrected**. ARCore drift and map jumps go straight into the shared map. The WebXR `reset` event is not handled. | `public/js/xr.js` (no `reset` listener) |
| D3 | Phones in a browser cannot share ARCore maps or anchors with each other. This is a platform limit, not a bug. | WebXR has no cross-device anchors on phones |
| D4 | Non-AR phones (all iPhones) hold their last position and only follow rotation. Their compass direction drifts over minutes, so even a **fixed** camera slowly rotates away from the truth. | `public/js/tracker.js:64` |
| D5 | The camera image size and the screen size are treated as the same view when building the lens model in AR. | `public/js/xr.js:192`, `:230` |

### E. People are not tracked well

| # | Cause | Where |
|---|---|---|
| E1 | Frames are shrunk to 480 px at JPEG quality 0.68 before detection. People more than a few metres away become too small. | `public/camera.html:220-226` |
| E2 | A person is dropped if there is no mask for them, and the confidence floor is 0.40. | `gpu_worker.py:262`, `:296` |
| E3 | No tracker per camera, so there are no stable local identities. The hub matches by nearest position only. No appearance matching, so identities swap when people cross. | `lib/fusion.js:49-75` |
| E4 | Position comes from one ray hitting the floor. It depends fully on B2 and on calibration, and breaks when feet are hidden. | `public/js/geom.js:251` |
| E5 | Even when two cameras see the same person, their views are averaged on the floor, not triangulated into a real 3D pose. | `lib/fusion.js:93-125` |

## 3. Targets (what "working" means)

Measured on the GPU laptop with 4 phones on the same Wi-Fi.

| Measure | Now (expected) | Target |
|---|---|---|
| Phone joins → has a correct pose | 30–60 s, sometimes never | **under 10 s**, every phone |
| Person moves → figure moves on another phone (95% of frames) | 0.5–2 s | **under 150 ms** |
| Detection rate per camera with 4 cameras | 1–5 per second | **20 or more** |
| Person position error at 5 m | unknown, likely 0.5–1 m | **under 30 cm** |
| Person steps behind a wall → x-ray shown | often never | **within 0.5 s**, and kept for 5–10 s as "last seen" if nobody sees them |
| Identity swaps per minute with 3 people | unknown | **under 1** |

## 4. The plan, in order

Each phase ends with something measurable. Phases 0–1 and most of 2–4 can be built and tested on the Mac.

### Phase 0 — Measure and record (do first)

- **Timing stamps** at every hop (capture, sent, received, inference start/end, fused, drawn) and a
  latency panel on the dashboard showing median and 95th percentile per hop.
- **Session recorder and replay**: save frames, poses, sensor readings and timestamps to `data/sessions/`.
  A replay tool feeds a recording through the hub with no phones. This is what makes GPU-free
  development on the Mac possible, and gives repeatable before/after numbers.
- **Ground-truth test**: tape marks at known positions; a script reports position error.
- **Device auto-select** in `gpu_worker.py`: CUDA, else Apple GPU (MPS), else CPU.
- **CI on GitHub**: Node tests, Python tests and one replay regression on every push.

### Phase 1 — Latency

1. **One persistent binary WebSocket per phone to the worker** in place of HTTP-per-frame. The phone
   sends only when the last result is back, always the newest frame (stale frames dropped).
2. **Batched inference**: a loop takes the newest frame from every camera and runs them as one batch.
   Remove the global lock.
3. **One fast model on every frame**: pose (box + 17 keypoints). Run segmentation only every third frame
   and only for people who need a silhouette. Turn off full-resolution masks.
4. **TensorRT half-precision engines**, built once on the GPU laptop by a setup script. Published
   figures put small pose models at about 2–3 ms per image this way.
5. **Hub sends on arrival**, capped at 30 Hz, and sends outlines only when they change.
6. **Phones draw at 60 fps with prediction** from each track's velocity and timestamps, with a
   One-Euro filter to remove jitter.
7. **Better clock matching**: keep the ping reply with the shortest round trip, not an average.
8. **Step up to WebRTC video only if needed.** If Phase 0 shows upload is still the largest part
   after steps 1–7, send a hardware-encoded video track to the worker.

### Phase 2 — Every camera knows where it is (fixes A1, B, D)

The main change: **stop depending on two cameras seeing the same person.** Use the building itself.

1. **Survey walk (new, main method).** One AR phone walks through all rooms for a minute or two. It
   uploads key images with their ARCore poses, which are in real metres. The GPU laptop builds a
   reference map from them (image features + 3D points, using the hloc method: SuperPoint + LightGlue).
2. **Server relocalisation.** Any camera — Android, iPhone, fixed, in any room — sends one frame. The
   server matches it against the map and returns its full position, direction and lens value in the
   shared frame. No walking person, no markers, no overlap with another camera needed. This is what
   lets a camera behind a wall join the same map.
3. **Continuous correction for AR phones.** Relocalise every few seconds and blend the correction in, so
   drift never builds up. Handle the WebXR `reset` event. Pin the alignment to WebXR anchors.
4. **Instant join by scanning a code** as the quick path and fallback: the dashboard screen or one
   printed tag acts as the shared anchor. The existing marker code already solves this in one frame.
5. **Fixed cameras stay fixed.** Mark a camera as static, lock its pose, use the sensor only for
   gravity. If the accelerometer shows it was moved, relocalise.
6. **Real lens values.** AR phones report theirs. Others get it from the relocalisation solve, with a
   per-model table as a starting guess. Remove the fixed 68°.
7. **Keep the walk-around method as a refinement**, fixed: use every tracked person (needs Phase 3
   identities), solve all cameras together instead of in a chain, apply automatically when the error is small.
8. **Later upgrade:** swap the matcher for a learned model (MASt3R or Reloc-VGGT) if plain walls
   with little texture defeat feature matching.

**Decision point:** if browser AR proves too limiting on the test phones, the production answer is a
small native app using ARCore Cloud Anchors / ARKit shared maps. Try the web route first.

### Phase 2b — Helmet-grade accuracy (added 2026-12-05; goal: behave like Anduril's EagleEye helmet)

What is public about EagleEye: each wearer's position is known in world space (including which floor),
all devices share one live map over a mesh network, and people behind cover are shown from other
sensors' data. Anduril has not published how it localises. The methods below are from research on the
same problem. In order of value for effort:

1. **Mutual sightings — cameras calibrate off each other's wearers.** When camera A sees the person
   carrying phone B, that one sighting ties B's private AR map to A's. Phones level themselves to gravity,
   so only a turn and a shift are unknown; a sighting under a second is enough. EYE already detects
   people, so the missing piece is knowing *which* detected person carries *which* phone: match the
   person's track to the phone's own motion path. A printed tag on the helmet makes this exact and instant.
2. **One joint solve on the server, running all the time.** Put every clue — tags, relocalisations,
   mutual sightings, the same person seen by two cameras, each phone's own motion — into one robust
   pose graph (Cauchy loss so bad matches are ignored). Each phone gets a slowly changing correction
   (turn + 3D shift) instead of a one-time fit. This is the structure of COVINS / edge-assisted AR.
3. **Solve in 3D, not 2D.** The current fit is flat. Use height too, so stairs and floors work.
4. **Fixed cameras as permanent anchors.** Once a fixed camera is placed, it never drifts. Every moving
   phone it sees gets corrected against it.
5. **Estimate each camera's clock offset from the motion itself**, not only from pings: slide one
   camera's person track in time against another's until they line up (CasCalib does this). Stamp frames
   with the true capture time (`requestVideoFrameCallback`), not the send time.
6. **Real lens values per phone**: WebXR gives them in AR mode; for others, one look at a printed tag.
7. **Radio ranging (UWB) between helmets — the only method that works with no line of sight at all.**
   Small UWB modules give helmet-to-helmet distance through walls; fused with each phone's motion it
   holds the shared frame when nobody sees anybody (Cappella, VIR-SLAM). Needs extra hardware and a
   native app or a small bridge board; browsers cannot reach the phone's UWB chip.
8. **Native app instead of the browser** remains the biggest single accuracy step for the helmet itself:
   full ARCore/ARKit tracking, shared anchors, barometer for floor level.

**How to prove it:** tape 6–10 surveyed points on the floor; a wearer stands on each; log the error
between the true point and where other devices draw them. Target: under 15 cm in line of sight,
under 40 cm after 30 s behind a wall.

### Phase 3 — Tracking (fixes E)

1. **Detect at 640 px** and higher JPEG quality. Drop the "must have a mask" rule.
2. **A tracker per camera on the server** (BoT-SORT / ByteTrack, already in Ultralytics), giving stable
   local identities and keeping low-confidence detections that continue an existing track.
3. **Appearance features** (OSNet) per person for matching across cameras and after gaps.
4. **Hub matching by best overall assignment** (Hungarian) using position, appearance and local identity
   together, in place of nearest-first.
5. **Track life cycle**: tentative → confirmed → coasting → lost. A coasting track is kept 5–10 s with a
   growing uncertainty circle.
6. **True 3D when two or more cameras see a person**: triangulate the keypoints into a 3D skeleton
   (the cross-view tracking approach of Chen et al.). One camera only: floor ray plus body-height estimate, as now.

### Phase 4 — Drawing the x-ray correctly (fixes A2–A5)

1. **Decide "hidden" in the image**: project the track into my view; if none of my own detections
   overlaps it, it is hidden from me. Also use walls from the survey map / dashboard layout.
2. **Keep showing coasting tracks** as a dashed "last seen 3 s ago" figure with the uncertainty circle.
3. **Project the 3D skeleton** properly; keep the flat picture only as a fallback.
4. **Say why nothing is shown.** If the phone has no pose, show "not localised — scan the code".

### Phase 5 — Production hardening

- **Access control**: a join token inside the QR link; the hub currently accepts anyone on the network.
- **Proper certificates** (mkcert or Tailscale) so phones stop showing warnings.
- **No outside dependencies at run time**: ship the browser libraries with the app.
- **Input checks, size limits, rate limits** on every message.
- **Logs, a health page, automatic restart** of the worker.
- **One-command setup** on the GPU laptop (script or Docker with the NVIDIA runtime).
- **One version number** (`package.json` says 0.2.0, the server says 0.5).
- **Licence check.** The repo is MIT, but Ultralytics YOLO is AGPL-3.0. Shipping it in a closed or
  commercial product needs their paid licence, or a switch to an Apache-licensed model such as RTMPose.

## 5. Working across the Mac and the GPU laptop

| On the Mac (no NVIDIA GPU) | On the GPU laptop |
|---|---|
| All logic: calibration solver, fusion, matching, drawing, hub | TensorRT engine build, real frame rates |
| Simulator (`/sim`) and session replay | Real phones, real rooms, real walls |
| Unit tests and replay regressions | Record sessions; bring them back for replay |
| Worker on the Apple GPU for functional checks | The target table in section 3 |

Test run on the GPU laptop after each phase: `git pull` → setup script → `npm test` → benchmark script
prints the section 3 table → 5-minute scripted walk with 2–4 phones, recorded.

## 6. Risks

- **Relocalisation in plain rooms.** Blank walls give few features. Mitigation: codes as fallback, the learned matcher as upgrade.
- **Browser AR limits.** Camera access inside WebXR only exists on recent Android Chrome; iPhones have none. Relocalisation covers iPhones as fixed or slow-moving cameras only.
- **Wi-Fi quality** sets the floor on latency whatever the code does.
- **Calibration bounds everything.** A 5° direction error is 44 cm at 5 m.

## 7. Sources

Checked today:
- VGGT — https://arxiv.org/abs/2503.11651
- Reloc-VGGT — https://arxiv.org/abs/2512.21883
- VGGT-SLAM — https://arxiv.org/abs/2505.12549
- Reconstructing People, Places, and Cameras (HSfM), CVPR 2025 — https://arxiv.org/abs/2412.17806
- Online Marker-free Extrinsic Camera Calibration using Person Keypoint Detections — https://arxiv.org/abs/2209.07393
- Multi-camera calibration from pedestrians (Sensors 2019) — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6891296/
- Simultaneous Calibration and Tracking with a Network of Non-Overlapping Sensors, CVPR 2004 — https://mlanthology.org/cvpr/2004/rahimi2004cvpr-simultaneous/
- Cross-View Tracking for Multi-Human 3D Pose Estimation at over 100 FPS, CVPR 2020 — https://arxiv.org/abs/2003.03972
- MCBLT / BEV-SUSHI multi-camera 3D tracking — https://arxiv.org/abs/2412.00692
- Online 3D multi-camera perception (AI City 2025) — https://arxiv.org/abs/2509.09946
- Unified 3D perception for outside-in multi-camera systems — https://arxiv.org/abs/2601.10819
- YOLO26 docs and TensorRT export — https://docs.ultralytics.com/models/yolo26/ , https://docs.ultralytics.com/integrations/tensorrt
- YOLO26 pose latency table — https://docs.roboflow.com/models/supported-models/yolo26
- WebRTC / WebCodecs / WebTransport comparison — https://webrtchacks.com/webcodecs-webtransport-and-webrtc/
- WebXR Raw Camera Access — https://immersive-web.github.io/raw-camera-access
- Browser colocation is still experimental and vendor-specific — https://www.uploadvr.com/quest-web-browser-experimental-colocation-webxr/
- X-ray vs cutaway vs multi-view display study (Purdue) — https://par.nsf.gov/biblio/10390192

Added 2026-12-24 for round 6:
- LaMAR: Benchmarking Localization and Mapping for Augmented Reality, ECCV 2022 — https://arxiv.org/abs/2210.10770
- SplatTether: tightly coupled visual-inertial localization with 3D Gaussian Splatting maps — https://arxiv.org/abs/2611.35452
- Keystone: Proper Refinement Matters More Than Accurate SfM Initialization — https://arxiv.org/abs/2611.39121

Added 2026-12-05 for Phase 2b:
- Co-located Mobile AR from Brief Mutual Sightings of Users — https://arxiv.org/pdf/2611.18679
- Ego-Motion Alignment from Face Detections for Collaborative AR — https://arxiv.org/pdf/2010.02153.pdf
- Cappella: multi-user AR with UWB + VIO, no infrastructure — https://arxiv.org/abs/2111.00174
- VIR-SLAM (visual, inertial, ranging) — https://arxiv.org/pdf/2006.00420
- Decentralized Visual-Inertial-UWB fusion for swarms — https://arxiv.org/pdf/2003.05138.pdf
- COVINS: collaborative visual-inertial SLAM with a server — https://arxiv.org/pdf/2108.05756
- eCAR: edge-assisted collaborative AR — https://arxiv.org/pdf/2405.06872
- CasCalib: calibration + time offset from people, unsynchronised cameras — https://arxiv.org/html/2405.06845v1
- Coordinate-system alignment from device poses — https://par.nsf.gov/servlets/purl/10438720
- EagleEye public description — https://techcrunch.com/2025/10/13/andurils-new-eagleeye-mr-helmet-sees-palmer-luckey-return-to-his-vr-roots

Well-known works cited from memory, not re-checked today: ByteTrack (ECCV 2022), BoT-SORT (2022),
OSNet (ICCV 2019), hloc (CVPR 2019), SuperPoint (2018), LightGlue (ICCV 2023), MASt3R (2024),
MASt3R-SLAM (2025), One-Euro filter (CHI 2012), AprilTag (ICRA 2011).

`RESEARCH.md` cites STARC (arXiv 2509.15507); a search today did not find it, so treat it as unconfirmed.
