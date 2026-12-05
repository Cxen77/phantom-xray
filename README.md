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
cd eye
node server.js          # Node 18+; no npm install needed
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
server.js            HTTPS/HTTP + WebSocket hub, WebRTC signalling, layout, fusion broadcast (15 Hz)
lib/ws.js            dependency-free WebSocket server
lib/fusion.js        multi-camera track fusion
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
