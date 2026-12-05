// Run: node test/detector_autocal.test.js
'use strict';
const assert = require('assert');
const D = require('../public/js/detector.js');
const { AutoCalSolver } = require('../lib/autocal.js');
const { Fusion } = require('../lib/fusion.js');

let fails = 0;
const ok = (cond, msg) => { console.log((cond ? 'PASS ' : 'FAIL ') + msg); if (!cond) fails++; };

// 1. Keypoint body outline (full standing pose + arms raised)
const kpFull = [
  [300, 80, 0.9], [292, 74, 0.9], [308, 74, 0.9], [285, 80, 0.7], [315, 80, 0.7], // head 0..4
  [265, 130, 0.9], [335, 130, 0.9], // shoulders 5,6
  [215, 130, 0.85], [385, 130, 0.85], // elbows out 7,8
  [175, 100, 0.8], [425, 100, 0.8], // wrists raised 9,10
  [275, 240, 0.9], [325, 240, 0.9], // hips 11,12
  [265, 340, 0.85], [335, 340, 0.85], // knees 13,14
  [255, 440, 0.85], [345, 440, 0.85], // ankles 15,16
];
const olFull = D.bodyOutlineFromKp(kpFull, [170, 50, 260, 410]);
ok(Array.isArray(olFull) && olFull.length >= 20 && olFull.every(p => isFinite(p[0]) && isFinite(p[1])),
  `full pose outline generated (${olFull && olFull.length} pts)`);
// Verify contour covers arms horizontally beyond torso and legs vertically
const olXs = olFull.map(p => p[0]), olYs = olFull.map(p => p[1]);
ok(Math.min(...olXs) < 200 && Math.max(...olXs) > 400, 'outline follows outstretched arms');
ok(Math.min(...olYs) < 75 && Math.max(...olYs) > 420, 'outline covers head to ankles');

// 2. Cropped upper-body pose (only nose + eyes + shoulders visible)
const kpUpper = Array.from({ length: 17 }, () => [0, 0, 0]);
kpUpper[0] = [300, 120, 0.9]; kpUpper[1] = [290, 110, 0.9]; kpUpper[2] = [310, 110, 0.9];
kpUpper[5] = [250, 190, 0.9]; kpUpper[6] = [350, 190, 0.9];
const olUpper = D.bodyOutlineFromKp(kpUpper, [230, 90, 140, 380]);
ok(Array.isArray(olUpper) && olUpper.length >= 16, `cropped upper-body outline generated (${olUpper && olUpper.length} pts)`);
const estFt = D.estimateFoot(kpUpper, [230, 90, 140, 380], 480);
ok(estFt && estFt.estimated && estFt[1] > 480, `estimated virtual foot below cropped frame (y=${estFt && estFt[1].toFixed(0)})`);

// 3. BodyPix mask contour extraction (T-shaped silhouette, including saddle test)
const mw = 160, mh = 120;
const maskData = new Uint8Array(mw * mh);
for (let y = 20; y < 105; y++) for (let x = 70; x < 90; x++) maskData[y * mw + x] = 1; // torso/legs
for (let y = 32; y < 44; y++) for (let x = 50; x < 110; x++) maskData[y * mw + x] = 1; // arms
for (let y = 14; y < 26; y++) for (let x = 74; x < 86; x++) maskData[y * mw + x] = 1; // head
const olMask = D.outlineFromMask({ width: mw, height: mh, data: maskData }, { bbox: [190, 50, 260, 380] }, 640, 480);
ok(Array.isArray(olMask) && olMask.length >= 16, `mask contour extracted (${olMask && olMask.length} pts)`);

// 4. DedupePeople merges body + overlapping head box, keeps 2 separate people
const deduped1 = D.dedupePeople([
  { cls: 'person', bbox: [100, 60, 180, 360], score: 0.7, kp: null },
  { cls: 'person', bbox: [150, 40, 70, 80], score: 0.8, kp: kpFull }, // head/upper inside/above body
]);
ok(deduped1.length === 1 && deduped1[0].kp === kpFull, 'dedupePeople merges overlapping head + body into 1 person with kp');

const deduped2 = D.dedupePeople([
  { cls: 'person', bbox: [80, 60, 150, 360], score: 0.8, kp: kpFull },
  { cls: 'person', bbox: [360, 70, 140, 340], score: 0.75, kp: null },
]);
ok(deduped2.length === 2, 'dedupePeople keeps 2 distinct people');

// 5. Low-FPS AutoCal (~1.9 fps = 526ms interval, 7 sightings)
const ac = new AutoCalSolver();
const theta = 0.8, cs = Math.cos(theta), sn = Math.sin(theta), tx = 2.1, ty = -1.3;
for (let i = 0; i < 9; i++) {
  const t1 = 10000 + i * 525;
  const wx = i * 0.45, wy = 2.0 + Math.sin(i * 0.5) * 0.6;
  ac.add('__world__', 1, [{ t: t1, x: wx, y: wy }], false, true);
  // Second slow camera sees same person slightly offset in timestamp
  const t2 = t1 + 180;
  const x2 = i * 0.45 + 0.15, y2 = 2.0 + Math.sin((i + 0.35) * 0.5) * 0.6;
  // Wait: compute exact rigid inverse at interpolated true path
  const tWalk = t2 - 10000;
  const ix = (tWalk / 525) * 0.45, iy = 2.0 + Math.sin((tWalk / 525) * 0.5) * 0.6;
  const lx = cs * (ix - tx) + sn * (iy - ty);
  const ly = -sn * (ix - tx) + cs * (iy - ty);
  ac.add('cam2', 1, [{ t: t2, x: lx, y: ly }], false, true);
}
const solved = ac.solve('__world__', ['__world__', 'cam2']);
ok(solved.results.cam2 && solved.results.cam2.err < 0.25,
  `slow 1.9fps camera auto-aligned in 7 sightings (err=${solved.results.cam2 ? solved.results.cam2.err.toFixed(3) : 'none'})`);

// 6. Low-FPS Fusion confirms track in 3 hits + merges disjoint duplicates (no 2->3->4 bounce!)
const fus = new Fusion();
fus.ingest('cam1', [{ cls: 'person', x: 1.0, y: 3.6, h: 1.7, w: 0.5, ux: 0, uy: 1, sigR: 0.85, sigT: 0.25, ol: [[0.2, 0], [0.8, 0], [0.5, 1]] }], 1000);
fus.ingest('cam1', [{ cls: 'person', x: 1.0, y: 3.55, h: 1.7, w: 0.5, ux: 0, uy: 1, sigR: 0.85, sigT: 0.25, ol: [[0.2, 0], [0.8, 0], [0.5, 1]] }], 1250);
fus.ingest('cam1', [{ cls: 'person', x: 1.0, y: 3.5, h: 1.7, w: 0.5, ux: 0, uy: 1, sigR: 0.85, sigT: 0.25, ol: [[0.2, 0], [0.8, 0], [0.5, 1]] }], 1500);
// Second orthogonal camera sees the SAME person with 0.65m radial offset along X, plus a 2nd person at (2.8, 3.0)
fus.ingest('cam2', [
  { cls: 'person', x: 1.45, y: 3.05, h: 1.7, w: 0.5, ux: 1, uy: 0, sigR: 0.85, sigT: 0.22 },
  { cls: 'person', x: 2.8, y: 3.0, h: 1.7, w: 0.5, ux: 1, uy: 0, sigR: 0.45, sigT: 0.22 },
], 1600);
fus.ingest('cam2', [
  { cls: 'person', x: 1.4, y: 3.02, h: 1.7, w: 0.5, ux: 1, uy: 0, sigR: 0.85, sigT: 0.22 },
  { cls: 'person', x: 2.8, y: 3.0, h: 1.7, w: 0.5, ux: 1, uy: 0, sigR: 0.45, sigT: 0.22 },
], 1800);
fus.ingest('cam2', [
  { cls: 'person', x: 1.38, y: 3.0, h: 1.7, w: 0.5, ux: 1, uy: 0, sigR: 0.85, sigT: 0.22 },
  { cls: 'person', x: 2.8, y: 3.0, h: 1.7, w: 0.5, ux: 1, uy: 0, sigR: 0.45, sigT: 0.22 },
], 2000);
const snap = fus.snapshot(2050);
ok(snap.length === 2, `covariance fusion + merge keeps exact 2 tracks instead of 3-4 (got ${snap.length})`);
const p1 = snap.find(t => t.x < 2.0);
ok(p1 && p1.seenBy.length === 2 && Math.hypot(p1.x - 1.0, p1.y - 3.0) < 0.45,
  `cross-camera triangulation converges near (1.0, 3.0): got (${p1 && p1.x}, ${p1 && p1.y})`);

// Verify same-camera 2 close people (0.9m apart) are NOT merged together
const fus2 = new Fusion();
for (let k = 0; k < 3; k++) {
  fus2.ingest('cam1', [
    { cls: 'person', x: 1.0, y: 2.0, h: 1.7, w: 0.5 },
    { cls: 'person', x: 1.9, y: 2.0, h: 1.7, w: 0.5 },
  ], 1000 + k * 200);
}
ok(fus2.snapshot(1500).length === 2, 'two real people 0.9m apart seen by same camera stay 2 tracks');

// 7. MonoLoco stature depth for legs hidden behind desk/bed (Geom.bboxToWorld with kp)
const G = require('../public/js/geom.js');
const lowCam = G.lookAt([0, 0, 1.2], [0, 3.5, 1.0], 1280, 720, 68);
const px = 0.4, py = 3.5;
const prNose = G.project(lowCam, [px, py, 1.58]);
const prShL = G.project(lowCam, [px - 0.2, py, 1.40]), prShR = G.project(lowCam, [px + 0.2, py, 1.40]);
const prHipL = G.project(lowCam, [px - 0.14, py, 0.86]), prHipR = G.project(lowCam, [px + 0.14, py, 0.86]);
const kpOcc = Array.from({ length: 17 }, () => [0, 0, 0]);
kpOcc[0] = [prNose[0], prNose[1], 0.95];
kpOcc[5] = [prShL[0], prShL[1], 0.95]; kpOcc[6] = [prShR[0], prShR[1], 0.95];
kpOcc[11] = [prHipL[0], prHipL[1], 0.9]; kpOcc[12] = [prHipR[0], prHipR[1], 0.9];
const occBox = [prShL[0] - 20, prNose[1] - 25, (prShR[0] - prShL[0]) + 40, (prHipL[1] - prNose[1]) + 30];
const estOcc = G.bboxToWorld(lowCam, occBox, null, { kp: kpOcc });
ok(estOcc && Math.hypot(estOcc.x - px, estOcc.y - py) < 0.35,
  `occluded-legs person localized accurately via stature depth (${estOcc && estOcc.x.toFixed(2)}, ${estOcc && estOcc.y.toFixed(2)} vs 0.40, 3.50)`);

console.log(fails ? `\n${fails} FAILED` : '\nall detector + autocal + fusion tests passed');
process.exit(fails ? 1 : 0);
