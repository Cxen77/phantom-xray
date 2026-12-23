// Run: node test/detector_autocal.test.js
'use strict';
const assert = require('assert');
const D = require('../public/js/detector.js');
const { AutoCalSolver } = require('../lib/autocal.js');
const { Fusion } = require('../lib/fusion.js');
const ParallaxTracker = require('../public/js/parallax.js');
const EyeXR = require('../public/js/xr.js');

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

// 8. Seated person with bent knees / flickering ankles stays steady (no back-and-forth depth jump)
const prSeatNose = G.project(lowCam, [0.4, 3.0, 1.18]);
const prSeatShL = G.project(lowCam, [0.2, 3.0, 1.00]), prSeatShR = G.project(lowCam, [0.6, 3.0, 1.00]);
const prSeatHipL = G.project(lowCam, [0.26, 3.0, 0.46]), prSeatHipR = G.project(lowCam, [0.54, 3.0, 0.46]);
const prSeatKnee = G.project(lowCam, [0.4, 2.55, 0.48]), prSeatAnkle = G.project(lowCam, [0.4, 2.75, 0.14]);
const kpSitA = Array.from({ length: 17 }, () => [0, 0, 0]);
kpSitA[0] = [prSeatNose[0], prSeatNose[1], 0.95];
kpSitA[5] = [prSeatShL[0], prSeatShL[1], 0.95]; kpSitA[6] = [prSeatShR[0], prSeatShR[1], 0.95];
kpSitA[11] = [prSeatHipL[0], prSeatHipL[1], 0.9]; kpSitA[12] = [prSeatHipR[0], prSeatHipR[1], 0.9];
const kpSitB = kpSitA.map(k => k.slice());
kpSitB[13] = [prSeatKnee[0], prSeatKnee[1], 0.85]; kpSitB[14] = [prSeatKnee[0], prSeatKnee[1], 0.85];
kpSitB[15] = [prSeatAnkle[0], prSeatAnkle[1], 0.6]; kpSitB[16] = [prSeatAnkle[0], prSeatAnkle[1], 0.6];
const sitBox = [prSeatShL[0] - 20, prSeatNose[1] - 25, (prSeatShR[0] - prSeatShL[0]) + 40, (prSeatAnkle[1] - prSeatNose[1]) + 30];
const sA = G.bboxToWorld(lowCam, sitBox, null, { kp: kpSitA });
const sB = G.bboxToWorld(lowCam, sitBox, [prSeatAnkle[0], prSeatAnkle[1] + 5], { kp: kpSitB });
const sitSpread = (sA && sB) ? Math.hypot(sA.x - sB.x, sA.y - sB.y) : 99;
ok(sitSpread < 0.35 && Math.hypot(sB.x - 0.4, sB.y - 3.0) < 0.35,
  `seated person depth stays steady across ankle/knee flicker (delta ${sitSpread.toFixed(2)}m)`);

// 9. Sawtooth depth oscillation stays 1 calm track (never splits into T2..T6)
const fusSit = new Fusion();
for (let k = 0; k < 12; k++) {
  const yOsc = (k % 2 === 0) ? 2.4 : 4.2;
  fusSit.ingest('camS', [{ cls: 'person', tid: 1, x: 0.4, y: yOsc, ux: 0, uy: 1, sigR: 0.5, sigT: 0.25, h: 1.7, w: 0.5 }], 1000 + k * 80);
}
const sitSnap = fusSit.snapshot(2000);
ok(sitSnap.length === 1 && sitSnap[0].id === 1 && Math.abs(sitSnap[0].vy) < 0.4,
  `sawtooth depth oscillation keeps 1 track with calm velocity (tracks=${sitSnap.length}, id=${sitSnap[0] && sitSnap[0].id}, vy=${sitSnap[0] && sitSnap[0].vy})`);

// 10. Extreme single-frame spike + low-score noise from real log (does not move track or create phantom IDs)
const fusLog = new Fusion();
const ptsReal = [
  [4.3, -3.5, 0.75], [4.4, -3.6, 0.80], [4.5, -3.5, 0.78], [13.5, -10.8, 0.77],
  [4.4, -3.5, 0.72], [26.6, -15.3, 0.78], [4.3, -3.4, 0.70], [3.9, -1.3, 0.55], [4.5, -3.6, 0.75],
];
ptsReal.forEach(([x, y, score], k) => {
  const dets = [{ cls: 'person', tid: 3, x, y, score, h: 1.7, w: 0.5 }];
  if (k < 4) dets.push({ cls: 'person', tid: 99, x: 1.5, y: -0.5, score: 0.38, h: 1.7, w: 0.5 });
  fusLog.ingest('camLog', dets, 2000 + k * 150);
});
const logSnap = fusLog.snapshot(3400);
ok(logSnap.length === 1 && logSnap[0].id === 1 && Math.hypot(logSnap[0].x - 4.4, logSnap[0].y + 3.5) < 0.45,
  `outlier spikes & low-conf ghosts suppressed cleanly (tracks=${logSnap.length}, pos=${logSnap[0] && logSnap[0].x},${logSnap[0] && logSnap[0].y})`);

// 11. Hardware WebXR depth overrides cropped-leg/turn uncertainty accurately
const hwEst = G.bboxToWorld(lowCam, sitBox, [prSeatAnkle[0], prSeatAnkle[1] + 250], { kp: kpSitA, hwDepth: 2.98, turnRate: 30 });
const hwNoKp = G.bboxToWorld(lowCam, sitBox, [prSeatAnkle[0], prSeatAnkle[1] + 250], { hwDepth: 2.98 });
ok(hwEst && Math.hypot(hwEst.x - 0.4, hwEst.y - 3.0) < 0.35 && hwEst.sigR < 0.65 && hwNoKp && Math.hypot(hwNoKp.x - 0.4, hwNoKp.y - 3.0) < 0.35,
  `hardware depth places person accurately despite bad foot ray (${hwEst && hwEst.x.toFixed(2)}, ${hwEst && hwEst.y.toFixed(2)}, sigR=${hwEst && hwEst.sigR.toFixed(2)})`);

// 12. AI Metric Depth (`aiDepth`) anchors seated / cropped-leg person cleanly
const aiEst = G.bboxToWorld(lowCam, sitBox, [prSeatAnkle[0], prSeatAnkle[1] + 250], { kp: kpSitA, aiDepth: 2.98 });
ok(aiEst && Math.hypot(aiEst.x - 0.4, aiEst.y - 3.0) < 0.30 && aiEst.sigR < 0.55,
  `AI metric depth stabilizes seated range (${aiEst && aiEst.x.toFixed(2)}, ${aiEst && aiEst.y.toFixed(2)}, sigR=${aiEst && aiEst.sigR.toFixed(2)})`);

// 13. ParallaxTracker disentangles camera motion from person motion
const pxFB = new ParallaxTracker();
// 13a: Camera steps forward & back while target is stationary at [0.4, 3.0], despite +25% noisy depth jumps
const fbErrs = [];
for (let k = 0; k < 10; k++) {
  const cy = k < 5 ? k * 0.14 : (9 - k) * 0.14;
  const dx = 0.4, dy = 3.0 - cy, trueD = Math.hypot(dx, dy);
  const noisyD = trueD * (k % 2 === 0 ? 1.24 : 0.86);
  const ux = dx / trueD, uy = dy / trueD;
  const out = pxFB.refine(1, { C: [0, cy, 1.3] }, { x: ux * noisyD, y: cy + uy * noisyD, dist: noisyD, ux, uy, sigR: 0.32, sigT: 0.18 }, 1000 + k * 100);
  if (k >= 2) fbErrs.push(Math.hypot(out.x - 0.4, out.y - 3.0));
}
ok(Math.max(...fbErrs) < 0.45, `camera forward/back motion keeps stationary person locked (maxErr=${Math.max(...fbErrs).toFixed(2)}m)`);

// 13b: Camera sways sideways (0 -> 0.55m baseline) viewing [0.4, 3.0] with systematic +35% monocular bias
const pxSide = new ParallaxTracker();
let lastSide = null;
for (let k = 0; k < 8; k++) {
  const cx = k * 0.08;
  const dx = 0.4 - cx, dy = 3.0, trueD = Math.hypot(dx, dy);
  const biasedD = trueD * 1.35;
  const ux = dx / trueD, uy = dy / trueD;
  lastSide = pxSide.refine(2, { C: [cx, 0, 1.3] }, { x: cx + ux * biasedD, y: uy * biasedD, dist: biasedD, ux, uy, sigR: 0.45, sigT: 0.14 }, 2000 + k * 120);
}
ok(lastSide && lastSide.egoMode === 'parallax' && Math.hypot(lastSide.x - 0.4, lastSide.y - 3.0) < 0.30,
  `sideways camera parallax triangulates true range despite biased monocular depth (mode=${lastSide && lastSide.egoMode}, pos=${lastSide && lastSide.x.toFixed(2)},${lastSide && lastSide.y.toFixed(2)})`);

// 13c: Stationary camera sees person actually walking away (must NOT stay locked on anchor)
let lastWalk = null;
for (let k = 0; k < 8; k++) {
  const trueY = 3.0 + k * 0.25;
  const dx = 0.4, dy = trueY, d = Math.hypot(dx, dy);
  lastWalk = pxSide.refine(3, { C: [0, 0, 1.3] }, { x: 0.4, y: trueY, dist: d, ux: dx / d, uy: dy / d, sigR: 0.25, sigT: 0.16 }, 5000 + k * 120);
}
ok(lastWalk && lastWalk.egoMode === 'move' && Math.abs(lastWalk.y - 4.75) < 0.25,
  `real walking person breaks static lock cleanly (mode=${lastWalk && lastWalk.egoMode}, y=${lastWalk && lastWalk.y.toFixed(2)})`);

// 14. Fusion re-identifies same person across a 3.2s turn-away gap + 2.5m radial depth shift (no P3/P4 split)
const fusTurn = new Fusion();
const jacket = [30, 20, 10, 5, 5, 5, 5, 5, 5, 5, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
for (let k = 0; k < 5; k++) {
  fusTurn.ingest('camA', [{ cls: 'person', tid: 1, app: jacket, x: 0.88, y: -1.88, ux: 0.89, uy: -0.45, sigR: 0.32, sigT: 0.22, h: 1.7, w: 0.5, score: 0.83 }], 1000 + k * 150);
}
// Phone turns away 3.2s, worker resets tid 1->3 and depth jumps 1.2m -> 3.0m radially along view corridor
fusTurn.ingest('camA', [{ cls: 'person', tid: 3, app: jacket, x: 3.16, y: -0.61, ux: 0.89, uy: 0.45, sigR: 0.38, sigT: 0.22, h: 1.7, w: 0.5, score: 0.80 }], 4900);
const turnSnap = fusTurn.snapshot(5000);
ok(turnSnap.length === 1 && turnSnap[0].id === 1,
  `turn-away with radial depth shift + tid change stays single track (tracks=${turnSnap.length}, id=${turnSnap[0] && turnSnap[0].id})`);

// 15. Close-range handheld camera (1.2m high looking 0.8m away) must NOT enter ceiling-camera steep fallback
const closeCam = G.lookAt([0, 0, 1.2], [0, 1.4, 0.45], 640, 360, 68);
const prClose = G.project(closeCam, [0.1, 0.82, 0.0]);
const closeBox = [prClose[0] - 80, Math.max(0, prClose[1] - 260), 160, 260];
const kpClose = kpSitA.map(k => [k[0] + (prClose[0] - prSeatAnkle[0]), k[1] - 40, k[2]]);
const closeEst = G.bboxToWorld(closeCam, closeBox, [prClose[0], prClose[1]], { kp: kpClose, aiDepth: 0.88 });
ok(closeEst && !closeEst.steep && Math.abs(closeEst.dist - 0.88) < 0.25 && closeEst.sigR < 0.30,
  `close handheld phone does not hit steep z=0.85 fallback (dist=${closeEst && closeEst.dist.toFixed(2)}, sigR=${closeEst && closeEst.sigR.toFixed(2)})`);

// 16. EyeXR GPS-denied VIO runaway guard blocks blank-wall 0 -> 9.81 -> 1.61m teleport
const xrTest = new EyeXR();
const R_id = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
// Seed steady initial pose at C=[0.03, -0.01, 1.2]
xrTest._stabilize(R_id, [0.03, -0.01, 1.2], 1000, false);
// Simulate blank-wall runaway sprint up to 9.81m and sudden snap-back to 1.61m (from eye.log.jsonl lines 498-520)
const runPts = [
  [0.2, -0.04, 1.2], [0.8, -0.15, 1.2], [1.9, -0.4, 1.15], [3.5, -0.65, 1.1],
  [6.1, -1.1, 1.25], [9.81, -1.87, 1.41], [1.61, -1.25, 1.42]
];
let maxDrift = 0;
runPts.forEach((rawC, k) => {
  const out = xrTest._stabilize(R_id, rawC, 1250 + k * 250, false);
  maxDrift = Math.max(maxDrift, Math.hypot(out.C[0] - 0.03, out.C[1] + 0.01));
});
ok(xrTest.vioFixes >= 4 && maxDrift < 0.30,
  `VIO runaway guard absorbs featureless 10m drift + snapback cleanly (fixes=${xrTest.vioFixes}, maxDrift=${maxDrift.toFixed(3)}m)`);

// 17. Fusion 60s gallery revives original Person 1 after 12s turn-away (> 8s coastTtl) while dropping 8s ghost
const fusGal = new Fusion();
const jacket17 = [35, 25, 10, 5, 5, 5, 5, 5, 5, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
for (let k = 0; k < 5; k++) {
  fusGal.ingest('camA', [{ cls: 'person', tid: 1, app: jacket17, x: -1.1, y: 1.9, sigR: 0.28, sigT: 0.22, h: 1.7, w: 0.5, score: 0.85 }], 1000 + k * 150);
}
const emptyAfter8s = fusGal.snapshot(1600 + 9500);
fusGal.ingest('camA', [{ cls: 'person', tid: 1, app: jacket17, x: -0.75, y: 2.05, sigR: 0.28, sigT: 0.22, h: 1.7, w: 0.5, score: 0.78 }], 13500);
const revivedSnap = fusGal.snapshot(13600);
ok(emptyAfter8s.length === 0 && revivedSnap.length === 1 && revivedSnap[0].id === 1,
  `60s Fusion gallery drops 8s coast ghost yet revives original id=1 after 12s turn-away (ghosts=${emptyAfter8s.length}, revived_id=${revivedSnap[0] && revivedSnap[0].id})`);

// 18. EyeXR RD-VIO guard blocks 0.65m/s lateral + vertical VIO drift during stationary wrist rotation
const xrRot = new EyeXR();
xrRot._imuLinEma = 0.12; xrRot._lastImuT = 2000;
const rotY = (deg) => { const c = Math.cos(deg * Math.PI / 180), s = Math.sin(deg * Math.PI / 180); return [[c, 0, -s], [0, 1, 0], [s, 0, c]]; };
xrRot._stabilize(rotY(90), [0.07, 1.11, -0.02], 1000, false);
let rotMaxDrift = 0;
for (let k = 1; k <= 16; k++) {
  const tMs = 1000 + k * 250;
  xrRot._lastImuT = tMs;
  const yawDeg = 90 - k * 6.2; // 100 deg wrist turn (~25 deg/s) while standing in one place
  const fakeC = [0.07 - k * 0.08, 1.11 + k * 0.05, -0.02 - k * 0.12]; // spurious ~0.6m/s horizontal + 0.8m vertical drift
  const out = xrRot._stabilize(rotY(yawDeg), fakeC, tMs, false);
  rotMaxDrift = Math.max(rotMaxDrift, Math.hypot(out.C[0] - 0.07, out.C[1] - 1.11, out.C[2] + 0.02));
}
ok(rotMaxDrift < 0.45 && xrRot.vioFixes >= 5,
  `RD-VIO rotation-drift clamp holds stationary phone during 100deg wrist pan (maxDrift=${rotMaxDrift.toFixed(3)}m, fixes=${xrRot.vioFixes})`);

// 19. ParallaxTracker holds seated person steady during fast camera rotation & 8s pan-away gap when sceneStatic=true
const pxScene = new ParallaxTracker();
for (let k = 0; k < 5; k++) {
  const dx = 1.8, dy = 0.7, d = Math.hypot(dx, dy);
  pxScene.refine(2, { C: [0, 0, 1.3] }, { x: 1.8, y: 0.7, dist: d, ux: dx / d, uy: dy / d, sigR: 0.25, sigT: 0.16 }, 1000 + k * 200, { turnRate: 2, sceneStatic: true, pureRot: false });
}
let maxRotJump = 0, lastMode19 = '';
for (let k = 0; k < 8; k++) {
  // After 6s away, phone turns rapidly with spurious +/-0.25m ARCore jitter & 1.04m..2.07m noisy depth
  const cx = (k % 2 ? 0.20 : -0.18), cy = (k % 2 ? -0.15 : 0.22);
  const noisyD = k % 2 ? 1.04 : 2.07;
  const dx = 1.8 - cx + (k % 2 ? 0.35 : -0.35), dy = 0.7 - cy + 0.25, uLen = Math.hypot(dx, dy);
  const out = pxScene.refine(2, { C: [cx, cy, 1.3] }, { x: cx + (dx / uLen) * noisyD, y: cy + (dy / uLen) * noisyD, dist: noisyD, ux: dx / uLen, uy: dy / uLen, sigR: 0.32, sigT: 0.18 }, 8000 + k * 250, { turnRate: 35, sceneStatic: true, pureRot: true });
  lastMode19 = out.egoMode;
  maxRotJump = Math.max(maxRotJump, Math.hypot(out.x - 1.8, out.y - 0.7));
}
let brokeWalk19 = '';
for (let k = 0; k < 8; k++) {
  const wy = 0.7 + k * 0.28, wd = Math.hypot(1.8, wy);
  const out = pxScene.refine(2, { C: [0, 0, 1.3] }, { x: 1.8, y: wy, dist: wd, ux: 1.8 / wd, uy: wy / wd, sigR: 0.24, sigT: 0.16 }, 11000 + k * 140, { turnRate: 0, sceneStatic: false, pureRot: false });
  brokeWalk19 = out.egoMode;
}
ok(lastMode19 === 'scene-lock' && maxRotJump < 0.25 && brokeWalk19 === 'move',
  `scene-lock holds seated person steady across rotation + 6s gap yet unlocks cleanly on walk (mode=${lastMode19}, maxJump=${maxRotJump.toFixed(3)}m, walk=${brokeWalk19})`);

// 20. EyeXR blocks sub-threshold 0.16m/s slow VIO horizontal & vertical sink during camera rotation & pureRot vision check
const xrSlow = new EyeXR();
xrSlow._imuLinEma = 0.12; xrSlow._lastImuT = 2000;
xrSlow.setVisionMotion({ pureRot: true }, 1000);
xrSlow._stabilize(rotY(0), [0.0, 1.21, 0.0], 1000, false);
let slowMaxXY = 0, slowMaxZ = 0;
for (let k = 1; k <= 24; k++) {
  const tMs = 1000 + k * 250;
  xrSlow._lastImuT = tMs;
  xrSlow.setVisionMotion({ pureRot: true }, tMs);
  // Slow ~0.16 m/s creep in X/Z plus -0.10 m/s height drop (old speed>0.28 guard missed this completely!)
  const fakeC = [k * 0.04, 1.21 - k * 0.025, -k * 0.03];
  const out = xrSlow._stabilize(rotY(k * 6.0), fakeC, tMs, false);
  slowMaxXY = Math.max(slowMaxXY, Math.hypot(out.C[0], out.C[2]));
  slowMaxZ = Math.max(slowMaxZ, Math.abs(out.C[1] - 1.21));
}
ok(slowMaxXY < 0.15 && slowMaxZ < 0.08,
  `EyeXR blocks slow 0.16m/s horizontal + vertical sink during rotation (maxXY=${slowMaxXY.toFixed(3)}m, maxZ=${slowMaxZ.toFixed(3)}m)`);

console.log(fails ? `\n${fails} FAILED` : '\nall detector + autocal + fusion tests passed');
process.exit(fails ? 1 : 0);
