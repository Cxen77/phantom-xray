// 3D skeletons from several cameras, and floors. Run: node test/skeleton.test.js
'use strict';
const G = require('../public/js/geom.js');
const S = require('../lib/skeleton3d.js');
const { Fusion } = require('../lib/fusion.js');

let fails = 0;
const ok = (c, m) => { console.log((c ? 'PASS ' : 'FAIL ') + m); if (!c) fails++; };
const W = 960, H = 540;
let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
const gauss = () => { let s = 0; for (let i = 0; i < 6; i++) s += rnd(); return s - 3; };

/** A standing person (17 COCO joints, world metres) at (x, y) on floor z0, facing +y. */
function body(x, y, z0 = 0, h = 1.75, armUp = 0) {
  const k = h / 1.75;
  const p = (dx, dz) => [x + dx * k, y, z0 + dz * k];
  return [p(0, 1.62), p(-0.03, 1.66), p(0.03, 1.66), p(-0.07, 1.64), p(0.07, 1.64),
    p(-0.19, 1.44), p(0.19, 1.44), p(-0.24, 1.15 + armUp), p(0.24, 1.15), p(-0.26, 0.88 + 2 * armUp), p(0.26, 0.88),
    p(-0.11, 0.95), p(0.11, 0.95), p(-0.12, 0.51), p(0.12, 0.51), p(-0.12, 0.08), p(0.12, 0.08)];
}
const view = (cam, joints, noisePx = 1.5, hide = []) => ({
  cam: G.wireCam(cam), t: 0,
  kp: G.wireKp(joints.map((P, i) => { const q = G.project(cam, P); return [q[0] + noisePx * gauss(), q[1] + noisePx * gauss(), hide.includes(i) ? 0.05 : 0.9]; }), W, H) });
const err3 = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

const camA = G.lookAt([0, 0, 2.4], [2, 4, 1], W, H, 70);
const camB = G.lookAt([5, 1, 2.2], [2, 4, 1], W, H, 75);
const camC = G.lookAt([2, 9, 2.6], [2, 4, 1], W, H, 65);
const truth = body(2, 4, 0, 1.78, 0.25);

// two cameras -> joints in 3D
const two = S.triangulate([view(camA, truth), view(camB, truth)].map(v => ({ ...v, cam: S.cleanCam(v.cam), kp: S.cleanKp(v.kp) })));
const e2 = two ? truth.map((P, i) => two.joints[i] ? err3(P, two.joints[i]) : 9) : [9];
const mean2 = e2.reduce((a, b) => a + b, 0) / e2.length;
console.log(`  2 cameras: ${two ? two.n : 0} joints, mean error ${(mean2 * 100).toFixed(1)} cm, worst ${(Math.max(...e2) * 100).toFixed(1)} cm`);
ok(two && two.n === 17 && mean2 < 0.04 && Math.max(...e2) < 0.10, 'two cameras give every joint in 3D (within 4 cm on average)');
const m = S.measure(two.joints);
ok(Math.abs(m.h - 1.78) < 0.08 && Math.abs(m.foot) < 0.06, `standing height measured ${m.h.toFixed(2)} m (true 1.78), feet at ${m.foot.toFixed(2)} m`);

// a joint one camera got wrong is dropped when a third camera disagrees
const bad = view(camB, truth); bad.kp[9] = [bad.kp[9][0] + 0.08, bad.kp[9][1] - 0.05, 0.9];
const three = S.triangulate([view(camA, truth), bad, view(camC, truth)].map(v => ({ ...v, cam: S.cleanCam(v.cam), kp: S.cleanKp(v.kp) })));
ok(three && three.joints[9] && err3(three.joints[9], truth[9]) < 0.06, `a joint mistaken by one camera is outvoted by the other two (${three && three.joints[9] ? (err3(three.joints[9], truth[9]) * 100).toFixed(1) : '—'} cm)`);

// two cameras looking along the same line cannot triangulate: no made-up skeleton
const camA2 = G.lookAt([0.05, 0.05, 2.4], [2, 4, 1], W, H, 70);
ok(!S.triangulate([view(camA, truth), view(camA2, truth)].map(v => ({ ...v, cam: S.cleanCam(v.cam), kp: S.cleanKp(v.kp) }))), 'no 3D skeleton from two cameras at the same spot');
// rays that do not meet (different people) are rejected
const other = body(3.2, 5, 0);
ok(!S.triangulate([view(camA, truth), view(camB, other)].map(v => ({ ...v, cam: S.cleanCam(v.cam), kp: S.cleanKp(v.kp) }))), 'joints of two different people are not combined');
ok(!S.cleanCam({ K: [1, 1, 0.5, 0.5], R: [2, 0, 0, 0, 1, 0, 0, 0, 1], C: [0, 0, 1] }) && !S.cleanKp([[0, 0, 1]]), 'bad cameras and joint lists are refused');

// through the fusion: two cameras send detections + joints -> the track carries sk3 and its true height
const f = new Fusion();
const det = (cam, P) => { const g = G.bboxToWorld(cam, [0, 0, 1, 1], G.project(cam, [P[0], P[1], 0]), {}); return { cls: 'person', score: 0.9, x: 2 + 0.03 * gauss(), y: 4 + 0.03 * gauss(), h: 1.7, w: 0.5, dist: 4, kpi: view(cam, truth).kp }; };
let t = 1000;
for (let k = 0; k < 6; k++) {
  f.ingest('A', [det(camA, truth)], t, S.cleanCam(G.wireCam(camA)));
  f.ingest('B', [det(camB, truth)], t + 30, S.cleanCam(G.wireCam(camB)));
  t += 100;
}
const snap = f.snapshot(t);
ok(snap.length === 1 && Array.isArray(snap[0].sk3) && snap[0].sk3.filter(Boolean).length >= 15, 'fused person carries a 3D skeleton (sk3)');
ok(snap[0] && Math.abs(snap[0].h - 1.78) < 0.1, `fused height comes from the 3D joints (${snap[0] && snap[0].h} m)`);
// one camera only: no 3D skeleton, the flat figure is used
const f1 = new Fusion(); t = 1000;
for (let k = 0; k < 5; k++) { f1.ingest('A', [det(camA, truth)], t, S.cleanCam(G.wireCam(camA))); t += 100; }
ok(!f1.snapshot(t)[0].sk3, 'one camera alone gives no 3D skeleton');

// ---------------- floors
ok(G.floorOf(G.lookAt([0, 0, 2.6], [3, 3, 0], W, H, 70), [{ z: 0 }, { z: 3.2 }]) === 0 &&
   G.floorOf(G.lookAt([0, 0, 5.6], [3, 3, 3.2], W, H, 70), [{ z: 0 }, { z: 3.2 }]) === 3.2 &&
   G.floorOf(G.lookAt([0, 0, 3.1], [3, 3, 0], W, H, 70), [{ z: 0 }, { z: 3.2 }]) === 0, 'a camera knows which floor it is on');
// a camera upstairs: its floor-plane maths works on its own floor
const up = G.lookAt([0, 0, 3.2 + 2.4], [3, 4, 3.2], W, H, 70);
const footUp = G.project(up, [3, 4, 3.2]), headUp = G.project(up, [3, 4, 3.2 + 1.75]);
const gUp = G.bboxToWorld(G.onFloor(up, 3.2), [footUp[0] - 30, headUp[1], 60, footUp[1] - headUp[1]], footUp, {});
ok(gUp && Math.hypot(gUp.x - 3, gUp.y - 4) < 0.1, `a person upstairs is placed correctly by an upstairs camera (${gUp ? Math.hypot(gUp.x - 3, gUp.y - 4).toFixed(2) : '—'} m off)`);
const q0 = G.objectQuad(camA, 2, 4, 0.5, 1.7, 3.2);
ok(Math.abs(q0.foot[1] - G.project(camA, [2, 4, 3.2])[1]) < 0.5, 'x-ray figures are drawn standing on their own floor');
// two people at the same x, y on different floors stay two people
const ff = new Fusion(); ff.setFloors([0, 3.2]); t = 1000;
for (let k = 0; k < 5; k++) {
  ff.ingest('A', [{ cls: 'person', x: 2, y: 4, z: 0, dist: 4 }], t);
  ff.ingest('U', [{ cls: 'person', x: 2.1, y: 4.05, z: 3.2, dist: 4 }], t + 10);
  t += 100;
}
const sf = ff.snapshot(t);
ok(sf.length === 2 && sf.some(s => s.z === 3.2) && sf.some(s => !s.z), `people on different floors are never merged (${sf.length} tracks)`);
// a wearer upstairs
const fw = new Fusion(); fw.setFloors([0, 3.2]);
fw.ingestSelf('helmet', 1, 1, 1000, 1.7, 3.2);
ok(fw.snapshot(1100)[0].z === 3.2, 'a carried device puts its wearer on the right floor');
// 3D skeleton puts the person on the floor where their feet are (stairs, a camera that assumed the wrong floor)
const fs3 = new Fusion(); fs3.setFloors([0, 3.2]); t = 1000;
const upstairs = body(2, 4, 3.2);
const camUA = G.lookAt([0, 0, 5.6], [2, 4, 4.2], W, H, 70), camUB = G.lookAt([5, 1, 5.4], [2, 4, 4.2], W, H, 75);
for (let k = 0; k < 6; k++) {
  fs3.ingest('A', [{ cls: 'person', x: 2, y: 4, z: 0, dist: 4, kpi: view(camUA, upstairs).kp }], t, S.cleanCam(G.wireCam(camUA)));
  fs3.ingest('B', [{ cls: 'person', x: 2, y: 4, z: 0, dist: 4, kpi: view(camUB, upstairs).kp }], t + 20, S.cleanCam(G.wireCam(camUB)));
  t += 100;
}
ok(fs3.snapshot(t)[0].z === 3.2, 'the 3D skeleton finds the floor under the person\'s feet');

console.log(fails ? `\n${fails} FAILED` : '\nall skeleton + floor tests passed');
process.exit(fails ? 1 : 0);
