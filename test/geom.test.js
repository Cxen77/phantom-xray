// Run: node test/geom.test.js
const G = require('../public/js/geom.js');
let fails = 0;
const ok = (cond, msg) => { console.log((cond ? 'PASS ' : 'FAIL ') + msg); if (!cond) fails++; };
const close = (a, b, tol) => Math.abs(a - b) <= tol;

const W = 1280, H = 720, FOV = 68;
const truth = G.lookAt([1, -3, 1.6], [1, 1.5, 0.4], W, H, FOV);
const layout = [{ x: 0, y: 0 }, { x: 2, y: 0 }, { x: 2, y: 2 }, { x: 0, y: 2 }, { x: 1, y: 3 }];
const pts = layout.map(p => { const q = G.project(truth, [p.x, p.y, 0]); return { x: p.x, y: p.y, u: q[0], v: q[1] }; });
const cam = G.cameraFromPoints(pts, W, H, FOV);
ok(cam && cam.reprojErr < 0.01, 'calibration reprojection error ' + (cam && cam.reprojErr.toFixed(5)));
ok(close(cam.C[0], 1, 0.01) && close(cam.C[1], -3, 0.01) && close(cam.C[2], 1.6, 0.01), 'recovered camera centre ' + cam.C.map(v => v.toFixed(3)));

// noisy taps (2 px) -> still sane
const noisy = pts.map(p => ({ ...p, u: p.u + (Math.random() - .5) * 4, v: p.v + (Math.random() - .5) * 4 }));
const camN = G.cameraFromPoints(noisy, W, H, FOV);
ok(Math.hypot(camN.C[0] - 1, camN.C[1] + 3, camN.C[2] - 1.6) < 0.25, 'noisy calibration centre ' + camN.C.map(v => v.toFixed(2)));

// person at (1.4, 1.2), 1.75 m tall, 0.5 m wide
const P = { x: 1.4, y: 1.2, h: 1.75, w: 0.5 };
const q = G.objectQuad(truth, P.x, P.y, P.w, P.h);
const us = q.pts.map(p => p[0]), vs = q.pts.map(p => p[1]);
const bbox = [Math.min(...us), Math.min(...vs), Math.max(...us) - Math.min(...us), Math.max(...vs) - Math.min(...vs)];
const est = G.bboxToWorld(cam, bbox);
ok(close(est.x, P.x, 0.05) && close(est.y, P.y, 0.08), 'object ground position ' + est.x.toFixed(3) + ',' + est.y.toFixed(3));
ok(close(est.h, P.h, 0.08), 'object height ' + est.h.toFixed(3));
ok(close(est.w, P.w, 0.08), 'object width ' + est.w.toFixed(3));

// second camera projects it back
const cam2t = G.lookAt([4, 3, 2.2], [1, 1, 0.5], W, H, 60);
const pts2 = layout.map(p => { const r = G.project(cam2t, [p.x, p.y, 0]); return { x: p.x, y: p.y, u: r[0], v: r[1] }; });
const cam2 = G.cameraFromPoints(pts2, W, H, 60);
const qa = G.objectQuad(cam2, est.x, est.y, est.w, est.h), qb = G.objectQuad(cam2t, P.x, P.y, P.w, P.h);
const footErr = Math.hypot(qa.foot[0] - qb.foot[0], qa.foot[1] - qb.foot[1]);
ok(footErr < 20 && qa.inFrame, 'cross-view reprojection foot error ' + footErr.toFixed(2) + ' px');

// behind camera
const qbehind = G.objectQuad(cam, 1, -6, 0.5, 1.7);
ok(!qbehind.visible || !qbehind.inFrame, 'object behind camera not drawn in frame');

// gyro: rotate the device, the predicted camera must match a camera rotated the same way
const R0 = G.deviceRotation(30, 80, 5);
const anchor = G.gyroAnchor(cam, { alpha: 30, beta: 80, gamma: 5 }, 0);
const same = anchor({ alpha: 30, beta: 80, gamma: 5 });
const pA = G.project(same, [1.4, 1.2, 0]), pB = G.project(cam, [1.4, 1.2, 0]);
ok(Math.hypot(pA[0] - pB[0], pA[1] - pB[1]) < 3, 'gyro identity keeps projection (' + Math.hypot(pA[0] - pB[0], pA[1] - pB[1]).toFixed(2) + ' px)');
// turn head left by 20 deg (alpha +20 = counter-clockwise about earth up) -> object should move right in image
const turned = anchor({ alpha: 50, beta: 80, gamma: 5 });
const pC = G.project(turned, [1.4, 1.2, 0]);
ok(pC[0] > pB[0] + 100, 'gyro yaw-left moves object right in image (' + pB[0].toFixed(0) + ' -> ' + pC[0].toFixed(0) + ')');
ok(close(turned.C[0], cam.C[0], 1e-6), 'gyro keeps camera position');

console.log(fails ? `\n${fails} FAILED` : '\nall geometry tests passed');
process.exit(fails ? 1 : 0);
