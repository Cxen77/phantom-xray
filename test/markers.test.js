// Run: node test/markers.test.js  — renders markers in perspective and checks detection + pose.
const G = require('../public/js/geom.js');
const M = require('../public/js/markers.js');
let fails = 0;
const ok = (c, m) => { console.log((c ? 'PASS ' : 'FAIL ') + m); if (!c) fails++; };
console.log('dictionary size', M.DICT.length);
ok(M.DICT.length >= 24, "dictionary has >= 24 markers");

function render(cam, markers, W, H) {
  const data = new Uint8ClampedArray(W * H * 4);
  const Rt = G.mat3T(cam.R);
  const frames = markers.map(m => ({ m, F: M.markerFrame(m), g: M.cells(m.id) }));
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let v = 110 + ((x * 7 + y * 13) % 23); // textured background
    let bestT = 1e9;
    for (const S of [[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]]) { /* 4x supersample */ }
    let acc = 0;
    for (const [sx, sy] of [[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]]) {
      const d = G.mat3Vec(Rt, [(x + sx - cam.K.cx) / cam.K.f, (y + sy - cam.K.cy) / cam.K.f, 1]);
      let col = v, tBest = 1e9;
      for (const { m, F, g } of frames) {
        const den = G.dot(d, F.Z); if (Math.abs(den) < 1e-9) continue;
        const t = G.dot([F.O[0] - cam.C[0], F.O[1] - cam.C[1], F.O[2] - cam.C[2]], F.Z) / den;
        if (t <= 0 || t > tBest) continue;
        const P = [cam.C[0] + d[0] * t - F.O[0], cam.C[1] + d[1] * t - F.O[1], cam.C[2] + d[2] * t - F.O[2]];
        const a = G.dot(P, F.X), b = G.dot(P, F.Y), s = m.size;
        const cx = (a / s + 0.5) * 6, cy = (0.5 - b / s) * 6; // marker cells, row 0 at top
        if (cx >= -0.5 && cx < 6.5 && cy >= -0.5 && cy < 6.5) {
          tBest = t;
          col = (cx < 0 || cy < 0 || cx >= 6 || cy >= 6) ? 235 : (g[Math.floor(cy)][Math.floor(cx)] ? 235 : 25);
        }
      }
      acc += col;
    }
    const c = acc / 4 + (Math.random() - 0.5) * 10;
    const i = (y * W + x) * 4; data[i] = data[i + 1] = data[i + 2] = c; data[i + 3] = 255;
  }
  return { data, width: W, height: H };
}

const W = 1280, H = 720, FOV = 68;
const markers = [
  { id: 3, x: 4, y: 2, z: 1.3, yaw: 180, mount: 'wall', size: 0.2 },
  { id: 7, x: 2.5, y: 2.2, yaw: 30, mount: 'floor', size: 0.3 },
];
// every in-plane rotation of the marker must decode to the right corners
for (const yaw of [0, 90, 180, 270, 45]) {
  const fm = [{ id: 5, x: 2.5, y: 2.2, yaw, mount: 'floor', size: 0.3 }];
  const truth = G.lookAt([2.2, 1.0, 1.7], [2.6, 2.3, 0], 640, 360, 68);
  const dets = M.detect(render(truth, fm, 640, 360));
  const exp = M.markerCornersWorld(fm[0]).map(P => G.project(truth, P));
  const e = dets.length ? Math.max(...dets[0].corners.map((c, i) => Math.hypot(c[0] - exp[i][0], c[1] - exp[i][1]))) : 99;
  ok(dets.length === 1 && dets[0].id === 5 && e < 2, `floor marker rotated ${yaw}°: corner error ${e.toFixed(2)} px`);
}
const cases = [
  { C: [1.2, 1.4, 1.6], T: [4, 2, 1.2], name: 'facing wall marker' },
  { C: [1.0, 0.6, 1.5], T: [3.6, 2.3, 1.0], name: 'oblique view' },
  { C: [2.2, 1.0, 1.7], T: [2.6, 2.3, 0.0], name: 'looking down at floor marker' },
  { C: [2.0, 1.6, 1.6], T: [4, 2, 1.0], name: 'both markers visible' },
];
for (const cs of cases) {
  const truth = G.lookAt(cs.C, cs.T, W, H, FOV);
  // add camera roll by rotating around optical axis
  const t0 = Date.now();
  const img = render(truth, markers, W, H);
  const dets = M.detect(img);
  const ms = Date.now() - t0;
  const sol0 = M.solve(dets, markers, W, H, FOV);
  const up = [truth.R[0][2], truth.R[1][2], truth.R[2][2]]; // gravity from the accelerometer
  const sol = M.solve(dets, markers, W, H, FOV, { up });
  if (sol0) console.log('    without gravity: pos err ' + Math.hypot(sol0.cam.C[0] - cs.C[0], sol0.cam.C[1] - cs.C[1], sol0.cam.C[2] - cs.C[2]).toFixed(3) + ' m');
  const err = sol ? Math.hypot(sol.cam.C[0] - cs.C[0], sol.cam.C[1] - cs.C[1], sol.cam.C[2] - cs.C[2]) : 99;
  let angErr = 99;
  if (sol) { const f1 = sol.cam.forward, f2 = truth.forward; angErr = Math.acos(Math.min(1, G.dot(f1, f2) / G.norm(f1) / G.norm(f2))) * 180 / Math.PI; }
  console.log(`  ${cs.name}: found ids [${dets.map(d => d.id)}] using [${sol && sol.ids}], pos err ${err.toFixed(3)} m, angle err ${angErr.toFixed(2)}°, ${ms} ms (render+detect)`);
  ok(err < 0.1 && angErr < 2, cs.name);
}
// the lens field of view is recovered from two markers when it is not the assumed one
for (const trueFov of [82, 90]) {
  const truth = G.lookAt([0.9, 1.5, 1.7], [3.5, 2.15, 0.6], W, H, trueFov);
  const dets = M.detect(render(truth, markers, W, H));
  const up = [truth.R[0][2], truth.R[1][2], truth.R[2][2]];
  const est = M.estimateFov(dets, markers, W, H, { up });
  console.log(`  lens ${trueFov} deg: estimated ${est ? est.fov.toFixed(1) + ' (sureness ' + est.gain.toFixed(1) + ')' : 'none'} from ${dets.length} markers`);
  ok(dets.length >= 2 && est && Math.abs(est.fov - trueFov) < 3, `lens field of view found from markers (${trueFov} deg)`);
}
ok(M.estimateFov([], markers, W, H) === null, 'no lens estimate without two markers');
// speed of detection alone
{
  const truth = G.lookAt(cases[0].C, cases[0].T, W, H, FOV);
  const img = render(truth, markers, W, H);
  const t0 = process.hrtime.bigint(); for (let i = 0; i < 10; i++) M.detect(img);
  console.log('  detect 1280x720:', (Number(process.hrtime.bigint() - t0) / 1e7).toFixed(1), 'ms/frame');
}
// no false positives on noise
{
  const data = new Uint8ClampedArray(W * H * 4).map((_, i) => (i % 4 === 3 ? 255 : (Math.random() * 255)));
  ok(M.detect({ data, width: W, height: H }).length === 0, 'no false positives on random noise');
}
console.log(fails ? `\n${fails} FAILED` : '\nall marker tests passed');
process.exit(fails ? 1 : 0);
