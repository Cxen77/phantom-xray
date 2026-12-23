// Self-building marker map and the AR phone's use of it (simulated phones with ARCore-like drift and corner noise).
'use strict';
const G = require('../public/js/geom.js');
const M = require('../public/js/markers.js');
const EyeXR = require('../public/js/xr.js');
const { MarkerMap } = require('../lib/marker_map.js');
let fails = 0;
const ok = (c, msg) => { console.log((c ? 'ok   ' : 'FAIL ') + msg); if (!c) fails++; };
let seed = 7; const rnd = () => (seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 4294967296;
const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
const DEG = Math.PI / 180, wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const S = [[1, 0, 0], [0, 0, -1], [0, 1, 0]];

// upright phone picture: 1080 x 2340 with the lens of a phone main camera (f in px)
const K = { f: 1750, fy: 1750, cx: 540, cy: 1170, W: 1080, H: 2340 };
const camAt = (C, T) => { const c = G.lookAt(C, T, K.W, K.H, 70); return G.camFromRC(K, c.R, C); };
const see = (m, cam, px = 1.2) => { const q = M.markerCornersWorld(m).map(P => G.project(cam, P)); return q.every(p => p[2] > 0.1 && p[0] > 0 && p[0] < K.W && p[1] > 0 && p[1] < K.H) ? { id: m.id, corners: q.map(p => [p[0] + px * gauss(), p[1] + px * gauss()]), area: 1e4 } : null; };

// 1. upright phone: marker distance is right with the real lens values (was ~2x off when width was taken for the long side)
{
  const mk = { id: 3, x: 0, y: 3, z: 1.4, yaw: -90, mount: 'wall', size: 0.15 }, cam = camAt([0.6, 1.1, 1.5], [0, 3, 1.4]);
  const up = [cam.R[0][2], cam.R[1][2], cam.R[2][2]];
  const r = M.solve([see(mk, cam, 0)], [mk], K.W, K.H, 60, { K, up, upWeight: 800 });
  ok(r && Math.hypot(...r.cam.C.map((v, i) => v - cam.C[i])) < 0.003, `upright phone: position from one marker is exact without noise (${r && (100 * Math.hypot(...r.cam.C.map((v, i) => v - cam.C[i]))).toFixed(2)} cm)`);
}
// 2. an unknown marker is placed correctly, on the wall and on the floor
for (const mk of [{ id: 5, x: 1, y: 3, z: 1.4, yaw: -100, mount: 'wall', size: 0.15 }, { id: 6, x: 0.4, y: 1.4, z: 0, yaw: 35, mount: 'floor', size: 0.15 }]) {
  const cam = camAt([0.5, 0.6, 1.5], [mk.x, mk.y, mk.z]), p = M.place(see(mk, cam, 0.5), cam, 0.15);
  ok(p && p.mount === mk.mount && Math.hypot(p.x - mk.x, p.y - mk.y, p.z - mk.z) < 0.03 && Math.abs(wrap((p.yaw - mk.yaw) * DEG)) < 3 * DEG,
    `unknown ${mk.mount} marker placed: ${p && p.mount}, ${p && (100 * Math.hypot(p.x - mk.x, p.y - mk.y, p.z - mk.z)).toFixed(1)} cm, ${p && Math.abs(wrap((p.yaw - mk.yaw) * DEG) / DEG).toFixed(1)} deg`);
}

// 3. two rooms, a wall between them, markers on both sides; the phone walks round through the door
const REAL = [
  { id: 0, x: 1.0, y: 4.0, z: 1.4, yaw: -90, mount: 'wall', size: 0.15 }, { id: 1, x: 4.0, y: 4.0, z: 1.4, yaw: -90, mount: 'wall', size: 0.15 },   // front of the wall y = 4
  { id: 2, x: 1.2, y: 4.15, z: 1.4, yaw: 90, mount: 'wall', size: 0.15 }, { id: 3, x: 4.1, y: 4.15, z: 1.4, yaw: 90, mount: 'wall', size: 0.15 },   // back of the same wall
];
const STOPS = [[0, [1, 2.4]], [1, [4, 2.4]], [null, [7, 3]], [null, [7, 5.5]], [3, [4.1, 5.8]], [2, [1.2, 5.8]]];   // out through the door at x = 7
function walk(map, cam, o = {}) {
  // the phone's private frame: turned by th0, shifted, with drift growing as it walks (1.2 % + 0.12 deg/m, random direction)
  const th0 = o.th0 == null ? 0 : o.th0, off = o.off || [0, 0]; let dth = 0, dx = 0, dy = 0, odo = 0, prev = null;
  // the drift changes speed and direction on every leg: a steady one would cancel by itself on the way back and flatter the result
  let dirY = 0, dirA = 0; const newLeg = () => { dirY = (rnd() < 0.5 ? -1 : 1) * (0.5 + rnd()); dirA = rnd() * 2 * Math.PI; };
  const local = (C) => { const x = C[0] - off[0], y = C[1] - off[1], c = Math.cos(-th0 + dth), s = Math.sin(-th0 + dth); return [c * x - s * y + dx, s * x + c * y + dy, C[2] - 1.2]; };
  const stops = o.back ? STOPS.concat(STOPS.slice(0, -1).reverse()) : STOPS;
  let p = stops[0][1].slice();
  for (const [id, to] of stops) {
    newLeg();
    const len = Math.hypot(to[0] - p[0], to[1] - p[1]), n = Math.max(1, Math.round(len / 0.1));
    for (let i = 1; i <= n; i++) {
      const C = [p[0] + (to[0] - p[0]) * i / n, p[1] + (to[1] - p[1]) * i / n, 1.5], d = prev ? Math.hypot(C[0] - prev[0], C[1] - prev[1]) : 0; prev = C;
      odo += d; dth += dirY * 0.12 * DEG * d; dx += 0.012 * d * Math.cos(dirA); dy += 0.012 * d * Math.sin(dirA);
    }
    p = to.slice();
    if (id == null) continue;
    newLeg();
    const mk = REAL.find(m => m.id === id), dir = mk.yaw > 0 ? 1 : -1;
    for (let k = 0; k < 14; k++) {      // step towards the marker while looking at it
      const C = [to[0] + 0.3 * Math.sin(0.45 * k), mk.y + dir * (1.7 - 0.07 * k), 1.5 + 0.05 * Math.sin(0.6 * k)], real = camAt(C, [mk.x, mk.y, mk.z]);
      const d = prev ? Math.hypot(C[0] - prev[0], C[1] - prev[1]) : 0; prev = C; odo += d; dth += dirY * 0.12 * DEG * d; dx += 0.012 * d * Math.cos(dirA); dy += 0.012 * d * Math.sin(dirA);
      const q = local(C), a = -th0 + dth, Rz = [[Math.cos(a), -Math.sin(a), 0], [Math.sin(a), Math.cos(a), 0], [0, 0, 1]];
      const lc = G.camFromRC(K, G.mat3Mul(real.R, G.mat3T(Rz)), q), det = see({ ...mk, size: o.print || mk.size }, real);
      const it = det && M.place(det, lc, 0.15); if (!it) continue;
      map.add(cam, { epoch: 1, odo, q, floor: -1.2, align: o.origin ? { theta: 0, b: [0, 0, 1.2] } : null,
        items: [{ id: it.id, d: [it.x - q[0], it.y - q[1], it.z - q[2]], yaw: it.yaw, mount: it.mount, size: 0.15, sp: it.sp, st: it.st }] });
      p = [C[0], C[1]];
    }
  }
}
// error of the back markers relative to the front ones (what decides whether the outline is in the right place)
function mapError(got) {
  const R = REAL.map(r => [r, got.find(g => g.id === r.id)]).filter(p => p[1]); if (R.length < 4) return Infinity;       // a missing marker is a failure, not a zero
  const f = R.slice(0, 2), th = Math.atan2(f[1][0].y - f[0][0].y, f[1][0].x - f[0][0].x) - Math.atan2(f[1][1].y - f[0][1].y, f[1][1].x - f[0][1].x), c = Math.cos(th), s = Math.sin(th);
  const err = R.slice(2).map(([r, g]) => { const x = g.x - f[0][1].x, y = g.y - f[0][1].y; return Math.hypot(c * x - s * y + f[0][0].x - r.x, s * x + c * y + f[0][0].y - r.y, g.z - f[0][1].z - (r.z - f[0][0].z)); });
  return Math.max(...err);
}
const med = (a) => a.slice().sort((x, y) => x - y)[a.length >> 1], N = 16, one = [], loop = [], three = []; let ms = 0;
for (let k = 0; k < N; k++) {
  let m = new MarkerMap(); walk(m, 'a', { origin: true }); one.push(mapError(m.solve([])));
  m = new MarkerMap(); walk(m, 'a', { origin: true, back: true }); loop.push(mapError(m.solve([])));
  m = new MarkerMap(); walk(m, 'a', { origin: true, back: true }); walk(m, 'b', { th0: 1.1, off: [3, -2], back: true }); walk(m, 'c', { th0: -2, off: [1, 1], back: true });
  const t0 = process.hrtime.bigint(); three.push(mapError(m.solve([]))); ms = Math.max(ms, Number(process.hrtime.bigint() - t0) / 1e6);
}
const cm = (a) => (100 * med(a)).toFixed(1) + ' cm (worst ' + (100 * Math.max(...a)).toFixed(1) + ')';
ok([...one, ...loop, ...three].every(isFinite), 'all four markers were placed in every run, on both sides of the wall');
ok(med(one) < 0.20, `one walk through the door: back of the wall known to ${cm(one)}`);
ok(med(loop) < 0.09 && med(loop) < med(one), `there and back (loop closed): ${cm(loop)}`);
ok(med(three) < 0.05, `three phones, there and back: ${cm(three)}`);
ok(ms < 400, `solving takes ${ms.toFixed(0)} ms at most`);

// 4. wrong print size (printer "fit to page"): measured from the phone's motion
{
  const m = new MarkerMap(); walk(m, 'a', { origin: true, back: true, print: 0.138 });
  const got = m.solve([]), sz = got.map(g => g.size), e = mapError(got);
  ok(got.length === 4 && sz.every(s => Math.abs(s - 0.138) < 0.005), `markers printed at 13.8 cm instead of 15: measured ${sz.map(s => (100 * s).toFixed(1)).join(', ')} cm`);
  ok(e < 0.10, `map still right with wrongly printed markers (${(100 * e).toFixed(1)} cm)`);
}
// 5. markers you measured yourself are never moved; no world yet -> nothing is invented
{
  const m = new MarkerMap(); walk(m, 'b', { th0: 0.7, off: [2, 2] });
  ok(m.solve([]).length === 0, 'without any tie to the world nothing is put on the map');
  const got = m.solve([REAL[0]]);
  ok(got.length === 3 && !got.some(g => g.id === 0), 'one tape-measured marker ties the other three to the map and is itself left alone');
}

// 6. whole phone path: portrait AR frame -> alignment from a marker, no jump on screen, map/marker fixes keep correcting
{
  const mk = REAL[0], th = 0.8, b = [2, -1, 1.2], pos = [], dir = []; let xr = null;
  const toXR = (C) => { const x = C[0] - b[0], y = C[1] - b[1], c = Math.cos(-th), s = Math.sin(-th); return G.mat3Vec(G.mat3T(S), [c * x - s * y, s * x + c * y, C[2] - b[2]]); };
  for (let run = 0; run < 25; run++) {
    xr = new EyeXR({ getLayout: () => null });
    for (let k = 0; k < 10; k++) {
      const cam = camAt([0.6 + 0.12 * k, 2.3, 1.5], [1, 4, 1.4]), Rz = [[Math.cos(th), -Math.sin(th), 0], [Math.sin(th), Math.cos(th), 0], [0, 0, 1]];
      const Rcx = G.mat3Mul(cam.R, G.mat3Mul(Rz, S)), Cx = toXR(cam.C);
      xr.solver.move(G.mat3Vec(S, Cx));
      const s = M.solve([see(mk, cam)], [mk], K.W, K.H, 60, { K, up: [cam.R[0][2], cam.R[1][2], cam.R[2][2]], upWeight: 1600, pxSigma: 1.2 });
      xr.alignFromWorld(s.cam.R, s.cam.C, Rcx, Cx, 'marker', s.sp, s.st); xr._ramp = null; xr._now = null;
      if (k === 9) { pos.push(Math.hypot(...xr.toWorld(Cx).map((v, i) => v - cam.C[i]))); dir.push(Math.abs(wrap(xr.align.theta - th)) / DEG); }
    }
  }
  ok(med(pos) < 0.05 && med(dir) < 1.5, `upright AR phone aligned from one marker at 1.7 m: ${cm(pos)}, ${med(dir).toFixed(2)} deg (worst ${Math.max(...dir).toFixed(2)})`);
  // glide: the world position moves smoothly after a correction, never in one jump
  xr.lastCap = { Cx: toXR([1.5, 2.3, 1.5]) };
  const a0 = xr.align, t0 = 1e6; xr._setAlign({ ...a0, b: [a0.b[0] + 0.2, a0.b[1], a0.b[2]] }, 'marker', t0);
  const at = (t) => { xr._now = xr._alignAt(t); return xr.toWorld(xr.lastCap.Cx)[0]; };
  const xs = []; for (let t = 0; t <= 450; t += 16) xs.push(at(t0 + t));
  ok(Math.abs(xs[xs.length - 1] - xs[0] - 0.2) < 1e-6 && Math.max(...xs.slice(1).map((v, i) => Math.abs(v - xs[i]))) < 0.02, `a 20 cm correction glides in (largest step per frame ${(100 * Math.max(...xs.slice(1).map((v, i) => Math.abs(v - xs[i])))).toFixed(1)} cm)`);
}
console.log(fails ? `\n${fails} FAILED` : '\nall marker map tests passed');
process.exit(fails ? 1 : 0);
