// Alignment, floor and motion-guard tests with simulated ARCore drift and noisy marker sightings.
'use strict';
const { AlignSolver, FloorFinder, MotionGuard, wrap } = require('../public/js/anchor.js');
let fails = 0;
const ok = (c, m) => { console.log((c ? 'PASS ' : 'FAIL ') + m); if (!c) fails++; };
const DEG = Math.PI / 180;
let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
const med = (a) => a.slice().sort((x, y) => x - y)[a.length >> 1];
const p95 = (a) => a.slice().sort((x, y) => x - y)[Math.floor(a.length * 0.95)];

// ---- 1. A walk through two rooms: 1%/m position drift, slow yaw drift, a marker look every few metres.
// Compared with the previous method (plain average of the last 30 sightings).
function walk(run) {
  seed = 100 + run * 37;
  const th0 = (rnd() - 0.5) * 6, b0 = [rnd() * 8 - 4, rnd() * 8 - 4, 1.1];       // true alignment
  const S = new AlignSolver(), old = [], eNew = [], eOld = [], yNew = [], yOld = [];
  let drift = [0, 0], dyaw = 0, W = [0, 0, 1.4], prev = null;
  const dirD = rnd() * 6.28, yawRate = (rnd() - 0.5) * 0.2 * DEG;
  const markers = [[0, 2.2], [4, -2.2], [8, 2.2]];
  for (let k = 0; k < 1800; k++) {                                              // 60 s at 30 Hz, 0.8 m/s, there and back
    const s = k / 30 * 0.8, u = s % 24, x = u < 12 ? u - 2 : 22 - u;
    W = [x, 0.4 * Math.sin(s), 1.4 + 0.02 * Math.sin(8 * s)];
    if (prev) { const d = Math.hypot(W[0] - prev[0], W[1] - prev[1]); drift[0] += 0.01 * d * Math.cos(dirD); drift[1] += 0.01 * d * Math.sin(dirD); dyaw += yawRate * d; }
    prev = W;
    // the AR frame now: world = Rz(th) q + b with th, b slowly wandering
    const th = th0 + dyaw, c = Math.cos(th), sn = Math.sin(th), bx = b0[0] + drift[0], by = b0[1] + drift[1];
    const q = [c * (W[0] - bx) + sn * (W[1] - by), -sn * (W[0] - bx) + c * (W[1] - by), W[2] - b0[2]];
    S.move(q);
    if (k % 5 === 0) for (const m of markers) {
      const dist = Math.hypot(m[0] - W[0], m[1] - W[1]); if (dist > 2.4) continue;
      const sp = 0.012 * dist * dist, st = 1.0 * DEG * dist;
      const P = [W[0] + gauss() * sp, W[1] + gauss() * sp, W[2] + gauss() * sp], thm = th + gauss() * st;
      const obs = { q, P, theta: thm, sp, st };
      if (rnd() < 0.03) { obs.P = [P[0] + 1.5, P[1] - 1, P[2]]; obs.theta += 0.5; }        // a wrong read now and then
      S.add(obs);
      const co = Math.cos(obs.theta), so = Math.sin(obs.theta);
      old.push({ theta: obs.theta, b: [obs.P[0] - (co * q[0] - so * q[1]), obs.P[1] - (so * q[0] + co * q[1])] }); if (old.length > 30) old.shift();
    }
    if (S.sol && k > 90) {
      const e = S.errorAt({ q, P: W, theta: th }); eNew.push(e.pos); yNew.push(Math.abs(e.yaw) / DEG);
      const ot = Math.atan2(old.reduce((a, o) => a + Math.sin(o.theta), 0), old.reduce((a, o) => a + Math.cos(o.theta), 0));
      const ob = [0, 1].map(i => old.reduce((a, o) => a + o.b[i], 0) / old.length), co = Math.cos(ot), so = Math.sin(ot);
      eOld.push(Math.hypot(co * q[0] - so * q[1] + ob[0] - W[0], so * q[0] + co * q[1] + ob[1] - W[1])); yOld.push(Math.abs(wrap(ot - th)) / DEG);
    }
  }
  return { eNew: med(eNew), eOld: med(eOld), e95: p95(eNew), o95: p95(eOld), yNew: med(yNew), yOld: med(yOld) };
}
const R = Array.from({ length: 20 }, (_, i) => walk(i)), avg = (k) => R.reduce((a, r) => a + r[k], 0) / R.length;
console.log(`  position: ${(avg('eNew') * 100).toFixed(1)} cm (95%: ${(avg('e95') * 100).toFixed(1)})   old average: ${(avg('eOld') * 100).toFixed(1)} cm (95%: ${(avg('o95') * 100).toFixed(1)})`);
console.log(`  direction: ${avg('yNew').toFixed(2)} deg   old average: ${avg('yOld').toFixed(2)} deg`);
ok(avg('eNew') < 0.05 && avg('yNew') < 0.8, 'joint solve keeps a walking phone within 5 cm and 0.8 deg');
ok(avg('eNew') < 0.6 * avg('eOld') && avg('e95') < 0.6 * avg('o95'), 'joint solve clearly beats averaging the sightings');

// ---- 2. AR map jumped (tracking restarted): a few agreeing sightings replace the old alignment
{
  const S = new AlignSolver();
  for (let i = 0; i < 8; i++) S.add({ q: [i * 0.3, 0, 0], P: [i * 0.3 + 1, 2, 1.2], theta: 0 });
  ok(S.add({ q: [2, 0, 0], P: [9, 9, 1.2], theta: 1 }) === null && Math.abs(S.sol.b[0] - 1) < 0.01, 'a single wrong sighting changes nothing');
  let r = null; for (let i = 0; i < 6; i++) r = S.add({ q: [2 + i * 0.12, 0, 0], P: [5, 2 + i * 0.12, 1.2], theta: Math.PI / 2 });
  ok(r && Math.abs(wrap(S.sol.theta - Math.PI / 2)) < 0.02, 'repeated agreeing sightings re-align after a map jump');
}

// ---- 3. Floor: a table is seen first, the real floor later; walls never count
{
  const F = new FloorFinder(), phone = 0.05;
  for (let i = 0; i < 60; i++) F.add(-0.62 + gauss() * 0.008, phone);
  const table = F.level;
  for (let i = 0; i < 60; i++) F.add(-1.38 + gauss() * 0.01, phone);
  ok(Math.abs(table + 0.62) < 0.02 && Math.abs(F.level + 1.38) < 0.02 && F.locked, `floor found below the table (${F.level.toFixed(3)} m, true -1.380)`);
  for (let i = 0; i < 100; i++) F.add(-0.62, phone);
  ok(Math.abs(F.level + 1.38) < 0.02, 'looking at the table again does not move the floor');
}

// ---- 4. Real movement passes through untouched (the old filter erased these)
function through(path, lin) {
  const M = new MotionGuard(); let t = 1000, worst = 0, last;
  for (const C of path) { last = M.step(C, t, false, { active: true, lin }); worst = Math.max(worst, Math.hypot(...last.map((v, i) => v - C[i]))); t += 1000 / 30; }
  return worst;
}
const arc = (r, deg, secs) => Array.from({ length: Math.round(secs * 30) + 1 }, (_, k) => { const a = deg * DEG * k / Math.round(secs * 30); return [r * Math.sin(a), 1.4, -r * Math.cos(a)]; });
ok(through(arc(0.5, 180, 4), 0.25) < 1e-9, 'turning on the spot with the phone held out: 0.00 m error (was 0.97 m)');
ok(through(Array.from({ length: 151 }, (_, k) => [k * 0.8 / 30, 1.4, 0]), 0.5) < 1e-9, 'smooth walk while turning: 0.00 m error (was 3.85 m)');
ok(through(Array.from({ length: 31 }, (_, k) => [0, 1 + 0.4 * k / 30, 0]), 0.4) < 1e-9, 'raising the phone: 0.00 m error (was 0.39 m)');

// ---- 5. Runaway over a blank wall (from a real log: 0 -> 9.8 m -> back)
{
  const M = new MotionGuard(), pts = [[0.03, -0.01, 1.2], [0.2, -0.04, 1.2], [0.8, -0.15, 1.2], [1.9, -0.4, 1.15], [3.5, -0.65, 1.1], [6.1, -1.1, 1.25], [9.81, -1.87, 1.41], [1.0, -0.3, 1.25]];
  let t = 1000, worst = 0, o;
  for (const p of pts) { o = M.step(p, t, false, null); worst = Math.max(worst, Math.hypot(o[0], o[1])); t += 250; }
  for (let i = 0; i < 30; i++) { o = M.step([1.0, -0.3, 1.25], t, false, null); t += 33; }
  ok(worst < 1.0, `runaway is held (${worst.toFixed(2)} m instead of 9.99 m)`);
  ok(Math.hypot(o[0] - 1.0, o[1] + 0.3) < 1e-9 && !M.lost, 'when ARCore finds its map again its position is trusted');
  const N = new MotionGuard(); t = 0; N.step([0, 0, 0], t);
  for (let i = 1; i <= 5; i++) N.step([i * 3, 0, 0], t += 100);
  for (let i = 0; i < 20; i++) o = N.step([15, 0, 0], t += 33);
  ok(Math.abs(o[0]) < 0.01 && N.lost, 'when it settles somewhere impossible we stay put and ask for a new fix');
  const before = N.step([15, 0, 0], t += 33); N.remove([0.2, 0, 0]);
  ok(Math.abs(N.step([15, 0, 0], t += 33)[0] - before[0] + 0.2) < 1e-9, 'drift measured by the server is subtracted exactly');
}

// ---- 6. Fixes from the room scan that already contain the earlier ones (the hub solved the last pictures together)
{
  const S = new AlignSolver(), fix = (q, dx, extra) => S.add({ q, P: [q[0] + 1 + dx, q[1] + 2, q[2]], theta: 0, sp: 0.02, st: 0.005, src: 'map', whole: true, ...extra });
  fix([0, 0, 1.4], 0.05); fix([1, 0, 1.4], 0.01);
  ok(S.obs.length === 1 && Math.abs(S.sol.b[0] - 1.01) < 1e-9, 'a joint fix takes the place of the earlier ones, it is not averaged with them');
  fix([1.2, 0, 1.4], 3);
  ok(Math.abs(S.sol.b[0] - 4) < 1e-9, 'the hub decides about jumps when it is the only source');
  const T = new AlignSolver(), mk = (q, dx) => T.add({ q, P: [q[0] + 1 + dx, q[1] + 2, q[2]], theta: 0, sp: 0.02, st: 0.01, src: 'marker' });
  mk([0, 0, 1.4], 0); mk([2, 0, 1.4], 0);
  const bad = T.add({ q: [2, 1, 1.4], P: [6, 3, 1.4], theta: 0, sp: 0.02, st: 0.005, src: 'map', whole: true });
  ok(bad === null && Math.abs(T.sol.b[0] - 1) < 0.01, 'a joint fix that contradicts the markers is held back');
  T.add({ q: [2, 1, 1.4], P: [3.02, 3, 1.4], theta: 0, sp: 0.02, st: 0.005, src: 'map', whole: true });
  T.add({ q: [2, 1.5, 1.4], P: [3.02, 3.5, 1.4], theta: 0, sp: 0.02, st: 0.005, src: 'map', whole: true });
  ok(T.obs.filter(o => o.src === 'map').length === 1 && T.obs.filter(o => o.src === 'marker').length === 2, 'markers and one joint fix are used together');
}
console.log(fails ? `\n${fails} FAILED` : '\nall anchor tests passed');
process.exit(fails ? 1 : 0);
