// Run: node test/align.test.js
// Simulated rooms: checks first alignment from mutual sightings, drift correction and clock offset.
'use strict';
const { Aligner, fitRobust } = require('../lib/align');
const { Fusion, embDist } = require('../lib/fusion');

let fails = 0;
const ok = (cond, msg) => { console.log((cond ? 'PASS ' : 'FAIL ') + msg); if (!cond) fails++; };
let seed = 7; const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
const noise = (s) => (rnd() + rnd() + rnd() - 1.5) * s * 1.15;
const rot = (th, p) => [Math.cos(th) * p[0] - Math.sin(th) * p[1], Math.sin(th) * p[0] + Math.cos(th) * p[1]];

// two people walking different loops
const P1 = (t) => [2 + 1.6 * Math.cos(t / 3000), 3 + 1.2 * Math.sin(t / 2100)];
const P2 = (t) => [5 + 1.0 * Math.sin(t / 2500), 1 + 1.5 * Math.cos(t / 3300)];

// ---------------------------------------------------------------- 1. first alignment from mutual sightings
{
  const al = new Aligner({ rng: rnd });
  al.setCam('fixA', { anchor: true, aligned: true }, 0);
  al.setCam('phoneB', { anchor: false, aligned: false }, 0);
  const TH = 0.7, T = [3.2, -1.5];                       // truth: world = R(TH) * local + T
  const toLocal = (w) => rot(-TH, [w[0] - T[0], w[1] - T[1]]);
  let res = null, tFound = null;
  for (let t = 0; t <= 20000 && !res; t += 100) {
    const p1 = P1(t), p2 = P2(t);
    al.observe('fixA', 1, p1[0] + noise(0.08), p1[1] + noise(0.08), t);   // person 1 carries phoneB
    al.observe('fixA', 2, p2[0] + noise(0.08), p2[1] + noise(0.08), t);
    if (t % 200 === 0) al.self('phoneB', t, null, toLocal(p1));
    if (t % 1000 === 0) { res = al.solve(t).find(r => r.kind === 'init'); if (res) tFound = t; }
  }
  ok(res && res.cam === 'phoneB' && res.track === 1, `device is matched to the person carrying it (track ${res && res.track}) after ${tFound / 1000} s`);
  const dth = res ? Math.abs(Math.atan2(Math.sin(res.theta - TH), Math.cos(res.theta - TH))) * 180 / Math.PI : 99;
  const probe = [1, 1], got = res ? [rot(res.theta, probe)[0] + res.tx, rot(res.theta, probe)[1] + res.ty] : [99, 99], want = [rot(TH, probe)[0] + T[0], rot(TH, probe)[1] + T[1]];
  const dpos = Math.hypot(got[0] - want[0], got[1] - want[1]);
  ok(dth < 3 && dpos < 0.15, `alignment is right: ${dth.toFixed(1)} degrees, ${(dpos * 100).toFixed(0)} cm off`);
  ok(tFound <= 8000, 'found within 8 s of walking');
  // a device standing still gives no alignment (cannot tell direction)
  const st = new Aligner({ rng: rnd });
  st.setCam('fixA', { anchor: true, aligned: true }, 0); st.setCam('phoneB', { aligned: false }, 0);
  for (let t = 0; t <= 10000; t += 100) { st.observe('fixA', 1, 2 + noise(0.05), 3 + noise(0.05), t); st.self('phoneB', t, null, [0, 0]); }
  ok(!st.solve(10000).length, 'no alignment is guessed while the wearer stands still');
}

// ---------------------------------------------------------------- 2. drift correction against anchors
{
  const al = new Aligner({ rng: rnd });
  al.setCam('fixA', { anchor: true, aligned: true }, 0);
  al.setCam('camC', { anchor: false, aligned: true }, 0);
  let eth = 0.07, ex = 0.45, ey = -0.3;                   // camC's frame error: claimed = R(eth) * true + e
  const claimed = (p) => { const r = rot(eth, p); return [r[0] + ex, r[1] + ey]; };
  const errAt = () => { const q = claimed([3, 2]); return Math.hypot(q[0] - 3, q[1] - 2); };
  const e0 = errAt(); let fixes = 0;
  for (let t = 0; t <= 40000; t += 100) {
    for (const [k, P] of [[1, P1], [2, P2]]) {
      const p = P(t);
      al.observe('fixA', k, p[0] + noise(0.06), p[1] + noise(0.06), t);
      const c = claimed(p); al.observe('camC', k, c[0] + noise(0.06), c[1] + noise(0.06), t);
    }
    if (t % 1000 === 0) for (const r of al.solve(t)) if (r.kind === 'refine' && r.cam === 'camC') {
      // the camera applies world' = R(dtheta) world + d
      const o = rot(r.dtheta, [ex, ey]); eth += r.dtheta; ex = o[0] + r.dx; ey = o[1] + r.dy; fixes++;
    }
  }
  ok(fixes >= 2 && errAt() < 0.08, `drift of ${(e0 * 100).toFixed(0)} cm is pulled to ${(errAt() * 100).toFixed(0)} cm in ${fixes} corrections`);
  ok(!al.solve(41000).some(r => r.cam === 'fixA'), 'the anchor camera is never moved');
  let late = 0;
  for (let t = 40100; t <= 60000; t += 100) {
    for (const [k, P] of [[1, P1], [2, P2]]) { const p = P(t); al.observe('fixA', k, p[0] + noise(0.06), p[1] + noise(0.06), t); const c = claimed(p); al.observe('camC', k, c[0] + noise(0.06), c[1] + noise(0.06), t); }
    if (t % 1000 === 0) late += al.solve(t).length;
  }
  ok(late === 0, `no more corrections once it agrees (${late})`);
}

// ---------------------------------------------------------------- 3. clock offset from motion
{
  const al = new Aligner({ rng: rnd });
  al.setCam('fixA', { anchor: true, aligned: true }, 0); al.setCam('camC', { aligned: true }, 0);
  const LATE = 150;
  for (let t = 0; t <= 60000; t += 100) {
    const p = P1(t * 2.5);                                 // brisk walk
    al.observe('fixA', 1, p[0] + noise(0.04), p[1] + noise(0.04), t);
    al.observe('camC', 1, p[0] + noise(0.04), p[1] + noise(0.04), t + LATE + al.skew('camC'));   // stamps 150 ms late, hub adds its estimate
    if (t % 1000 === 0) al.solve(t);
  }
  ok(Math.abs(al.skew('camC') + LATE) < 60, `clock offset found: ${al.skew('camC').toFixed(0)} ms (truth ${-LATE})`);
}

// ---------------------------------------------------------------- 4. robust fit ignores wrong matches
{
  const pairs = [];
  for (let i = 0; i < 30; i++) { const a = [rnd() * 4, rnd() * 4], r = rot(0.2, a); pairs.push({ a, b: [r[0] + 1 + noise(0.03), r[1] - 0.5 + noise(0.03)], w: 1 }); }
  for (let i = 0; i < 8; i++) pairs.push({ a: [rnd() * 4, rnd() * 4], b: [rnd() * 8, rnd() * 8], w: 1 });
  const F = fitRobust(pairs);
  ok(Math.abs(F.T.theta - 0.2) < 0.03 && Math.abs(F.T.tx - 1) < 0.08 && Math.abs(F.T.ty + 0.5) < 0.08, 'robust fit ignores 20% wrong matches');
}

// ---------------------------------------------------------------- 5. fusion: wearer tracks and identity
{
  const f = new Fusion();
  for (let k = 0; k < 5; k++) f.ingestSelf('phoneB', 1 + k * 0.1, 2, 1000 + k * 200);
  let s = f.snapshot(2000);
  ok(s.length === 1 && s[0].self === 'phoneB' && !s[0].coast && s[0].seenBy.length === 0, 'a device that knows where it is puts its wearer on the map with no camera seeing them');
  f.ingest('fixA', [{ cls: 'person', x: 1.55, y: 2.2, h: 1.7, w: 0.5, tid: 4 }], 2050);
  f.ingestSelf('phoneB', 1.5, 2, 2100);
  s = f.snapshot(2100);
  ok(s.length === 1 && s[0].seenBy.includes('fixA') && Math.abs(s[0].x - 1.5) < 0.05, 'a camera sighting joins the wearer track; the device position wins');
  ok(f.ingest('phoneB', [{ cls: 'person', x: 1.5, y: 2.1, h: 1.7, w: 0.5 }], 2150)[0].id !== s[0].id, 'a device never matches its own wearer');
  // two people cross; the camera's own track ids keep the world ids from swapping
  const g = new Fusion();
  const A = (t) => [1 + t * 1.2, 2], B = (t) => [4 - t * 1.2, 2.25];
  let idA = null, idB = null, swaps = 0;
  for (let i = 0; i <= 50; i++) {
    const t = i * 0.05, now = 5000 + i * 50, a = A(t), b = B(t);
    const r = g.ingest('cam1', [{ cls: 'person', x: a[0] + noise(0.15), y: a[1] + noise(0.15), h: 1.7, w: 0.5, tid: 11 },
      { cls: 'person', x: b[0] + noise(0.15), y: b[1] + noise(0.15), h: 1.7, w: 0.5, tid: 12 }], now);
    if (i === 5) { idA = r[0].id; idB = r[1].id; }
    if (i > 5 && (r[0].id !== idA || r[1].id !== idB)) swaps++;
  }
  ok(idA !== idB && swaps === 0, `two people crossing 25 cm apart keep their ids (${swaps} swaps)`);
  // same crossing, same clothes colour, no camera ids (e.g. the camera's tracker lost them) - only the learned
  // re-identification vectors (emb) tell them apart
  const unit = (v) => { const n = Math.hypot(...v); return v.map(x => x / n); };
  const eA = unit(Array.from({ length: 64 }, (_, i) => Math.sin(i * 1.3) + 0.2)), eB = unit(Array.from({ length: 64 }, (_, i) => Math.cos(i * 0.7)));
  const jit = (e) => unit(e.map(x => x + noise(0.04)));
  const runCross = (withEmb) => {
    const h = new Fusion(); let ia = null, ib = null, sw = 0;
    for (let i = 0; i <= 50; i++) {
      const t = i * 0.05, now = 9000 + i * 50, a = A(t), b = B(t), same = [30, 40, 30];
      const items = [{ cls: 'person', x: a[0] + noise(0.15), y: a[1] + noise(0.15), h: 1.7, w: 0.5, app: same, emb: withEmb ? jit(eA) : undefined },
        { cls: 'person', x: b[0] + noise(0.15), y: b[1] + noise(0.15), h: 1.7, w: 0.5, app: same, emb: withEmb ? jit(eB) : undefined }];
      const r = h.ingest(i % 2 ? 'camX' : 'camY', i % 3 ? items : items.slice().reverse(), now);
      const byX = r.slice().sort((p, q) => p.i - q.i);   // in the order sent (every 3rd frame B is sent first)
      const idOfA = (i % 3 ? byX[0] : byX[1]).id, idOfB = (i % 3 ? byX[1] : byX[0]).id;
      if (i === 5) { ia = idOfA; ib = idOfB; }
      if (i > 5 && (idOfA !== ia || idOfB !== ib)) sw++;
    }
    return { ok: ia !== ib, sw };
  };
  const withE = runCross(true);
  ok(withE.ok && withE.sw === 0, `look-alike people crossing keep their ids with the re-identification model (${withE.sw} swaps)`);
  ok(embDist(eA, eA) < 0.01 && embDist(eA, eB) > 0.5, 'learned appearance distance: same person ~0, different people high');
}

// ---------------------------------------------------------------- 6. walk-around calibration: two walkers, three cameras
{
  const { AutoCalSolver } = require('../lib/autocal');
  const sv = new AutoCalSolver();
  // camera frames: world = R(th) * (h * unit) + T ; the origin camera defines the world
  const cams = { O: { th: 0, T: [0, 0], h: 1.5 }, B: { th: 1.1, T: [4, 0.5], h: 2.2 }, C: { th: -2.0, T: [1, 5], h: 1.2 } };
  const unit = (c, w) => { const r = rot(-c.th, [w[0] - c.T[0], w[1] - c.T[1]]); return [r[0] / c.h, r[1] / c.h]; };
  for (let t = 0; t <= 40000; t += 150) {
    for (const [id, c] of Object.entries(cams)) {
      const items = [[P1(t * 1.5), id === 'B' ? 7 : 3], [P2(t * 1.5), id === 'B' ? 9 : 5]].map(([w, k]) => { const u = unit(c, [w[0] + noise(0.05), w[1] + noise(0.05)]); return { t, x: u[0], y: u[1], k }; });
      sv.add(id, c.h, items, false, false);
    }
  }
  const r = sv.solve('O', ['O', 'B', 'C']);
  let worst = 0;
  for (const id of ['B', 'C']) {
    const res = r.results[id]; if (!res) { worst = 99; continue; }
    for (const w of [[2, 3], [5, 1], [3, 2]]) { const q = AutoCalSolver.apply({ theta: res.theta, tx: res.tx, ty: res.ty, k: res.k }, unit(cams[id], w)); worst = Math.max(worst, Math.hypot(q[0] - w[0], q[1] - w[1])); }
  }
  ok(Object.keys(r.results).length === 3 && worst < 0.12, `three cameras solved with two people walking (worst error ${(worst * 100).toFixed(0)} cm)`);
  ok(r.results.B && r.results.B.refined && r.results.B.refs === 2, 'each camera is fitted against all the others together, not in a chain');
}

console.log(fails ? `\n${fails} FAILED` : '\nall alignment tests passed');
process.exit(fails ? 1 : 0);
