// Run: node test/aim_test.test.js
// Phones with known mistakes aim at the same spots: does the accuracy check report the mistakes that were put in?
'use strict';
const { AimTest, meet } = require('../lib/aim_test');
let fails = 0;
const ok = (c, m) => { console.log((c ? 'ok   ' : 'FAIL ') + m); if (!c) fails++; };
let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
const DEG = Math.PI / 180;

/** What a phone reports that really stands at C and aims at X, when its map is turned by yaw (deg) and shifted by s. */
function aim(C, X, yaw = 0, s = [0, 0, 0], shake = 0) {
  const v = X.map((x, i) => x - C[i]), n = Math.hypot(...v), d = v.map(x => x / n + shake * DEG * gauss());
  const c = Math.cos(yaw * DEG), q = Math.sin(yaw * DEG), turn = (p) => [c * p[0] - q * p[1], q * p[0] + c * p[1], p[2]];
  // turned about the phone itself: it is in the right place but faces the wrong way
  return { C: C.map((x, i) => x + s[i]), d: turn(d) };
}
const SPOTS = [[4, 3, 1.4], [-1, 5, 2.0], [2, 6, 0.6]];
const PLACES = { A: [[-1, 0, 1.5], [3, 0.2, 1.45]], B: [[4.6, 0.5, 1.6], [-0.8, 1.0, 1.55]] };
function run(errB, shake = 0) {
  const t = new AimTest(); t.start();
  SPOTS.forEach((X, k) => { if (k) t.next(); for (const [cam, L] of Object.entries(PLACES)) for (const C of L) t.add(cam, cam, aim(C, X, cam === 'B' ? errB.yaw : 0, cam === 'B' ? errB.s : [0, 0, 0], shake)); });
  return t.results();
}

let r = run({ yaw: 0, s: [0, 0, 0] });
ok(r.between.n === 12 && r.between.worst < 0.1, `perfect phones: no error reported (${r.between.worst} cm)`);
{
  let sum = 0, want = 0, n = 0;
  for (let k = 0; k < 200; k++) { const q = run({ yaw: 0, s: [0, 0, 0] }, 0.15); for (const s of q.spots) for (const w of s.rows) { sum += w.cm ** 2; want += w.hand ** 2; n++; } }
  const got = Math.sqrt(sum / n), said = Math.sqrt(want / n);
  ok(n === 2400 && Math.abs(got / said - 1) < 0.1, `perfect phones in shaking hands: ${got.toFixed(1)} cm, and the check says hands alone give ${said.toFixed(1)} cm`);
}
r = run({ yaw: 0, s: [0.12, 0, 0] });
{
  // A stands right, B's whole map is 12 cm to the side: the part of it across the sight line is what an outline is off by
  const want = SPOTS.flatMap(X => PLACES.A.map(C => { const v = X.map((x, i) => x - C[i]), n = Math.hypot(...v); return 12 * Math.sqrt(1 - (v[0] / n) ** 2); }));
  const got = r.spots.flatMap(s => s.rows.filter(q => q.cam === 'A').map(q => q.cm));
  ok(got.length === 6 && got.every((g, i) => Math.abs(g - want[i]) < 0.2), `other phone shifted 12 cm: reported ${got.join(', ')} cm, true ${want.map(v => v.toFixed(1)).join(', ')} cm`);
}
r = run({ yaw: 2, s: [0, 0, 0] });
ok(r.between.median > 8 && r.between.median < 40 && r.spots[0].rows.every(q => q.side > 5 && q.height < 6), `other phone turned 2 deg: ${r.between.median} cm, sideways`);
{
  const t = new AimTest(); t.start();
  t.add('A', 'A', aim(PLACES.A[0], SPOTS[0])); t.add('B', 'B', aim(PLACES.B[0], SPOTS[0], 3));
  let s = t.results();
  ok(!s.between && s.spots[0].hint === '1 more aim needed', 'two sight lines cannot show a sideways error: no figure is given');
  t.add('B', 'B', aim([4.65, 0.5, 1.6], SPOTS[0], 3)); s = t.results();
  ok(!s.spots[0].rows.length && s.spots[0].hint === 'each phone should aim from 2 places', 'aims from the same place are not enough');
  const n = t.aims.length;
  ok(!t.add('A', 'A', { C: [0, 0, NaN], d: [1, 0, 0] }) && !t.add('A', 'A', { C: [0, 0, 1], d: [0, 0, 0] }) && !t.add('A', 'A', null) && t.aims.length === n, 'junk is refused');
  t.stop(); ok(!t.add('A', 'A', aim(PLACES.A[0], SPOTS[0])), 'nothing is recorded when the check is off');
}
{
  const t = new AimTest(); t.start();
  for (const C of [[0, 0, 1.5], [2, 0, 1.5], [4, 0.5, 1.5]]) t.add('A', 'A', aim(C, SPOTS[0], 0, [C[0] === 2 ? 0.08 : 0, 0, 0]));
  const s = t.results();
  ok(!s.between && s.same && s.same.n === 3 && s.same.median > 0.3, `one phone alone: reported as its own drift (${s.same.median} cm), not as agreement between phones`);
}
ok(meet([{ C: [0, 0, 0], d: [1, 0, 0] }, { C: [0, 1, 0], d: [-1, 0, 0] }]) === null, 'opposite parallel sight lines give no point');
console.log(fails ? `\n${fails} FAILED` : '\nall accuracy check tests passed');
process.exit(fails ? 1 : 0);
