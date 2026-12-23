// EYE accuracy check, no tape measure: everyone aims the cross on their screen at the same spot (a light switch, a screw)
// from different places and taps. If every phone knew exactly where it is, all sight lines would meet in one point.
// By how much they miss is exactly the error of the x-ray outline: how far off phone A draws what phone B sees.
//
// Each aim is judged against the spot worked out from the OTHER phones' aims only (never from itself), so a phone cannot
// agree with its own mistake. The figure therefore also contains the others' error and shaky hands: it is not flattering.
//   - Two sight lines always cross when seen from above, which hides sideways errors, so an aim is only judged
//     by two others from places at least 15 degrees apart.
//   - Nobody holds a phone perfectly still. What a hand shake of 0.15 degrees alone would give is worked out for every aim (`hand`).
//   - An error shared by the whole map (everything turned or shifted together) is invisible here. It does not move outlines either.
'use strict';

const MIN_ANGLE = Math.sin(15 * Math.PI / 180), MAX_AIMS = 40, HAND = 0.15 * Math.PI / 180;   // HAND: per direction (sideways, up)
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const vec = (v) => Array.isArray(v) && v.length === 3 && v.every(x => typeof x === 'number' && isFinite(x) && Math.abs(x) < 1000);

/** Point X closest to all sight lines, or null when the lines are too few or too parallel to say. cov: its spread from hand shake (m^2). */
function meet(aims) {
  let wide = false;
  for (let i = 0; i < aims.length && !wide; i++) for (let j = 0; j < i && !wide; j++) wide = Math.sqrt(Math.max(0, 1 - dot(aims[i].d, aims[j].d) ** 2)) > MIN_ANGLE;
  if (!wide) return null;
  const M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], b = [0, 0, 0];
  for (const { C, d } of aims) for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) { const p = (r === c ? 1 : 0) - d[r] * d[c]; M[r][c] += p; b[r] += p * C[c]; }
  const det = (m) => m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
  const D = det(M); if (!(Math.abs(D) > 1e-9)) return null;
  const inv = [0, 1, 2].map(k => [0, 1, 2].map(j => det(M.map((row, r) => row.map((v, c) => c === k ? (r === j ? 1 : 0) : v))) / D));
  const X = inv.map(row => dot(row, b)), N = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (const { C, d } of aims) { const s2 = (HAND * Math.hypot(...X.map((x, i) => x - C[i]))) ** 2; for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) N[r][c] += s2 * ((r === c ? 1 : 0) - d[r] * d[c]); }
  const mul = (A, B) => A.map(row => [0, 1, 2].map(c => row[0] * B[0][c] + row[1] * B[1][c] + row[2] * B[2][c]));
  return { X, cov: mul(mul(inv, N), inv) };
}

const quant = (s, p) => s[Math.min(s.length - 1, Math.floor(p * (s.length - 1) + 0.5))];

class AimTest {
  constructor() { this.on = false; this.target = 0; this.aims = []; }
  start() { this.on = true; this.target = 1; this.aims = []; }
  next() { if (this.on && this.aims.some(a => a.target === this.target)) this.target++; }
  stop() { this.on = false; }
  undo() { this.aims.pop(); }

  /** One tap: the phone at C looked along d (both in map coordinates). cm: how exact the phone believed itself to be. */
  add(cam, name, m) {
    if (!this.on || !m || !vec(m.C) || !vec(m.d) || this.aims.filter(a => a.target === this.target).length >= MAX_AIMS) return false;
    const n = Math.hypot(...m.d); if (!(n > 0.5)) return false;
    this.aims.push({ target: this.target, cam, name, C: m.C.slice(), d: m.d.map(v => v / n), cm: isFinite(m.cm) ? +m.cm : null });
    return true;
  }

  results() {
    const spots = [], all = [];
    for (let t = 1; t <= this.target; t++) {
      const A = this.aims.filter(a => a.target === t), rows = [], phones = new Set(A.map(a => a.cam)).size;
      for (const a of A) {
        const cross = phones > 1, m = meet(A.filter(o => cross ? o.cam !== a.cam : o !== a));
        if (!m) continue;
        const X = m.X, v = X.map((x, i) => x - a.C[i]), along = dot(v, a.d), off = along > 0 ? v.map((x, i) => x - along * a.d[i]) : v;
        const miss = Math.hypot(...off), across = m.cov[0][0] + m.cov[1][1] + m.cov[2][2] - dot(a.d, m.cov.map(row => dot(row, a.d)));
        const hand = Math.sqrt(across + 2 * (HAND * Math.hypot(...v)) ** 2);
        rows.push({ cam: a.cam, name: a.name, cross, cm: +(100 * miss).toFixed(1), side: +(100 * Math.hypot(off[0], off[1])).toFixed(1), height: +(100 * Math.abs(off[2])).toFixed(1),
          deg: +(Math.atan2(miss, Math.max(0.01, along)) * 180 / Math.PI).toFixed(2), dist: +Math.hypot(...v).toFixed(1), hand: +(100 * hand).toFixed(1), said: a.cm });
      }
      const each = [...new Set(A.map(a => a.cam))].map(c => A.filter(a => a.cam === c).length);
      const hint = A.length && rows.length === A.length ? '' : A.length < 3 ? `${3 - A.length} more aim${A.length === 2 ? '' : 's'} needed`
        : phones === 2 && Math.min(...each) < 2 ? 'each phone should aim from 2 places' : 'aim from places further apart';
      spots.push({ target: t, aims: A.length, phones, hint, rows });
      all.push(...rows);
    }
    const of = (rows) => {
      if (!rows.length) return null;
      const s = rows.map(r => r.cm).sort((a, b) => a - b), d = rows.map(r => r.deg).sort((a, b) => a - b);
      return { n: s.length, median: quant(s, 0.5), worst: s[s.length - 1], p95: s.length >= 20 ? quant(s, 0.95) : null, deg: quant(d, 0.5), hand: +Math.sqrt(rows.reduce((q, r) => q + r.hand ** 2, 0) / rows.length).toFixed(1), dist: quant(rows.map(r => r.dist).sort((a, b) => a - b), 0.5) };
    };
    return { on: this.on, target: this.target, spots, between: of(all.filter(r => r.cross)), same: of(all.filter(r => !r.cross)) };
  }
}

module.exports = { AimTest, meet };
