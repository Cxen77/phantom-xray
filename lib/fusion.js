// Multi-camera track fusion on the shared ground plane.
// Uses anisotropic (radial/transverse) covariance gating and 2D Kalman updates so
// two cameras at different angles triangulate each person accurately and merge
// disjoint-camera duplicate tracks instead of churning track IDs.
'use strict';

const GROUP = { car: 'vehicle', truck: 'vehicle', bus: 'vehicle', motorcycle: 'vehicle', bicycle: 'bicycle' };
const groupOf = (c) => GROUP[c] || c;

function measCov(d) {
  const sr = Math.max(0.18, Math.min(2.5, d.sigR || 0.55));
  const st = Math.max(0.18, Math.min(1.5, d.sigT || 0.35));
  if (isFinite(d.ux) && isFinite(d.uy)) {
    const ux = d.ux, uy = d.uy;
    const sr2 = sr * sr, st2 = st * st;
    return [
      ux * ux * sr2 + uy * uy * st2,
      ux * uy * (sr2 - st2),
      uy * uy * sr2 + ux * ux * st2,
    ]; // [xx, xy, yy]
  }
  return [sr * sr, 0, sr * sr];
}

function inv2(a, b, c) { // symmetric 2x2 [[a,b],[b,c]]
  const det = a * c - b * b;
  if (det < 1e-8) return null;
  const s = 1 / det;
  return [c * s, -b * s, a * s];
}

class Fusion {
  constructor(opts = {}) {
    this.tracks = new Map();
    this.nextId = 1;
    this.gate = opts.gate || 1.35;           // fallback Euclidean gate (metres)
    this.ttl = opts.ttl || 2200;             // ms without any observation -> drop
    this.seenWindow = opts.seenWindow || 1100; // ms a camera counts as "seeing" a track
  }

  _predict(t, now) {
    const dt = Math.min(0.35, Math.max(0, (now - t.t) / 1000));
    const damp = now - t.t > 450 ? 0.65 : 1.0;
    return [t.x + t.vx * dt * damp, t.y + t.vy * dt * damp];
  }

  ingest(camId, items, now = Date.now()) {
    const dets = (items || []).filter(d => isFinite(d.x) && isFinite(d.y));
    const pairs = [];
    for (let i = 0; i < dets.length; i++) {
      const d = dets[i], R = measCov(d);
      for (const tr of this.tracks.values()) {
        if (groupOf(tr.cls) !== groupOf(d.cls)) continue;
        const [px, py] = this._predict(tr, now);
        const ex = d.x - px, ey = d.y - py;
        const dist = Math.hypot(ex, ey);
        const maxDist = Math.max(this.gate, 2.0) + Math.min(0.6, Math.hypot(tr.vx, tr.vy) * 0.2);
        if (dist > maxDist) continue;
        const dt = Math.min(0.5, Math.max(0.02, (now - tr.t) / 1000));
        const q = 0.08 + 0.35 * dt;
        const S = [tr.P[0] + R[0] + q, tr.P[1] + R[1], tr.P[2] + R[2] + q];
        const Si = inv2(S[0], S[1], S[2]);
        const mahal2 = Si ? (ex * (Si[0] * ex + Si[1] * ey) + ey * (Si[1] * ex + Si[2] * ey)) : dist * dist * 4;
        if (mahal2 < 7.5 || dist < 0.75) pairs.push([mahal2, i, tr, R]);
      }
    }
    pairs.sort((a, b) => a[0] - b[0]);
    const usedD = new Set(), usedT = new Set();
    for (const [, i, tr, R] of pairs) {
      if (usedD.has(i) || usedT.has(tr.id)) continue;
      usedD.add(i); usedT.add(tr.id);
      this._update(tr, dets[i], camId, now, R);
    }
    dets.forEach((d, i) => { if (!usedD.has(i)) this._create(d, camId, now); });
  }

  _shape(tr, d, camId, now) {
    if (!d.kp && !d.ol) return;
    const cur = tr.shape;
    if (!cur || now - cur.t > 350 || cur.from === camId || (d.dist || 99) <= (cur.dist || 99) + 0.4)
      tr.shape = { kp: d.kp || null, ol: d.ol || null, from: camId, t: now, dist: d.dist || 99 };
  }

  _create(d, camId, now) {
    const id = this.nextId++;
    const P = measCov(d);
    this.tracks.set(id, { id, cls: d.cls, x: d.x, y: d.y, vx: 0, vy: 0, P,
      h: (d.h > 0.15 && d.h < 4) ? d.h : (d.cls === 'person' ? 1.7 : 1), w: (d.w > 0.1 && d.w < 6) ? d.w : 0.5,
      score: d.score || 0.5, t: now, born: now, hits: 1, seen: { [camId]: now }, src: { [camId]: { dist: d.dist } } });
    this._shape(this.tracks.get(id), d, camId, now);
  }

  _update(tr, d, camId, now, R) {
    const dt = Math.max(0.03, Math.min(0.5, (now - tr.t) / 1000));
    const [px, py] = this._predict(tr, now);
    const q = 0.06 + 0.30 * dt;
    const P0 = [tr.P[0] + q, tr.P[1], tr.P[2] + q];
    const S = [P0[0] + R[0], P0[1] + R[1], P0[2] + R[2]];
    const Si = inv2(S[0], S[1], S[2]);
    const ex = d.x - px, ey = d.y - py;
    if (Si) {
      // K = P0 * Si
      const k00 = P0[0] * Si[0] + P0[1] * Si[1], k01 = P0[0] * Si[1] + P0[1] * Si[2];
      const k10 = P0[1] * Si[0] + P0[2] * Si[1], k11 = P0[1] * Si[1] + P0[2] * Si[2];
      tr.x = px + k00 * ex + k01 * ey;
      tr.y = py + k10 * ex + k11 * ey;
      // P = (I - K) * P0 (symmetrized, lower bounded)
      const n00 = Math.max(0.03, (1 - k00) * P0[0] - k01 * P0[1]);
      const n01 = ((1 - k00) * P0[1] - k01 * P0[2] + (-k10 * P0[0] + (1 - k11) * P0[1])) * 0.5;
      const n11 = Math.max(0.03, -k10 * P0[1] + (1 - k11) * P0[2]);
      tr.P = [n00, n01, n11];
    } else {
      tr.x = px + 0.4 * ex; tr.y = py + 0.4 * ey;
    }
    const nvx = tr.vx + 0.14 * ex / dt, nvy = tr.vy + 0.14 * ey / dt;
    const sp = Math.hypot(nvx, nvy);
    const cap = tr.cls === 'person' ? 2.5 : 6.0;
    tr.vx = sp > cap ? nvx * (cap / sp) : nvx;
    tr.vy = sp > cap ? nvy * (cap / sp) : nvy;
    if (d.h > 0.15 && d.h < 4) tr.h += 0.2 * (d.h - tr.h);
    if (d.w > 0.1 && d.w < 6) tr.w += 0.2 * (d.w - tr.w);
    tr.score = 0.8 * tr.score + 0.2 * (d.score || 0.5);
    tr.t = now; tr.hits++;
    tr.seen[camId] = now;
    tr.src[camId] = { dist: d.dist };
    this._shape(tr, d, camId, now);
  }

  _mergeDuplicates(now) {
    const active = [...this.tracks.values()].filter(t => now - t.t <= this.ttl)
      .sort((a, b) => b.hits - a.hits || a.born - b.born);
    const dropped = new Set();
    for (let i = 0; i < active.length; i++) {
      const a = active[i]; if (dropped.has(a.id)) continue;
      const aCams = Object.keys(a.seen).filter(c => now - a.seen[c] < this.seenWindow);
      for (let j = i + 1; j < active.length; j++) {
        const b = active[j]; if (dropped.has(b.id) || groupOf(a.cls) !== groupOf(b.cls)) continue;
        const bCams = Object.keys(b.seen).filter(c => now - b.seen[c] < this.seenWindow);
        if (!aCams.length || !bCams.length) continue;
        if (aCams.some(c => bCams.includes(c))) continue; // same camera sees both -> genuinely 2 people!
        if (Math.hypot(a.x - b.x, a.y - b.y) < 1.15) {
          const wa = 1 / Math.max(0.05, a.P[0] + a.P[2]), wb = 1 / Math.max(0.05, b.P[0] + b.P[2]);
          a.x = (a.x * wa + b.x * wb) / (wa + wb);
          a.y = (a.y * wa + b.y * wb) / (wa + wb);
          a.hits += b.hits;
          for (const [cid, ts] of Object.entries(b.seen)) a.seen[cid] = Math.max(a.seen[cid] || 0, ts);
          Object.assign(a.src, b.src);
          this.tracks.delete(b.id);
          dropped.add(b.id);
        }
      }
    }
  }

  /** Drop stale tracks, merge disjoint duplicates, return the public world list. */
  snapshot(now = Date.now()) {
    for (const tr of this.tracks.values()) {
      if (now - tr.t > this.ttl) { this.tracks.delete(tr.id); continue; }
      Object.keys(tr.seen).forEach(c => { if (now - tr.seen[c] > this.ttl) { delete tr.seen[c]; delete tr.src[c]; } });
    }
    this._mergeDuplicates(now);
    const out = [];
    for (const tr of this.tracks.values()) {
      const seenBy = Object.keys(tr.seen).filter(c => now - tr.seen[c] < this.seenWindow);
      const confirmed = tr.hits >= 3 || seenBy.length >= 2;
      if (!confirmed) continue;
      const [x, y] = this._predict(tr, now);
      out.push({ id: tr.id, cls: tr.cls, x: +x.toFixed(3), y: +y.toFixed(3), vx: +tr.vx.toFixed(2), vy: +tr.vy.toFixed(2),
        h: +tr.h.toFixed(2), w: +tr.w.toFixed(2), score: +tr.score.toFixed(2), seenBy, age: now - tr.born, stale: now - tr.t,
        shape: tr.shape && now - tr.shape.t < 1500 ? { kp: tr.shape.kp, ol: tr.shape.ol, from: tr.shape.from } : null });
    }
    return out;
  }

  removeCamera(camId) {
    for (const tr of this.tracks.values()) { delete tr.seen[camId]; delete tr.src[camId]; }
  }
}

module.exports = { Fusion };
