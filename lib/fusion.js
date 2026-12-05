// Multi-camera track fusion on the shared ground plane.
// Uses anisotropic (radial/transverse) covariance gating and 2D Kalman updates so
// two cameras at different angles triangulate each person accurately and merge
// disjoint-camera duplicate tracks instead of churning track IDs.
//
// Track life cycle:  tentative (fewer than 3 hits, one camera) -> confirmed -> coasting (no camera sees it,
// kept as "last seen here" with a growing uncertainty radius) -> lost (deleted).
'use strict';
const { SkeletonStore, measure, pack } = require('./skeleton3d');
const FLOOR_GAP = 1.2;   // metres: detections this far apart in height are on different floors and never the same person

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

/** Best overall assignment (Hungarian method). cost[i][j] for row i -> column j; returns col index per row or -1.
 *  Entries >= BIG are forbidden. Rows and columns may differ in number. */
const BIG = 1e6;
function assign(cost) {
  const n = cost.length, m = n ? cost[0].length : 0;
  if (!n || !m) return new Array(n).fill(-1);
  const N = Math.max(n, m);
  const a = (i, j) => (i < n && j < m) ? cost[i][j] : BIG;
  const u = new Array(N + 1).fill(0), v = new Array(N + 1).fill(0), p = new Array(N + 1).fill(0), way = new Array(N + 1).fill(0);
  for (let i = 1; i <= N; i++) {
    p[0] = i; let j0 = 0;
    const minv = new Array(N + 1).fill(Infinity), used = new Array(N + 1).fill(false);
    do {
      used[j0] = true;
      const i0 = p[j0]; let delta = Infinity, j1 = 0;
      for (let j = 1; j <= N; j++) if (!used[j]) {
        const cur = a(i0 - 1, j - 1) - u[i0] - v[j];
        if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
        if (minv[j] < delta) { delta = minv[j]; j1 = j; }
      }
      for (let j = 0; j <= N; j++) { if (used[j]) { u[p[j]] += delta; v[j] -= delta; } else minv[j] -= delta; }
      j0 = j1;
    } while (p[j0] !== 0);
    do { const j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0);
  }
  const out = new Array(n).fill(-1);
  for (let j = 1; j <= N; j++) { const i = p[j] - 1; if (i >= 0 && i < n && j - 1 < m && cost[i][j - 1] < BIG) out[i] = j - 1; }
  return out;
}

/** Appearance distance between two colour signatures (arrays summing to ~the same total): 0 same .. 1 different. */
function appDist(a, b) {
  if (!a || !b || a.length !== b.length) return null;
  let inter = 0, sa = 0, sb = 0;
  for (let i = 0; i < a.length; i++) { inter += Math.min(a[i], b[i]); sa += a[i]; sb += b[i]; }
  const d = Math.max(sa, sb);
  return d > 0 ? 1 - inter / d : null;
}

/** Learned appearance distance (unit vectors): 0 same person .. 1 very different. */
function embDist(a, b) {
  if (!a || !b || a.length !== b.length) return null;
  let d = 0; for (let i = 0; i < a.length; i++) d += a[i] * b[i];
  return Math.max(0, Math.min(1, (1 - d) / 1.2));
}
const blendEmb = (old, e) => {
  if (!old || old.length !== e.length) return e.slice();
  const v = old.map((x, i) => 0.85 * x + 0.15 * e[i]), n = Math.hypot(...v) || 1;
  return v.map(x => x / n);
};

class Fusion {
  constructor(opts = {}) {
    this.tracks = new Map();
    this.nextId = 1;
    this.gate = opts.gate || 1.35;           // fallback Euclidean gate (metres)
    this.ttl = opts.ttl || 1500;             // ms without any observation -> drop a TENTATIVE track
    this.coastTtl = opts.coastTtl || 8000;   // ms a CONFIRMED track is kept as "last seen" before it is dropped
    this.coastAfter = opts.coastAfter || 1200; // ms without observation -> reported as coasting
    this.seenWindow = opts.seenWindow || 1100; // ms a camera counts as "seeing" a track
    this.shapeVer = 0;
    this.sk = new SkeletonStore();
    this.floors = [0];
  }

  /** Floor heights (metres) of the building, lowest first. */
  setFloors(zs) {
    const f = (Array.isArray(zs) ? zs : []).map(Number).filter(isFinite).sort((a, b) => a - b);
    this.floors = f.length ? f : [0];
  }
  snapFloor(z) {
    let best = this.floors[0];
    for (const f of this.floors) if (Math.abs(f - z) < Math.abs(best - z)) best = f;
    return Math.abs(best - z) < 0.8 ? best : z;
  }

  _predict(t, now) {
    const dt = Math.min(0.35, Math.max(0, (now - t.t) / 1000));
    const damp = now - t.t > 450 ? 0.65 : 1.0;
    return [t.x + t.vx * dt * damp, t.y + t.vy * dt * damp];
  }

  /**
   * Add one camera's detections. Matching is the best overall assignment over position (Mahalanobis distance),
   * the camera's own track id for that person (`tid`, sticky) and appearance (`app`, colour signature).
   * Returns [{i, id}] : detection index -> world track id, for the calibration refiner.
   */
  ingest(camId, items, now = Date.now(), cam = null) {
    this._cam = cam;
    const dets = (items || []).filter(d => isFinite(d.x) && isFinite(d.y));
    const tracks = [...this.tracks.values()].filter(t => t.self !== camId);   // a wearer cannot see themself
    const tidsNow = new Set(dets.map(d => d.tid).filter(t => t != null));
    const Rs = dets.map(measCov);
    const cost = dets.map((d, i) => tracks.map((tr) => {
      if (groupOf(tr.cls) !== groupOf(d.cls)) return BIG;
      if (Math.abs((d.z || 0) - (tr.z || 0)) > FLOOR_GAP) return BIG;          // another floor
      const [px, py] = this._predict(tr, now);
      const ex = d.x - px, ey = d.y - py;
      const dist = Math.hypot(ex, ey);
      const loc = tr.local && tr.local[camId];
      const sameLocal = d.tid != null && loc && loc.tid === d.tid && now - loc.t < 2500;
      const maxDist = Math.max(this.gate, 2.0) + Math.min(0.6, Math.hypot(tr.vx, tr.vy) * 0.2) + (sameLocal ? 0.6 : 0);
      if (dist > maxDist) return BIG;
      const dt = Math.min(0.5, Math.max(0.02, (now - tr.t) / 1000));
      const q = 0.08 + 0.35 * dt, R = Rs[i];
      const Si = inv2(tr.P[0] + R[0] + q, tr.P[1] + R[1], tr.P[2] + R[2] + q);
      const mahal2 = Si ? (ex * (Si[0] * ex + Si[1] * ey) + ey * (Si[1] * ex + Si[2] * ey)) : dist * dist * 4;
      if (!(mahal2 < 7.5 || dist < 0.75 || sameLocal)) return BIG;
      let c = Math.min(mahal2, 12);
      if (sameLocal) c -= 3;                                                  // this camera already called this person by that id
      else if (loc && now - loc.t < 800 && tidsNow.has(loc.tid)) c += 3;       // ...and that id is on someone else right now
      const ed = embDist(d.emb, tr.emb);
      const ad = appDist(d.app, tr.app);
      if (ed != null) c += 7 * ed;                 // learned re-identification: trusted more than colour
      else if (ad != null) c += 4 * ad;
      return c;
    }));
    const pick = assign(cost);
    const out = [];
    dets.forEach((d, i) => {
      const tr = pick[i] >= 0 ? tracks[pick[i]] : null;
      if (tr) this._update(tr, d, camId, now, Rs[i]);
      const id = tr ? tr.id : this._create(d, camId, now);
      out.push({ i: (items || []).indexOf(d), id });
    });
    return out;
  }

  /**
   * A device that knows where it is reports its own wearer ("blue force" position). The wearer becomes a track
   * that everyone can see through walls, even when no camera sees them. x, y in world metres.
   */
  ingestSelf(camId, x, y, now = Date.now(), h = 1.7, z = 0) {
    if (!isFinite(x) || !isFinite(y)) return null;
    z = isFinite(z) ? z : 0;
    let tr = [...this.tracks.values()].find(t => t.self === camId);
    if (!tr) {   // adopt a person track already standing where this device is, else start one
      tr = [...this.tracks.values()].filter(t => !t.self && t.cls === 'person' && Math.hypot(t.x - x, t.y - y) < 0.8 && Math.abs((t.z || 0) - z) < FLOOR_GAP)
        .sort((a, b) => Math.hypot(a.x - x, a.y - y) - Math.hypot(b.x - x, b.y - y))[0];
      if (!tr) {
        const id = this.nextId++;
        tr = { id, cls: 'person', x, y, z, vx: 0, vy: 0, P: [0.06, 0, 0.06], h, w: 0.5, score: 1, t: now, born: now, hits: 3, confirmed: true, seen: {}, src: {}, local: {} };
        this.tracks.set(id, tr);
      }
      tr.self = camId; tr.selfT = now;
    }
    const dt = Math.max(0.03, Math.min(1, (now - (tr.selfT || now)) / 1000));
    if (now > tr.selfT) { const a = 0.5; tr.vx += a * ((x - tr.x) / dt - tr.vx); tr.vy += a * ((y - tr.y) / dt - tr.vy); }
    const sp = Math.hypot(tr.vx, tr.vy); if (sp > 2.5) { tr.vx *= 2.5 / sp; tr.vy *= 2.5 / sp; }
    tr.x = x; tr.y = y; tr.z = z; tr.P = [0.06, 0, 0.06]; tr.t = Math.max(tr.t, now); tr.selfT = now; tr.confirmed = true; tr.hits++;
    return tr.id;
  }

  _shape(tr, d, camId, now) {
    if (!d.kp && !d.ol) return;
    const cur = tr.shape;
    if (!cur || now - cur.t > 350 || cur.from === camId || (d.dist || 99) <= (cur.dist || 99) + 0.4)
      tr.shape = { kp: d.kp || null, ol: d.ol || null, from: camId, t: now, dist: d.dist || 99, v: ++this.shapeVer };
  }

  _create(d, camId, now) {
    const id = this.nextId++;
    const P = measCov(d);
    this.tracks.set(id, { id, cls: d.cls, x: d.x, y: d.y, z: d.z || 0, vx: 0, vy: 0, P, app: d.app ? d.app.slice() : null, emb: d.emb ? d.emb.slice() : null,
      local: d.tid != null ? { [camId]: { tid: d.tid, t: now } } : {},
      h: (d.h > 0.15 && d.h < 4) ? d.h : (d.cls === 'person' ? 1.7 : 1), w: (d.w > 0.1 && d.w < 6) ? d.w : 0.5,
      score: d.score || 0.5, t: now, born: now, hits: 1, confirmed: false, seen: { [camId]: now }, src: { [camId]: { dist: d.dist } } });
    this._shape(this.tracks.get(id), d, camId, now);
    this.sk.add(id, camId, this._cam, d.kpi, now);
    return id;
  }

  _update(tr, d, camId, now, R) {
    if (tr.self && now - tr.selfT < 1500) {   // the wearer's own device knows best where they are
      tr.seen[camId] = now; tr.src[camId] = { dist: d.dist }; tr.hits++;
      if (d.h > 0.15 && d.h < 4) tr.h += 0.2 * (d.h - tr.h);
      if (d.tid != null) (tr.local || (tr.local = {}))[camId] = { tid: d.tid, t: now };
      if (d.app) tr.app = tr.app && tr.app.length === d.app.length ? tr.app.map((v, i) => 0.9 * v + 0.1 * d.app[i]) : d.app.slice();
      if (d.emb) tr.emb = blendEmb(tr.emb, d.emb);
      this._shape(tr, d, camId, now);
      this.sk.add(tr.id, camId, this._cam, d.kpi, now);
      return;
    }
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
    tr.t = Math.max(tr.t, now); tr.hits++;
    tr.seen[camId] = now;
    if (tr.hits >= 3 || Object.keys(tr.seen).filter(c => now - tr.seen[c] < this.seenWindow).length >= 2) tr.confirmed = true;
    tr.src[camId] = { dist: d.dist };
    if (d.tid != null) (tr.local || (tr.local = {}))[camId] = { tid: d.tid, t: now };
    if (d.app) tr.app = tr.app && tr.app.length === d.app.length ? tr.app.map((v, i) => 0.9 * v + 0.1 * d.app[i]) : d.app.slice();
    if (isFinite(d.z) && !tr.skT) tr.z = d.z;
    if (d.emb) tr.emb = blendEmb(tr.emb, d.emb);
    this._shape(tr, d, camId, now);
    this.sk.add(tr.id, camId, this._cam, d.kpi, now);
  }

  _life(t) { return t.confirmed ? this.coastTtl : this.ttl; }

  _mergeDuplicates(now) {
    const active = [...this.tracks.values()].filter(t => now - t.t <= this._life(t))
      .sort((a, b) => (!!b.self - !!a.self) || (b.confirmed - a.confirmed) || b.hits - a.hits || a.born - b.born);
    const dropped = new Set();
    const camsOf = (t) => Object.keys(t.seen).filter(c => now - t.seen[c] < this.seenWindow);
    for (let i = 0; i < active.length; i++) {
      const a = active[i]; if (dropped.has(a.id)) continue;
      const aCams = camsOf(a);
      for (let j = i + 1; j < active.length; j++) {
        const b = active[j]; if (dropped.has(b.id) || groupOf(a.cls) !== groupOf(b.cls)) continue;
        const bCams = camsOf(b);
        const d = Math.hypot(a.x - b.x, a.y - b.y);
        let merge = false;
        if (a.self && b.self) continue;                    // two different wearers
        if (Math.abs((a.z || 0) - (b.z || 0)) > FLOOR_GAP) continue;   // different floors
        if (a.self) {                                      // a camera's sighting of this wearer became its own track
          if (aCams.some(c => bCams.includes(c)) || bCams.includes(a.self)) continue;
          if (d >= 1.0) continue;
          a.hits += b.hits;
          for (const [cid, ts] of Object.entries(b.seen)) a.seen[cid] = Math.max(a.seen[cid] || 0, ts);
          Object.assign(a.src, b.src); Object.assign(a.local || (a.local = {}), b.local || {});
          if (b.shape && (!a.shape || b.shape.t > a.shape.t)) a.shape = b.shape;
          if (!a.app && b.app) a.app = b.app;
        if (!a.emb && b.emb) a.emb = b.emb;
          this.sk.merge(b.id, a.id);
          this.tracks.delete(b.id); dropped.add(b.id);
          continue;
        }
        if (aCams.length && bCams.length) {
          if (aCams.some(c => bCams.includes(c))) continue; // same camera sees both -> genuinely 2 people!
          merge = d < 1.15;
        } else if (aCams.length !== bCams.length) {
          // one track is coasting (nobody sees it), the other is live: the person re-appeared -> keep the old id.
          const coastS = (now - (aCams.length ? b.t : a.t)) / 1000;
          merge = d < Math.min(2.0, 1.15 + 0.3 * coastS);
        }
        if (merge) { const ed = embDist(a.emb, b.emb); if (ed != null && ed > 0.55) merge = false; }   // clearly two different people
        if (!merge) continue;
        const live = aCams.length ? a : b;
        const wa = 1 / Math.max(0.05, a.P[0] + a.P[2]), wb = 1 / Math.max(0.05, b.P[0] + b.P[2]);
        if (aCams.length && bCams.length) {
          a.x = (a.x * wa + b.x * wb) / (wa + wb);
          a.y = (a.y * wa + b.y * wb) / (wa + wb);
        } else if (live === b) {
          a.x = b.x; a.y = b.y; a.vx = b.vx; a.vy = b.vy; a.P = b.P.slice(); a.t = Math.max(a.t, b.t);
          if (b.shape) a.shape = b.shape;
        }
        a.hits += b.hits; a.confirmed = a.confirmed || b.confirmed;
        for (const [cid, ts] of Object.entries(b.seen)) a.seen[cid] = Math.max(a.seen[cid] || 0, ts);
        Object.assign(a.src, b.src); Object.assign(a.local || (a.local = {}), b.local || {});
        if (!a.app && b.app) a.app = b.app;
        if (!a.emb && b.emb) a.emb = b.emb;
        this.sk.merge(b.id, a.id);
        this.tracks.delete(b.id);
        dropped.add(b.id);
      }
    }
  }

  /** Drop stale tracks, merge disjoint duplicates, return the public world list. */
  snapshot(now = Date.now()) {
    for (const tr of this.tracks.values()) {
      if (now - tr.t > this._life(tr)) { this.tracks.delete(tr.id); this.sk.drop(tr.id); continue; }
      Object.keys(tr.seen).forEach(c => { if (now - tr.seen[c] > this.coastTtl) { delete tr.seen[c]; delete tr.src[c]; } });
    }
    this._mergeDuplicates(now);
    const out = [];
    for (const tr of this.tracks.values()) {
      const seenBy = Object.keys(tr.seen).filter(c => now - tr.seen[c] < this.seenWindow);
      if (!tr.confirmed && !(tr.hits >= 3 || seenBy.length >= 2)) continue;
      tr.confirmed = true;
      if (tr.self && now - tr.selfT > 3000) tr.self = null;    // device stopped reporting: ordinary track from here
      const stale = Math.max(0, now - tr.t);
      const coast = stale > this.coastAfter;
      const [x, y] = this._predict(tr, now);
      // last camera that saw it (kept while coasting so viewers can say "last seen by ...")
      const lastBy = Object.keys(tr.seen).sort((p, q) => tr.seen[q] - tr.seen[p])[0] || null;
      const sh = tr.shape && (coast || now - tr.shape.t < 1500) ? tr.shape : null;
      // two or more cameras see this person: real 3D joints -> true height and the floor under their feet
      const s3 = !coast && tr.cls === 'person' ? this.sk.solve(tr.id, now) : null;
      if (s3) {
        const ms = measure(s3.joints);
        if (ms.h != null && ms.h > 1.0 && ms.h < 2.3) tr.h += 0.3 * (ms.h - tr.h);
        if (ms.foot != null) { tr.z = this.snapFloor(ms.foot); tr.skT = now; }
      } else if (tr.skT && now - tr.skT > 1500) tr.skT = 0;
      out.push({ id: tr.id, cls: tr.cls, x: +x.toFixed(3), y: +y.toFixed(3), vx: coast ? 0 : +tr.vx.toFixed(2), vy: coast ? 0 : +tr.vy.toFixed(2),
        h: +tr.h.toFixed(2), w: +tr.w.toFixed(2), score: +tr.score.toFixed(2), seenBy, age: now - tr.born, stale, tm: tr.t,
        coast, lastBy, self: tr.self || undefined, z: tr.z ? +tr.z.toFixed(2) : undefined, sk3: s3 ? pack(s3) : undefined, unc: +(Math.sqrt(Math.max(0, tr.P[0] + tr.P[2]) / 2) + (coast ? 0.4 * (stale - this.coastAfter) / 1000 : 0)).toFixed(2),
        shape: sh ? { kp: sh.kp, ol: sh.ol, from: sh.from, v: sh.v } : null });
    }
    return out;
  }

  removeCamera(camId) {
    for (const tr of this.tracks.values()) { delete tr.seen[camId]; delete tr.src[camId]; if (tr.local) delete tr.local[camId]; if (tr.self === camId) tr.self = null; }
    this.sk.dropCamera(camId);
  }
}

module.exports = { Fusion, assign, appDist, embDist };
