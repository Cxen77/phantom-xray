// Continuous shared-map alignment (hub side).
//
// Every camera reports people in world coordinates using its own idea of where it is. This module watches
// where different sources put the SAME person at the SAME time and turns the disagreement into:
//   1. first alignment of an AR device from "mutual sightings": the device's own motion path (in its private
//      AR frame) is matched to the world path of the person carrying it, as seen by cameras that are already
//      on the map. No marker, no shared view of a third person, less than a few seconds of walking.
//   2. continuous correction: a slowly changing turn + shift per camera that removes drift. Cameras marked as
//      anchors (markers, fixed cameras, floor points) are never moved; the others are pulled towards them.
//   3. clock offset per camera, found from the motion itself (which time shift makes the paths agree best).
// Gravity levels every device, so only a turn about the vertical axis and a shift are unknown.
'use strict';

const KEEP_MS = 30000, MAX_GAP_MS = 700;

function interp(series, t, maxGap = MAX_GAP_MS) {
  let lo = 0, hi = series.length - 1;
  if (hi < 0 || t < series[0].t - 80 || t > series[hi].t + 80) return null;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (series[mid].t <= t) lo = mid; else hi = mid; }
  const p = series[lo], q = series[hi];
  if (q.t - p.t > maxGap) return null;
  const u = q.t === p.t ? 0 : Math.max(0, Math.min(1, (t - p.t) / (q.t - p.t)));
  return [p.x + (q.x - p.x) * u, p.y + (q.y - p.y) * u];
}

const rot = (th, p) => { const c = Math.cos(th), s = Math.sin(th); return [c * p[0] - s * p[1], s * p[0] + c * p[1]]; };
const applyT = (T, p) => { const r = rot(T.theta, p); return [r[0] + T.tx, r[1] + T.ty]; };

/** Weighted rigid fit b = R(theta) a + t. pairs: [{a:[x,y], b:[x,y], w}]. rotate=false -> shift only. */
function fitRigid(pairs, rotate = true) {
  let sw = 0; const ma = [0, 0], mb = [0, 0];
  for (const p of pairs) { sw += p.w; ma[0] += p.w * p.a[0]; ma[1] += p.w * p.a[1]; mb[0] += p.w * p.b[0]; mb[1] += p.w * p.b[1]; }
  if (sw <= 0) return null;
  ma[0] /= sw; ma[1] /= sw; mb[0] /= sw; mb[1] /= sw;
  let sxx = 0, sxy = 0;
  if (rotate) for (const p of pairs) {
    const ax = p.a[0] - ma[0], ay = p.a[1] - ma[1], bx = p.b[0] - mb[0], by = p.b[1] - mb[1];
    sxx += p.w * (ax * bx + ay * by); sxy += p.w * (ax * by - ay * bx);
  }
  const theta = rotate ? Math.atan2(sxy, sxx) : 0, r = rot(theta, ma);
  return { theta, tx: mb[0] - r[0], ty: mb[1] - r[1] };
}

function spreadOf(pts) {
  if (!pts.length) return 0;
  const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
  return Math.hypot(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
}

/** Robust fit (Cauchy loss, iteratively re-weighted). Returns {T, rms, eff} with eff = sum of final weights. */
function fitRobust(pairs, { rotate = true, scale = 0.3, iters = 6 } = {}) {
  let T = { theta: 0, tx: 0, ty: 0 }, eff = 0, rms = 0;
  let work = pairs.map(p => ({ ...p, w0: p.w }));
  for (let it = 0; it < iters; it++) {
    const F = fitRigid(work, rotate); if (!F) return null;
    T = F; eff = 0; let se = 0;
    for (const p of work) {
      const q = applyT(T, p.a), r = Math.hypot(q[0] - p.b[0], q[1] - p.b[1]);
      p.w = p.w0 / (1 + (r / scale) ** 2);
      eff += p.w; se += p.w * r * r;
    }
    rms = Math.sqrt(se / Math.max(1e-9, eff));
  }
  return { T, rms, eff };
}

/** RANSAC rigid fit for a first alignment (no starting guess). */
function fitRansac(pairs, tol = 0.35, rng = Math.random) {
  if (pairs.length < 6) return null;
  let best = null;
  for (let it = 0; it < 250; it++) {
    const i = Math.floor(rng() * pairs.length), j = Math.floor(rng() * pairs.length);
    if (i === j || Math.hypot(pairs[i].a[0] - pairs[j].a[0], pairs[i].a[1] - pairs[j].a[1]) < 0.5) continue;
    const T = fitRigid([{ ...pairs[i], w: 1 }, { ...pairs[j], w: 1 }]);
    const inl = pairs.filter(p => { const q = applyT(T, p.a); return Math.hypot(q[0] - p.b[0], q[1] - p.b[1]) < tol; });
    if (!best || inl.length > best.length) best = inl;
  }
  if (!best || best.length < 6) return null;
  const T = fitRigid(best.map(p => ({ ...p, w: 1 })));
  const err = Math.sqrt(best.reduce((s, p) => { const q = applyT(T, p.a); return s + (q[0] - p.b[0]) ** 2 + (q[1] - p.b[1]) ** 2; }, 0) / best.length);
  return { T, err, inliers: best.length, n: pairs.length };
}

class Aligner {
  constructor(opts = {}) {
    this.obs = new Map();      // camId -> Map(trackId -> [{t,x,y}])   where the camera put that person (world)
    this.selfW = new Map();    // camId -> [{t,x,y}]                    where the device says it is (world)
    this.selfL = new Map();    // camId -> [{t,x,y}]                    the device's position in its private frame
    this.cams = new Map();     // camId -> {anchor, aligned, since, lastFix, skew}
    this.wearer = new Map();   // trackId -> camId
    this.gain = opts.gain || 0.5;
    this.rng = opts.rng || Math.random;
  }

  _push(arr, s) { arr.push(s); while (arr.length > 1 && s.t - arr[0].t > KEEP_MS) arr.shift(); }
  _cam(id) { let c = this.cams.get(id); if (!c) this.cams.set(id, c = { anchor: false, aligned: false, since: 0, lastFix: 0, skew: 0 }); return c; }

  setCam(camId, { anchor, aligned }, now = Date.now()) {
    const c = this._cam(camId);
    if (aligned && !c.aligned) c.since = now;
    if (!aligned && c.aligned) { this.obs.delete(camId); this.selfW.delete(camId); }   // its old world claims are void
    c.anchor = !!anchor; c.aligned = !!aligned;
  }
  observe(camId, trackId, x, y, t) {
    if (!isFinite(x) || !isFinite(y) || !isFinite(t)) return;
    let m = this.obs.get(camId); if (!m) this.obs.set(camId, m = new Map());
    let a = m.get(trackId); if (!a) m.set(trackId, a = []);
    this._push(a, { t, x, y });
  }
  self(camId, t, world, local) {
    if (world && isFinite(world[0])) { let a = this.selfW.get(camId); if (!a) this.selfW.set(camId, a = []); this._push(a, { t, x: world[0], y: world[1] }); }
    if (local && isFinite(local[0])) { let a = this.selfL.get(camId); if (!a) this.selfL.set(camId, a = []); this._push(a, { t, x: local[0], y: local[1] }); }
  }
  setWearers(map) { this.wearer = map; }
  forget(camId) { this.obs.delete(camId); this.selfW.delete(camId); this.selfL.delete(camId); this.cams.delete(camId); }
  skew(camId) { const c = this.cams.get(camId); return c ? c.skew : 0; }

  _prune(now) {
    for (const [cam, m] of this.obs) {
      for (const [k, a] of m) { while (a.length && now - a[0].t > KEEP_MS) a.shift(); if (!a.length) m.delete(k); }
      if (!m.size) this.obs.delete(cam);
    }
  }

  /** Which cameras count as fixed references. With none declared, the camera that has been aligned longest. */
  _anchors() {
    const al = [...this.cams.entries()].filter(([, c]) => c.aligned);
    const dec = al.filter(([, c]) => c.anchor).map(([id]) => id);
    if (dec.length) return new Set(dec);
    al.sort((a, b) => a[1].since - b[1].since);
    return new Set(al.length ? [al[0][0]] : []);
  }

  /** Pairs (what camera `id` claims, what another source claims) for the same person at the same time. */
  _pairs(id, anchors, shiftMs = 0, camsOnly = false) {
    const out = [];
    const add = (mine, theirs, w) => {
      for (const s of mine) {
        const b = interp(theirs, s.t + shiftMs);
        if (b) out.push({ a: [s.x, s.y], b, w, t: s.t });
      }
    };
    const mine = this.obs.get(id);
    if (mine) for (const [k, series] of mine) {
      for (const [other, m] of this.obs) {
        if (other === id || !this._cam(other).aligned) continue;
        const theirs = m.get(k); if (theirs) add(series, theirs, anchors.has(other) ? 1 : 0.5);
      }
      const w = this.wearer.get(k);   // the person is carrying a device that knows where it is
      if (!camsOnly && w && w !== id && this._cam(w).aligned && this.selfW.has(w)) add(series, this.selfW.get(w), anchors.has(w) ? 1 : 0.5);
    }
    if (!camsOnly && this.selfW.has(id)) {   // other cameras see my wearer: my own claimed position vs where they put it
      for (const [k, w] of this.wearer) {
        if (w !== id) continue;
        for (const [other, m] of this.obs) {
          if (other === id || !this._cam(other).aligned) continue;
          const theirs = m.get(k); if (theirs) add(this.selfW.get(id), theirs, anchors.has(other) ? 1 : 0.5);
        }
      }
    }
    return out;
  }

  _rms(pairs) { let s = 0, n = 0; for (const p of pairs) { s += (p.a[0] - p.b[0]) ** 2 + (p.a[1] - p.b[1]) ** 2; n++; } return n ? Math.sqrt(s / n) : Infinity; }

  /** First alignment of a device from its own motion path vs the world paths of tracked people. */
  _init(id, now) {
    const loc = this.selfL.get(id);
    if (!loc || loc.length < 8) return null;
    const cands = [];
    const tracks = new Set();
    for (const [cam, m] of this.obs) if (cam !== id && this._cam(cam).aligned) for (const k of m.keys()) tracks.add(k);
    for (const k of tracks) {
      const w = this.wearer.get(k);
      if (w && w !== id) continue;   // that person is already known to carry another device
      const ref = [];
      for (const [cam, m] of this.obs) if (cam !== id && this._cam(cam).aligned && m.has(k)) ref.push(...m.get(k));
      const pairs = [];
      for (const s of ref) { if (now - s.t > 20000) continue; const a = interp(loc, s.t); if (a) pairs.push({ a, b: [s.x, s.y], w: 1 }); }
      if (pairs.length < 8 || spreadOf(pairs.map(p => p.a)) < 1.0) continue;
      const F = fitRansac(pairs, 0.35, this.rng);
      if (F && F.err < 0.3 && F.inliers >= Math.max(8, 0.7 * F.n)) cands.push({ track: k, ...F });
    }
    if (!cands.length) return null;
    cands.sort((a, b) => b.inliers - a.inliers || a.err - b.err);
    const best = cands[0], second = cands[1];
    // two people walking the same path cannot be told apart yet: wait
    if (second && second.inliers > 0.6 * best.inliers && Math.hypot(second.T.tx - best.T.tx, second.T.ty - best.T.ty) > 0.5) return null;
    return { cam: id, kind: 'init', theta: best.T.theta, tx: best.T.tx, ty: best.T.ty, err: best.err, n: best.inliers, track: best.track };
  }

  /** Small correction for an aligned, non-anchor camera. */
  _refine(id, anchors, now) {
    const c = this._cam(id);
    if (now - c.lastFix < 2500) return null;
    const pairs = this._pairs(id, anchors).filter(p => now - p.t < 15000);
    if (pairs.length < 10) return null;
    const rotate = spreadOf(pairs.map(p => p.a)) >= 1.2;
    const F = fitRobust(pairs, { rotate });
    if (!F || F.eff < 6 || F.rms > 0.35) return null;
    // how far would this move the middle of what the camera sees?
    const ca = pairs.reduce((s, p) => [s[0] + p.a[0] / pairs.length, s[1] + p.a[1] / pairs.length], [0, 0]);
    const cb = applyT(F.T, ca), move = Math.hypot(cb[0] - ca[0], cb[1] - ca[1]);
    if (move < 0.06 && Math.abs(F.T.theta) < 0.01) return null;       // already right (6 cm, 0.6 degrees)
    if (move > 3 || Math.abs(F.T.theta) > 0.6) return null;           // not a drift: needs a fresh alignment
    const allAnchored = pairs.every(p => p.w >= 1), g = allAnchored ? 0.8 : this.gain;
    const dtheta = g * F.T.theta, r = rot(dtheta, ca);
    const dx = ca[0] + g * (cb[0] - ca[0]) - r[0], dy = ca[1] + g * (cb[1] - ca[1]) - r[1];
    this.applied(id, dtheta, dx, dy, now);
    return { cam: id, kind: 'refine', dtheta, dx, dy, err: F.rms, n: pairs.length, move: +(move * g).toFixed(3) };
  }

  /** The camera was told to turn/shift its world frame: move what it already reported the same way. */
  applied(id, dtheta, dx, dy, now = Date.now()) {
    const T = { theta: dtheta, tx: dx, ty: dy };
    const fix = (a) => { for (const s of a) { const q = applyT(T, [s.x, s.y]); s.x = q[0]; s.y = q[1]; } };
    const m = this.obs.get(id); if (m) for (const a of m.values()) fix(a);
    if (this.selfW.has(id)) fix(this.selfW.get(id));
    this._cam(id).lastFix = now;
  }

  /** Clock offset: the time shift that makes this camera's paths agree best with the other cameras'. */
  _skew(id, anchors) {
    const base = this._pairs(id, anchors, 0, true);
    if (base.length < 25) return;
    // only informative when the people were moving
    const moving = spreadOf(base.map(p => p.a)) > 1.5;
    if (!moving) return;
    let best = { dt: 0, rms: this._rms(base) };
    const r0 = best.rms;
    for (let dt = -300; dt <= 300; dt += 50) {
      if (!dt) continue;
      const P = this._pairs(id, anchors, dt, true);
      if (P.length < 0.7 * base.length) continue;
      const r = this._rms(P);
      if (r < best.rms) best = { dt, rms: r };
    }
    const c = this._cam(id);
    // best.dt is what must be added to this camera's time stamps (negative = its stamps run late)
    if (best.dt && best.rms < 0.8 * r0) c.skew = Math.max(-400, Math.min(400, c.skew + 0.3 * best.dt));
  }

  /**
   * Run once a second or so. Returns a list of actions:
   *   {cam, kind:'init', theta, tx, ty, err, n, track}   first alignment of the device's private frame
   *   {cam, kind:'refine', dtheta, dx, dy, err, n}       world' = R(dtheta) * world + (dx, dy) for that camera
   */
  solve(now = Date.now()) {
    this._prune(now);
    const anchors = this._anchors(), out = [];
    for (const [id, c] of this.cams) {
      if (!c.aligned) { const r = this._init(id, now); if (r) out.push(r); continue; }
      if (anchors.has(id)) continue;
      const r = this._refine(id, anchors, now); if (r) out.push(r);
    }
    for (const [id, c] of this.cams) if (c.aligned && !anchors.has(id)) this._skew(id, anchors);
    return out;
  }
}

module.exports = { Aligner, fitRigid, fitRobust, fitRansac, interp };
