// 3D skeletons from several cameras (plan 3.6 / 4.3).
// Each camera sends, with its detections, the 17 body joints in image fractions (`kpi`) and its own camera
// (`cam`: K as image fractions, rotation, centre) at the capture instant. When two or more cameras see the same
// fused person within a short time window, every joint is triangulated (weighted closest point to the rays) and
// checked: the result is a real 3D skeleton in world metres, so every phone can draw the body correctly from its
// own angle, the person's height is measured, and the floor they stand on is known.
'use strict';

const KP_N = 17;
const MIN_CONF = 0.3;
const MAX_RAY_GAP = 0.12;        // metres: a joint whose rays miss each other by more is rejected
const MIN_JOINTS = 8;
const WINDOW_MS = 160;           // views further apart in time than this are not combined (people move)
const EDGES = [[5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [0, 5], [0, 6]];

/** Clean a camera sent by a phone: {K:[fx,fy,cx,cy] as image fractions, R: 9 numbers (cam <- world, rows), C: 3}. */
function cleanCam(c) {
  if (!c || !Array.isArray(c.K) || !Array.isArray(c.R) || !Array.isArray(c.C)) return null;
  const K = c.K.map(Number), R = c.R.map(Number), C = c.C.map(Number);
  if (K.length !== 4 || R.length !== 9 || C.length !== 3 || ![...K, ...R, ...C].every(isFinite)) return null;
  if (!(K[0] > 0.05 && K[0] < 20 && K[1] > 0.05 && K[1] < 20) || C.some(v => Math.abs(v) > 1e4)) return null;
  // rows must be (close to) orthonormal
  const row = (i) => [R[3 * i], R[3 * i + 1], R[3 * i + 2]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  for (let i = 0; i < 3; i++) { if (Math.abs(dot(row(i), row(i)) - 1) > 0.05) return null; for (let j = i + 1; j < 3; j++) if (Math.abs(dot(row(i), row(j))) > 0.05) return null; }
  return { K, R, C };
}

/** Joints in image fractions [[u, v, conf] x 17]. */
function cleanKp(kp) {
  if (!Array.isArray(kp) || kp.length !== KP_N) return null;
  const out = kp.map(k => Array.isArray(k) && k.length >= 3 && k.every(isFinite) ? [+k[0], +k[1], +k[2]] : [0, 0, 0]);
  return out.some(k => k[2] >= MIN_CONF) ? out : null;
}

/** World ray through image fraction (u, v): {o, d} with d a unit vector. */
function ray(cam, u, v) {
  const [fx, fy, cx, cy] = cam.K, R = cam.R;
  const x = (u - cx) / fx, y = (v - cy) / fy;
  // d = R^T [x, y, 1]
  let d = [R[0] * x + R[3] * y + R[6], R[1] * x + R[4] * y + R[7], R[2] * x + R[5] * y + R[8]];
  const n = Math.hypot(d[0], d[1], d[2]); d = d.map(a => a / n);
  return { o: cam.C, d };
}

/** Point closest to all rays (weighted least squares). Returns {p, gap (rms distance to the rays), depthsOk}. */
function closest(rays, w) {
  const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], b = [0, 0, 0];
  rays.forEach((r, k) => {
    const d = r.d, wk = w[k];
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
      const m = (i === j ? 1 : 0) - d[i] * d[j];
      A[i][j] += wk * m; b[i] += wk * m * r.o[j];
    }
  });
  const p = solve3(A, b);
  if (!p) return null;
  let gap = 0, ok = true, ws = 0;
  rays.forEach((r, k) => {
    const v = [p[0] - r.o[0], p[1] - r.o[1], p[2] - r.o[2]];
    const t = v[0] * r.d[0] + v[1] * r.d[1] + v[2] * r.d[2];
    if (t < 0.3) ok = false;
    const q = [v[0] - t * r.d[0], v[1] - t * r.d[1], v[2] - t * r.d[2]];
    gap += w[k] * (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]); ws += w[k];
  });
  return { p, gap: Math.sqrt(gap / ws), depthsOk: ok };
}

function solve3(A, b) {
  const [[a, bq, c], [d, e, f], [g, h, i]] = A;
  const det = a * (e * i - f * h) - bq * (d * i - f * g) + c * (d * h - e * g);
  if (Math.abs(det) < 1e-9) return null;
  const inv = [
    [(e * i - f * h) / det, (c * h - bq * i) / det, (bq * f - c * e) / det],
    [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
    [(d * h - e * g) / det, (bq * g - a * h) / det, (a * e - bq * d) / det]];
  return [0, 1, 2].map(r => inv[r][0] * b[0] + inv[r][1] * b[1] + inv[r][2] * b[2]);
}

/** Angle between two rays' directions large enough to triangulate? (cameras not looking along the same line) */
function wideEnough(rays) {
  for (let i = 0; i < rays.length; i++) for (let j = i + 1; j < rays.length; j++) {
    const c = rays[i].d[0] * rays[j].d[0] + rays[i].d[1] * rays[j].d[1] + rays[i].d[2] * rays[j].d[2];
    if (c < Math.cos(8 * Math.PI / 180)) return true;
  }
  return false;
}

/**
 * views: [{cam, kp, t}] from different cameras. Returns {joints: 17 x ([x,y,z] | null), n, gap (m), t} or null.
 */
function triangulate(views) {
  if (views.length < 2) return null;
  const joints = new Array(KP_N).fill(null);
  let n = 0, gapSum = 0;
  for (let j = 0; j < KP_N; j++) {
    const use = views.filter(v => v.kp[j][2] >= MIN_CONF);
    if (use.length < 2) continue;
    const rays = use.map(v => ray(v.cam, v.kp[j][0], v.kp[j][1]));
    if (!wideEnough(rays)) continue;
    let r = closest(rays, use.map(v => v.kp[j][2]));
    // with 3+ views drop the worst ray once if it does not agree (a joint mistaken in one camera)
    if (r && r.gap > MAX_RAY_GAP && use.length >= 3) {
      let best = null;
      for (let k = 0; k < use.length; k++) {
        const rr = rays.filter((_, q) => q !== k), ww = use.filter((_, q) => q !== k).map(v => v.kp[j][2]);
        if (!wideEnough(rr)) continue;
        const c = closest(rr, ww);
        if (c && (!best || c.gap < best.gap)) best = c;
      }
      if (best) r = best;
    }
    if (!r || !r.depthsOk || r.gap > MAX_RAY_GAP || r.p[2] < -0.5 || r.p[2] > 30) continue;
    joints[j] = r.p; n++; gapSum += r.gap;
  }
  if (n < MIN_JOINTS) return null;
  // sanity: bone lengths of a person (metres)
  for (const [a, b] of EDGES) {
    if (!joints[a] || !joints[b]) continue;
    const L = Math.hypot(joints[a][0] - joints[b][0], joints[a][1] - joints[b][1], joints[a][2] - joints[b][2]);
    if (L > 0.75) return null;
  }
  return { joints, n, gap: gapSum / n };
}

/** Feet level (floor height under the person) and standing height from a skeleton. */
function measure(joints, faceTop = 0.12) {
  const z = (ids) => ids.map(i => joints[i]).filter(Boolean).map(p => p[2]);
  const ank = z([15, 16]), head = z([0, 1, 2, 3, 4]);
  const foot = ank.length ? Math.min(...ank) - 0.07 : null;
  const top = head.length ? Math.max(...head) + faceTop : null;
  return { foot, h: foot != null && top != null ? top - foot : null };
}

/** Per-track store of recent views; call add() from each camera's update and solve() when publishing. */
class SkeletonStore {
  constructor() { this.views = new Map(); this.last = new Map(); }
  add(trackId, camId, cam, kp, t) {
    if (!cam || !kp) return;
    let m = this.views.get(trackId); if (!m) this.views.set(trackId, m = new Map());
    m.set(camId, { cam, kp, t });
  }
  /** 3D skeleton for a track or null. Smooths with the previous result while it agrees. */
  solve(trackId, now) {
    const m = this.views.get(trackId); if (!m) return null;
    for (const [cid, v] of m) if (now - v.t > 600) m.delete(cid);
    const views = [...m.values()];
    if (views.length < 2) { this.last.delete(trackId); return null; }
    const newest = Math.max(...views.map(v => v.t));
    const fresh = views.filter(v => newest - v.t <= WINDOW_MS);
    const s = triangulate(fresh);
    const prev = this.last.get(trackId);
    if (!s) return prev && now - prev.t < 400 ? prev : null;
    if (prev && now - prev.t < 400) {
      for (let j = 0; j < KP_N; j++) {
        const a = prev.joints[j], b = s.joints[j];
        if (a && b && Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) < 0.25) s.joints[j] = b.map((v, i) => 0.6 * v + 0.4 * a[i]);
      }
    }
    s.t = newest;
    this.last.set(trackId, s);
    return s;
  }
  merge(fromId, toId) {
    const a = this.views.get(fromId); if (!a) return;
    let b = this.views.get(toId); if (!b) this.views.set(toId, b = new Map());
    for (const [cid, v] of a) if (!b.has(cid) || b.get(cid).t < v.t) b.set(cid, v);
    this.views.delete(fromId); this.last.delete(fromId);
  }
  drop(trackId) { this.views.delete(trackId); this.last.delete(trackId); }
  dropCamera(camId) { for (const m of this.views.values()) m.delete(camId); }
}

/** Compact wire form: 17 x [x,y,z] in cm-rounded metres, null where unknown. */
function pack(s) {
  return s ? s.joints.map(p => p ? [+p[0].toFixed(2), +p[1].toFixed(2), +p[2].toFixed(2)] : null) : null;
}

module.exports = { SkeletonStore, triangulate, measure, cleanCam, cleanKp, pack, ray, EDGES };
