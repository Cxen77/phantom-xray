// EYE self-building marker map: stick printed markers anywhere (both sides of a wall), walk past them with an AR phone,
// and the hub works out where they are. No tape measure.
//
// Every time a phone sees a marker it reports where the marker is in the phone's own AR frame. A phone's AR frame is
// level and metric, but drifts slowly with the distance walked. So the unknowns are:
//   - one frame per visit to a marker: turn about the vertical axis + shift (theta, bx, by)
//   - one pose per marker (x, y, yaw)
// and the measurements are "marker seen here in this frame" and "two visits of the same phone are linked by a walk of
// d metres" (weak link when d is long). Solving all of them together closes loops: walking back to the first marker
// takes out the drift that built up on the way, and walks of different phones support each other.
// Height is solved separately (gravity makes it independent of the turn).
//
// It also measures the printed size of each marker: walking towards a marker, the phone's own motion gives the scale.
'use strict';

const DEG = Math.PI / 180;
const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const DRIFT_POS = 0.012, DRIFT_YAW = 0.12 * DEG;   // per metre walked (typical ARCore)
const VISIT_WALK = 1.0;                            // sightings within this much walking belong to one visit
const MAX_VISITS = 80;
const MIN_LOOKS = 5;                               // sightings before a marker is trusted
const MAX_SIGMA = 0.30;                            // metres: worse than this is not put on the map (each marker carries its own `sig`)

/** Solve A x = B for symmetric positive definite A (Float64Array n*n, overwritten). B: list of right-hand sides. */
function choleskySolve(A, n, B) {
  for (let j = 0; j < n; j++) {
    let d = A[j * n + j];
    for (let k = 0; k < j; k++) d -= A[j * n + k] * A[j * n + k];
    if (!(d > 1e-12)) return null;
    const l = Math.sqrt(d); A[j * n + j] = l;
    for (let i = j + 1; i < n; i++) {
      let s = A[i * n + j];
      const ri = i * n, rj = j * n;
      for (let k = 0; k < j; k++) s -= A[ri + k] * A[rj + k];
      A[ri + j] = s / l;
    }
  }
  return B.map((b) => {
    const x = Float64Array.from(b);
    for (let i = 0; i < n; i++) { let s = x[i]; for (let k = 0; k < i; k++) s -= A[i * n + k] * x[k]; x[i] = s / A[i * n + i]; }
    for (let i = n - 1; i >= 0; i--) { let s = x[i]; for (let k = i + 1; k < n; k++) s -= A[k * n + i] * x[k]; x[i] = s / A[i * n + i]; }
    return x;
  });
}

class MarkerMap {
  constructor() { this.clear(); }
  clear() { this.visits = []; this.seed = null; this.dirty = false; this.lastSolve = 0; this.stats = null; }

  forget(id) { this.visits = this.visits.filter(v => v.id !== id); if (this.seed && this.seed.visit.id === id) this.seed = null; }

  /** Is there anything on the map that ties it to the world? */
  _hasDatum(known) { return !!this.seed || known.length > 0; }

  /**
   * One look at some markers from one phone.
   * m: { epoch, odo (metres walked), q: [x,y,z] phone position in its AR frame, floor: height of the floor in that frame (or null),
   *      align: {theta, b} (only when this phone may define the world), items: [{id, d:[dx,dy,dz] marker minus phone, yaw (deg), mount, size, sp, st}] }
   */
  add(cam, m, now = Date.now()) {
    if (!m || !Array.isArray(m.items) || !Array.isArray(m.q) || m.q.length !== 3 || !m.q.every(Number.isFinite) || !Number.isFinite(m.odo)) return 0;
    let n = 0;
    for (const it of m.items.slice(0, 8)) {
      if (!it || !Number.isInteger(it.id) || it.id < 0 || it.id > 29 || !Array.isArray(it.d) || it.d.length !== 3 || !it.d.every(Number.isFinite) || !Number.isFinite(it.yaw)) continue;
      const size = it.size > 0.03 && it.size < 1.5 ? it.size : 0.15, dist = Math.hypot(...it.d);
      if (dist < 0.1 || dist > 6) continue;
      const sp = Math.min(1, Math.max(0.004, +it.sp || 0.05)), st = Math.min(1, Math.max(0.003, +it.st || 0.05)), w = 1 / (sp * sp), wy = 1 / (st * st);
      let v = null;
      for (let i = this.visits.length - 1; i >= 0 && !v; i--) {
        const u = this.visits[i];
        if (u.cam === cam && u.epoch === m.epoch && u.id === it.id && Math.abs(m.odo - u.odo0) < VISIT_WALK) v = u;
      }
      if (!v) {
        v = { cam, epoch: m.epoch, id: it.id, odo0: m.odo, odoSum: 0, n: 0, w: 0, wy: 0, C: [0, 0, 0], u: [0, 0, 0], Cu: 0, uu: 0, CC: 0, cy: 0, sy: 0, floor: null, mounts: { wall: 0, floor: 0 }, size, t: now };
        this.visits.push(v);
        if (this.visits.length > MAX_VISITS) this.visits.shift();
      }
      const u = it.d.map(x => x / size);                       // marker offset per metre of printed size
      v.n++; v.odoSum += m.odo; v.w += w; v.wy += wy; v.t = now;
      for (let k = 0; k < 3; k++) { v.C[k] += w * m.q[k]; v.u[k] += w * u[k]; v.Cu += w * m.q[k] * u[k]; v.uu += w * u[k] * u[k]; }
      v.cy += wy * Math.cos(it.yaw * DEG); v.sy += wy * Math.sin(it.yaw * DEG);
      v.mounts[it.mount === 'floor' ? 'floor' : 'wall']++;
      if (Number.isFinite(m.floor)) v.floor = m.floor;
      if (m.align && !this.seed && Number.isFinite(m.align.theta) && Array.isArray(m.align.b) && m.align.b.every(Number.isFinite) && v.n >= 3 && Number.isFinite(m.floor))
        this.seed = { visit: v, theta: m.align.theta, b: m.align.b.slice(0, 3) };
      n++;
    }
    if (n) this.dirty = true;
    return n;
  }

  /** Printed size of each marker, measured from the phone's own motion while it looked at it. */
  _sizes() {
    const acc = new Map();
    for (const v of this.visits) {
      // position P = C + s * u for every look: least squares over the looks of this visit
      const uM = v.u.map(x => x / v.w), CM = v.C.map(x => x / v.w);
      const uu = v.uu - v.w * (uM[0] ** 2 + uM[1] ** 2 + uM[2] ** 2), Cu = v.Cu - v.w * (uM[0] * CM[0] + uM[1] * CM[1] + uM[2] * CM[2]);
      const a = acc.get(v.id) || { uu: 0, Cu: 0, w: 0, n: 0, nominal: v.size };
      a.uu += uu; a.Cu += Cu; a.w += v.w; a.n += v.n; acc.set(v.id, a);
    }
    const out = new Map();
    for (const [id, a] of acc) {
      const spread = a.w > 0 ? Math.sqrt(Math.max(0, a.uu / a.w)) * a.nominal : 0;     // metres the view of the marker changed
      const s = a.uu > 0 ? -a.Cu / a.uu : a.nominal, sig = a.uu > 0 ? 1 / Math.sqrt(a.uu) : 1;
      const ok = a.n >= 10 && spread > 0.12 && s > 0.03 && s < 1.5 && sig / s < 0.02;
      out.set(id, { size: ok && Math.abs(s / a.nominal - 1) > 0.05 ? s : a.nominal, measured: ok });
    }
    return out;
  }

  /**
   * known: markers already in the layout. Those you measured yourself (no `auto`) hold still; automatic ones may move a little.
   * Returns the full list of markers this map can place: [{id, x, y, z, yaw, mount, size, auto, sig, sigYaw, looks}] (known ones excluded
   * unless they are automatic), or [] when nothing can be tied to the world yet.
   */
  solve(known = []) {
    this.dirty = false; this.lastSolve = Date.now();
    if (!this._hasDatum(known) || !this.visits.length) return [];
    const sizes = this._sizes(), kn = new Map(known.map(k => [+k.id, k]));
    // user-entered size wins for user-entered markers
    const V = this.visits.map((v) => {
      const k = kn.get(v.id), size = k && !k.auto ? +k.size || v.size : sizes.get(v.id).size;
      const C = v.C.map(x => x / v.w), p = C.map((x, i) => x + size * v.u[i] / v.w);
      const dist = Math.hypot(...v.u.map(x => x / v.w)) * size, look = Math.min(v.n, 6);
      return { v, size, C, p, yaw: Math.atan2(v.sy, v.cy), odo: v.odoSum / v.n,
        // repeated looks help, but share lens and print errors: never better than 5 mm + 0.5 % of the distance, 0.4 degrees
        sp: Math.hypot(Math.sqrt(v.n / v.w / look), 0.005 + 0.005 * dist), st: Math.hypot(Math.sqrt(v.n / v.wy / look), 0.4 * DEG) };
    });
    const chains = new Map();
    V.forEach((f, i) => { const k = f.v.cam + '|' + f.v.epoch; if (!chains.has(k)) chains.set(k, []); chains.get(k).push(i); });
    const links = [];
    for (const c of chains.values()) {
      c.sort((a, b) => V[a].odo - V[b].odo);
      for (let i = 1; i < c.length; i++) links.push([c[i - 1], c[i], Math.abs(V[c[i]].odo - V[c[i - 1]].odo)]);
    }
    const ids = [...new Set(V.map(f => f.v.id))], mi = new Map(ids.map((id, i) => [id, i]));

    // starting values: spread outwards from what is known
    const F = V.map(() => null), M = ids.map((id) => { const k = kn.get(id); return k ? { x: +k.x, y: +k.y, z: +k.z, yaw: (+k.yaw || 0) * DEG } : null; });
    const seedI = this.seed ? this.visits.indexOf(this.seed.visit) : -1;
    if (seedI >= 0 && !known.length) F[seedI] = { th: this.seed.theta, x: this.seed.b[0], y: this.seed.b[1], z: this.seed.b[2] };
    for (let round = 0, moved = true; moved && round < 200; round++) {
      moved = false;
      V.forEach((f, i) => {
        const m = M[mi.get(f.v.id)];
        if (F[i] && !m) { const g = F[i], c = Math.cos(g.th), s = Math.sin(g.th); M[mi.get(f.v.id)] = { x: c * f.p[0] - s * f.p[1] + g.x, y: s * f.p[0] + c * f.p[1] + g.y, z: f.p[2] + g.z, yaw: wrap(f.yaw + g.th) }; moved = true; }
      });
      for (const [a, b] of links) { if (F[a] && !F[b]) { F[b] = { ...F[a] }; moved = true; } else if (F[b] && !F[a]) { F[a] = { ...F[b] }; moved = true; } }
      if (!moved) V.forEach((f, i) => {
        const m = M[mi.get(f.v.id)];
        if (!F[i] && m && !moved) { const th = wrap(m.yaw - f.yaw), c = Math.cos(th), s = Math.sin(th); F[i] = { th, x: m.x - (c * f.p[0] - s * f.p[1]), y: m.y - (s * f.p[0] + c * f.p[1]), z: m.z - f.p[2] }; moved = true; }
      });
    }
    const fi = [], fmap = new Map(); F.forEach((f, i) => { if (f) { fmap.set(i, fi.length); fi.push(i); } });
    const ml = [], mmap = new Map(); M.forEach((m, i) => { if (m) { mmap.set(i, ml.length); ml.push(i); } });
    const nF = fi.length, nM = ml.length, n = 3 * (nF + nM);
    if (!nM || !nF) return [];
    const x = new Float64Array(n);
    fi.forEach((i, k) => { x[3 * k] = F[i].x; x[3 * k + 1] = F[i].y; x[3 * k + 2] = F[i].th; });
    ml.forEach((i, k) => { const o = 3 * (nF + k); x[o] = M[i].x; x[o + 1] = M[i].y; x[o + 2] = M[i].yaw; });

    // residuals: each is {idx: [...], J: [...], r, w} built fresh every round
    const seedOnly = !known.length && seedI >= 0;
    const build = (rob) => {
      const A = new Float64Array(n * n), g = new Float64Array(n);
      const put = (idx, J, r, w) => { for (let a = 0; a < idx.length; a++) { g[idx[a]] -= w * J[a] * r; for (let b = 0; b < idx.length; b++) A[idx[a] * n + idx[b]] += w * J[a] * J[b]; } };
      for (let i = 0; i < n; i++) A[i * n + i] += 1e-6;
      V.forEach((f, i) => {
        if (!fmap.has(i)) return;
        const a = 3 * fmap.get(i), b = 3 * (nF + mmap.get(mi.get(f.v.id))), c = Math.cos(x[a + 2]), s = Math.sin(x[a + 2]);
        const px = c * f.p[0] - s * f.p[1], py = s * f.p[0] + c * f.p[1];
        const r0 = px + x[a] - x[b], r1 = py + x[a + 1] - x[b + 1], r2 = wrap(f.yaw + x[a + 2] - x[b + 2]);
        const wp = 1 / (f.sp * f.sp), wy = 1 / (f.st * f.st);
        const k = rob ? 1 / (1 + ((r0 * r0 + r1 * r1) * wp + r2 * r2 * wy) / 9) : 1;            // one bad look must not bend the map
        put([a, a + 2, b], [1, -py, -1], r0, wp * k); put([a + 1, a + 2, b + 1], [1, px, -1], r1, wp * k); put([a + 2, b + 2], [1, -1], r2, wy * k);
      });
      for (const [p, q, d] of links) {
        if (!fmap.has(p) || !fmap.has(q)) continue;
        const a = 3 * fmap.get(p), b = 3 * fmap.get(q), Q = [0, 1].map(k => (V[p].C[k] + V[q].C[k]) / 2);
        const ca = Math.cos(x[a + 2]), sa = Math.sin(x[a + 2]), cb = Math.cos(x[b + 2]), sb = Math.sin(x[b + 2]);
        const ax = ca * Q[0] - sa * Q[1], ay = sa * Q[0] + ca * Q[1], bx = cb * Q[0] - sb * Q[1], by = sb * Q[0] + cb * Q[1];
        const w = 1 / (DRIFT_POS * d + 0.003) ** 2, wy = 1 / (DRIFT_YAW * d + 0.0004) ** 2;
        put([a, a + 2, b, b + 2], [1, -ay, -1, by], ax + x[a] - bx - x[b], w); put([a + 1, a + 2, b + 1, b + 2], [1, ax, -1, -bx], ay + x[a + 1] - by - x[b + 1], w);
        put([a + 2, b + 2], [1, -1], wrap(x[a + 2] - x[b + 2]), wy);
      }
      ml.forEach((i, k) => {
        const m = kn.get(ids[i]); if (!m) return;
        const o = 3 * (nF + k), sp = m.auto ? Math.max(0.002, m.datum ? 0.002 : +m.sig || 0.03) : 0.01, st = m.auto ? (m.datum ? 0.1 * DEG : (+m.sigYaw || 1) * DEG) : 1 * DEG;
        put([o], [1], x[o] - +m.x, 1 / (sp * sp)); put([o + 1], [1], x[o + 1] - +m.y, 1 / (sp * sp)); put([o + 2], [1], wrap(x[o + 2] - (+m.yaw || 0) * DEG), 1 / (st * st));
      });
      if (seedOnly && fmap.has(seedI)) {
        const a = 3 * fmap.get(seedI), q = V[seedI].C, c = Math.cos(this.seed.theta), s = Math.sin(this.seed.theta), c2 = Math.cos(x[a + 2]), s2 = Math.sin(x[a + 2]);
        const px = c2 * q[0] - s2 * q[1], py = s2 * q[0] + c2 * q[1], w = 1 / 0.002 ** 2;
        put([a, a + 2], [1, -py], px + x[a] - (c * q[0] - s * q[1] + this.seed.b[0]), w); put([a + 1, a + 2], [1, px], py + x[a + 1] - (s * q[0] + c * q[1] + this.seed.b[1]), w);
        put([a + 2], [1], wrap(x[a + 2] - this.seed.theta), 1 / (0.05 * DEG) ** 2);
      }
      return { A, g };
    };
    for (let it = 0; it < 12; it++) {
      const { A, g } = build(it > 1), r = choleskySolve(A, n, [g]);
      if (!r) return [];
      let big = 0; for (let i = 0; i < n; i++) { x[i] += r[0][i]; big = Math.max(big, Math.abs(r[0][i])); }
      if (big < 1e-6 && it > 3) break;
    }
    // how sure is each marker: diagonal of the inverse
    const unit = []; for (let k = 0; k < nM; k++) for (let j = 0; j < 3; j++) { const e = new Float64Array(n); e[3 * (nF + k) + j] = 1; unit.push(e); }
    const cov = choleskySolve(build(true).A, n, unit); if (!cov) return [];

    // height: same graph, one number per node, linear
    const nz = nF + nM, Az = new Float64Array(nz * nz), gz = new Float64Array(nz);
    const putZ = (idx, J, y, w) => { for (let a = 0; a < idx.length; a++) { gz[idx[a]] += w * J[a] * y; for (let b = 0; b < idx.length; b++) Az[idx[a] * nz + idx[b]] += w * J[a] * J[b]; } };
    for (let i = 0; i < nz; i++) Az[i * nz + i] += 1e-6;
    V.forEach((f, i) => {
      if (!fmap.has(i)) return;
      const a = fmap.get(i), b = nF + mmap.get(mi.get(f.v.id));
      putZ([b, a], [1, -1], f.p[2], 1 / (f.sp * f.sp));
      if (f.v.floor != null) { // the floor is at the same height everywhere on this storey
        const base = F[i].z + f.v.floor, storey = Math.abs(base) < 0.5 ? 0 : null;
        if (storey != null) putZ([a], [1], storey - f.v.floor, 1 / 0.02 ** 2);
      }
    });
    for (const [p, q, d] of links) if (fmap.has(p) && fmap.has(q)) putZ([fmap.get(p), fmap.get(q)], [1, -1], 0, 1 / (DRIFT_POS * d + 0.003) ** 2);
    ml.forEach((i, k) => { const m = kn.get(ids[i]); if (m) putZ([nF + k], [1], +m.z, 1 / (m.auto ? Math.max(0.005, +m.sig || 0.03) : 0.01) ** 2); });
    if (seedOnly && fmap.has(seedI)) putZ([fmap.get(seedI)], [1], this.seed.b[2], 1 / 0.01 ** 2);
    const zs = choleskySolve(Az, nz, [gz]); if (!zs) return [];

    const looks = new Map(), mounts = new Map(), visitN = new Map();
    for (const f of V) { looks.set(f.v.id, (looks.get(f.v.id) || 0) + f.v.n); visitN.set(f.v.id, (visitN.get(f.v.id) || 0) + 1); mounts.set(f.v.id, (mounts.get(f.v.id) || 0) + f.v.mounts.wall - f.v.mounts.floor); }
    const out = [];
    ml.forEach((i, k) => {
      const id = ids[i], old = kn.get(id); if (old && !old.auto) return;
      const o = 3 * (nF + k), sig = Math.sqrt(Math.max(cov[3 * k][o], cov[3 * k + 1][o + 1])), sigYaw = Math.sqrt(cov[3 * k + 2][o + 2]) / DEG;
      if (!old && (looks.get(id) < MIN_LOOKS || sig > MAX_SIGMA)) return;
      out.push({ id, x: +x[o].toFixed(4), y: +x[o + 1].toFixed(4), z: +zs[0][nF + k].toFixed(4), yaw: +(wrap(x[o + 2]) / DEG).toFixed(3), mount: mounts.get(id) >= 0 ? 'wall' : 'floor',
        size: +sizes.get(id).size.toFixed(4), auto: true, sig: +Math.max(0.002, sig).toFixed(4), sigYaw: +Math.max(0.1, sigYaw).toFixed(3), looks: looks.get(id), visits: visitN.get(id),
        ...((old && old.datum) || (!old && seedOnly && V[seedI].v.id === id) ? { datum: true } : {}) });
    });
    return out;
  }
}

/** Markers whose place changed enough to tell the phones about. */
function changed(before, after) {
  const b = new Map(before.map(k => [+k.id, k]));
  return after.some((k) => {
    const o = b.get(k.id); if (!o) return true;
    return Math.hypot(o.x - k.x, o.y - k.y, o.z - k.z) > 0.01 || Math.abs(wrap((o.yaw - k.yaw) * DEG)) > 0.3 * DEG || Math.abs(o.size - k.size) > 0.002 || o.mount !== k.mount;
  });
}

module.exports = { MarkerMap, changed, choleskySolve };
