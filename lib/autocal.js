// Walk-around auto-calibration solver (hub side).
// Each camera streams the walker's foot positions in its own level local frame (metres, computed at height 1,
// scaled by the camera's estimated height h). Time-matched positions of two cameras give a 2D rigid transform
// (RANSAC + Kabsch). Cameras are chained to the origin camera through the overlap graph.
'use strict';

class AutoCalSolver {
  constructor() { this.reset(); }
  reset() { this.cams = new Map(); this.startedAt = Date.now(); }

  add(camId, h, items, steep, fixedScale) {
    let c = this.cams.get(camId);
    if (!c) { c = { h: null, s: [] }; this.cams.set(camId, c); }
    if (h > 0.2 && h < 30) c.h = h;
    c.steep = !!steep; c.fixedScale = !!fixedScale; // fixedScale: AR phones are already metric
    for (const it of (items || []).slice(0, 200)) if (isFinite(it.t) && isFinite(it.x) && isFinite(it.y)) c.s.push({ t: it.t, x: it.x, y: it.y, k: Number.isInteger(it.k) ? it.k : 0 });
    c.s.sort((a, b) => a.t - b.t);
    if (c.s.length > 3000) c.s.splice(0, c.s.length - 3000);
  }

  // positions of camera `a` matched in time with interpolated positions of camera `b`
  pairs(a, b, bScale) {
    const A = this.cams.get(a), B = this.cams.get(b);
    if (!A || !B) return [];
    const sa = 1, sb = bScale;
    // Several people may be walking: each camera labels its people with its own ids (k). Every pairing of
    // "person k in A" with "person k' in B" is tried; the wrong pairings do not agree on one transform and
    // are thrown out by the robust fit in link().
    const split = (S) => { const m = new Map(); for (const s of S) { const k = s.k || 0; if (!m.has(k)) m.set(k, []); m.get(k).push(s); } return m; };
    const ga = split(A.s), gb = split(B.s);
    const out = [];
    let combos = 0;
    for (const As of ga.values()) for (const Bs of gb.values()) {
      if (As.length < 4 || Bs.length < 4) continue;
      let j = 0, n = 0;
      for (const s of As) {
        while (j < Bs.length - 2 && Bs[j + 1].t < s.t) j++;
        const p = Bs[j], q = Bs[j + 1];
        if (!p || !q || p.t > s.t || q.t < s.t || q.t - p.t > 1200) continue;
        const u = (s.t - p.t) / Math.max(1, q.t - p.t);
        if (Math.hypot(q.x - p.x, q.y - p.y) * sb > 1.8) continue; // gap / identity switch
        out.push({ a: [s.x * sa, s.y * sa], b: [(p.x + (q.x - p.x) * u) * sb, (p.y + (q.y - p.y) * u) * sb] });
        n++;
      }
      if (n >= 4) combos++;
    }
    out.combos = Math.max(1, combos);
    return out;
  }

  static fit(P, withScale) { // 2D Kabsch / Umeyama: b = s R a + T
    const n = P.length;
    const ma = [0, 0], mb = [0, 0];
    P.forEach(p => { ma[0] += p.a[0]; ma[1] += p.a[1]; mb[0] += p.b[0]; mb[1] += p.b[1]; });
    ma[0] /= n; ma[1] /= n; mb[0] /= n; mb[1] /= n;
    let sxx = 0, sxy = 0, saa = 0;
    P.forEach(p => {
      const ax = p.a[0] - ma[0], ay = p.a[1] - ma[1], bx = p.b[0] - mb[0], by = p.b[1] - mb[1];
      sxx += ax * bx + ay * by; sxy += ax * by - ay * bx; saa += ax * ax + ay * ay;
    });
    const theta = Math.atan2(sxy, sxx), c = Math.cos(theta), s = Math.sin(theta);
    const k = withScale && saa > 1e-9 ? Math.hypot(sxx, sxy) / saa : 1;
    return { theta, k, tx: mb[0] - k * (c * ma[0] - s * ma[1]), ty: mb[1] - k * (s * ma[0] + c * ma[1]) };
  }
  static apply(T, p) { const c = Math.cos(T.theta), s = Math.sin(T.theta), k = T.k || 1; return [k * (c * p[0] - s * p[1]) + T.tx, k * (s * p[0] + c * p[1]) + T.ty]; }

  // robust transform a-frame -> b-frame
  link(a, b, bScale, withScale) {
    const P = this.pairs(a, b, bScale);
    if (P.length < 7) return { ok: false, n: P.length, why: 'not enough shared sightings' };
    // spread: need the walker to move around slightly in the overlap
    const xs = P.map(p => p.b[0]), ys = P.map(p => p.b[1]);
    const spread = Math.hypot(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
    if (spread < 0.6) return { ok: false, n: P.length, why: 'walk around slightly in shared view' };
    let best = null;
    for (let it = 0; it < 300; it++) {
      const i = Math.floor(Math.random() * P.length), j = Math.floor(Math.random() * P.length);
      if (Math.hypot(P[i].b[0] - P[j].b[0], P[i].b[1] - P[j].b[1]) < 0.4) continue;
      const T = AutoCalSolver.fit([P[i], P[j]], withScale);
      if (withScale && !(T.k > 0.2 && T.k < 40)) continue;
      const inl = P.filter(p => { const q = AutoCalSolver.apply(T, p.a); return Math.hypot(q[0] - p.b[0], q[1] - p.b[1]) < 0.45; });
      if (!best || inl.length > best.length) best = inl;
    }
    if (!best || best.length < Math.max(6, P.length * 0.45 / Math.sqrt(P.combos || 1))) return { ok: false, n: P.length, why: 'tracks disagree — keep walking so the views can be matched' };
    const T = AutoCalSolver.fit(best, withScale);
    const err = Math.sqrt(best.reduce((s, p) => { const q = AutoCalSolver.apply(T, p.a); return s + (q[0] - p.b[0]) ** 2 + (q[1] - p.b[1]) ** 2; }, 0) / best.length);
    return { ok: true, T, n: P.length, inliers: best.length, err };
  }

  /**
   * Solve all cameras against the origin. The origin's height (from the walker's known height) sets the metric
   * scale; every other camera's scale (= its height) comes from matching its track to already-solved cameras.
   * Returns {results: {camId: {theta,tx,ty,h,err,n,via}}, status: {camId: text}}
   */
  solve(originId, camIds) {
    const ids = camIds.filter(id => this.cams.has(id));
    const results = {}, status = {}, scale = {};
    camIds.forEach(id => { const c = this.cams.get(id); status[id] = !c ? 'no data yet' : `${c.s.length} steps`; });
    const O = this.cams.get(originId);
    if (!O || !(O.h || O.fixedScale)) {
      if (O) status[originId] = `${O.s.length} steps · origin needs to see the walker head-to-toe to measure its height`;
      return { results, status };
    }
    const hO = O.fixedScale ? 1 : O.h;
    scale[originId] = hO;
    results[originId] = { theta: 0, tx: 0, ty: 0, h: O.fixedScale ? null : hO, err: 0, n: O.s.length, via: 'origin' };
    status[originId] = `origin${O.fixedScale ? ' (AR)' : ` · height ${hO.toFixed(2)} m`} · ${O.s.length} steps`;
    const done = new Set([originId]);
    let progress = true;
    while (progress) {
      progress = false;
      for (const id of ids) {
        if (done.has(id)) continue;
        const C = this.cams.get(id);
        let best = null, why = null;
        for (const ref of done) {
          const L = this.link(id, ref, scale[ref], !C.fixedScale);
          if (L.ok && (!best || L.err < best.L.err)) best = { ref, L };
          else if (!L.ok) why = `${L.why} (${L.n} shared)`;
        }
        if (!best) { status[id] = `${C.s.length} steps · ${why || 'waiting'}`; continue; }
        // a-frame (unit scale) -> ref world frame (ref is already in world coordinates)
        const Rref = results[best.ref];
        const toWorld = AutoCalSolver.compose0(Rref, best.L.T);
        const k = best.L.T.k || 1;
        scale[id] = k;
        const h = C.fixedScale ? null : k + (C.steep ? 0.85 : 0);
        results[id] = { theta: toWorld.theta, tx: toWorld.tx, ty: toWorld.ty, k, h, err: best.L.err + (Rref.err || 0), n: best.L.inliers, via: best.ref };
        status[id] = `solved via ${best.ref === originId ? 'origin' : best.ref} · ±${(results[id].err * 100).toFixed(0)} cm${h ? ` · height ${h.toFixed(2)} m` : ''}`;
        done.add(id); progress = true;
      }
    }
    this.refine(originId, results, scale);
    for (const [id, r] of Object.entries(results)) {
      if (id === originId || !r.refined) continue;
      status[id] = `solved with ${r.refs} camera${r.refs === 1 ? '' : 's'} together · ±${(r.err * 100).toFixed(0)} cm${r.h ? ` · height ${r.h.toFixed(2)} m` : ''}`;
    }
    // global scale: every camera that measured the walker head-to-toe votes (not just the origin)
    let sw = 0, sr = 0;
    for (const [id, r] of Object.entries(results)) {
      const C = this.cams.get(id);
      if (C.fixedScale || C.steep || !C.h || !r.h) continue;
      const w = Math.min(C.s.length, 150);
      sr += w * (C.h / r.h); sw += w;
    }
    const g = sw ? Math.max(0.7, Math.min(1.4, sr / sw)) : 1;
    if (Math.abs(g - 1) > 0.005) for (const [id, r] of Object.entries(results)) {
      const C = this.cams.get(id);
      r.tx *= g; r.ty *= g; r.err *= g;
      if (r.h) r.h = C.steep ? (r.h - 0.85) * g + 0.85 : r.h * g;
      status[id] = status[id].replace(/height [\d.]+ m/, r.h ? `height ${r.h.toFixed(2)} m` : '');
    }
    return { results, status, scale: g };
  }

  /**
   * Joint refinement. The chain above links each camera to ONE already-solved camera, so errors add up along
   * the chain. Here every camera is re-fitted against ALL other solved cameras at once (a few sweeps), which
   * spreads the error instead of stacking it.
   */
  refine(originId, results, scale) {
    const ids = Object.keys(results);
    if (ids.length < 3) return;
    for (let sweep = 0; sweep < 3; sweep++) {
      for (const id of ids) {
        if (id === originId) continue;
        const C = this.cams.get(id), cur = results[id];
        const curT = { theta: cur.theta, tx: cur.tx, ty: cur.ty, k: scale[id] || 1 };
        const pool = []; let refs = 0;
        for (const ref of ids) {
          if (ref === id) continue;
          const P = this.pairs(id, ref, scale[ref]);
          const Rw = { theta: results[ref].theta, tx: results[ref].tx, ty: results[ref].ty, k: 1 };
          const inl = P.map(p => ({ a: p.a, b: AutoCalSolver.apply(Rw, p.b) }))
            .filter(p => { const q = AutoCalSolver.apply(curT, p.a); return Math.hypot(q[0] - p.b[0], q[1] - p.b[1]) < 0.45; });
          if (inl.length >= 6) { pool.push(...inl); refs++; }
        }
        if (refs < 2 || pool.length < 12) continue;
        const T = AutoCalSolver.fit(pool, !C.fixedScale);
        if (!C.fixedScale && !(T.k > 0.2 && T.k < 40)) continue;
        const err = Math.sqrt(pool.reduce((s, p) => { const q = AutoCalSolver.apply(T, p.a); return s + (q[0] - p.b[0]) ** 2 + (q[1] - p.b[1]) ** 2; }, 0) / pool.length);
        const k = C.fixedScale ? 1 : T.k;
        scale[id] = k;
        results[id] = { ...cur, theta: T.theta, tx: T.tx, ty: T.ty, k, h: C.fixedScale ? null : k + (C.steep ? 0.85 : 0), err, n: pool.length, refs, refined: true };
      }
    }
  }

  // ref results are rigid world transforms of already-scaled positions; L maps unit-scale a -> ref-scaled positions
  // expressed in the ref camera's local frame (scaled). Compose: world = Rref(L(a)).
  static compose0(Rref, L) {
    const c = Math.cos(Rref.theta), s = Math.sin(Rref.theta);
    return { theta: Rref.theta + L.theta, tx: c * L.tx - s * L.ty + Rref.tx, ty: s * L.tx + c * L.ty + Rref.ty };
  }
}

module.exports = { AutoCalSolver };
