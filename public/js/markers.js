/*
 * EYE markers — self-contained square fiducial markers (ArUco-style) for 6-DoF phone tracking.
 *
 * Marker = 6x6 cells: a black border ring + 4x4 inner bits (1 = white), printed with a white margin.
 * Each marker has an id and a known pose in the world (layout.markers). Seeing one marker
 * gives the full camera position + rotation (homography -> pose), every frame.
 *
 * Works in the browser (window.Markers) and in node (tests).
 */
(function (root) {
  'use strict';
  const G = (typeof module !== 'undefined' && module.exports) ? require('./geom.js') : root.Geom;

  // ------------------------------------------------------------ dictionary
  const rot = (c) => { // rotate the 4x4 bit grid 90deg clockwise
    let o = 0;
    for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) if (c & (1 << (r * 4 + k))) o |= 1 << (k * 4 + (3 - r));
    return o;
  };
  const pop = (x) => { let n = 0; while (x) { n += x & 1; x >>>= 1; } return n; };
  const ham = (a, b) => pop((a ^ b) & 0xffff);
  const DICT = (() => {
    const out = [];
    let s = 20261129;
    const rnd = () => (s = (Math.imul(s, 1103515245) + 12345) >>> 0) >>> 8 & 0xffff;
    for (let tries = 0; tries < 200000 && out.length < 64; tries++) {
      const c = rnd();
      const ones = pop(c);
      if (ones < 5 || ones > 11) continue;
      const r1 = rot(c), r2 = rot(r1), r3 = rot(r2);
      if (ham(c, r1) < 5 || ham(c, r2) < 5 || ham(c, r3) < 5) continue;
      if (out.some(d => [c, r1, r2, r3].some(x => ham(x, d) < 5))) continue;
      out.push(c);
    }
    return out;
  })();

  /** 6x6 cell grid for a marker id (1 = white) */
  function cells(id) {
    const code = DICT[id];
    const g = [];
    for (let r = 0; r < 6; r++) {
      const row = [];
      for (let c = 0; c < 6; c++) {
        if (r === 0 || c === 0 || r === 5 || c === 5) row.push(0);
        else row.push((code >> ((r - 1) * 4 + (c - 1))) & 1);
      }
      g.push(row);
    }
    return g;
  }

  /** SVG for printing. sizeMM = side of the black square. */
  function svg(id, sizeMM) {
    const g = cells(id), cell = sizeMM / 6, m = cell * 0.5; // half-cell white quiet zone (+ the paper around it)
    let rects = '';
    for (let r = 0; r < 6; r++) for (let c = 0; c < 6; c++) if (!g[r][c]) rects += `<rect x="${(m + c * cell).toFixed(3)}" y="${(m + r * cell).toFixed(3)}" width="${(cell + 0.05).toFixed(3)}" height="${(cell + 0.05).toFixed(3)}"/>`;
    const W = sizeMM + 2 * m;
    return `<svg xmlns="http://www.w3.org/2000/svg" shape-rendering="crispEdges" width="${W}mm" height="${W}mm" viewBox="0 0 ${W} ${W}"><rect width="${W}" height="${W}" fill="#fff"/><g fill="#000">${rects}</g></svg>`;
  }

  // ------------------------------------------------------------ detection
  function toGray(img) {
    const { data, width: w, height: h } = img;
    const g = new Uint8Array(w * h);
    for (let i = 0, j = 0; i < g.length; i++, j += 4) g[i] = (data[j] * 77 + data[j + 1] * 150 + data[j + 2] * 29) >> 8;
    return g;
  }

  function threshold(g, w, h) {
    const I = new Float64Array((w + 1) * (h + 1));
    for (let y = 0; y < h; y++) {
      let row = 0;
      for (let x = 0; x < w; x++) { row += g[y * w + x]; I[(y + 1) * (w + 1) + x + 1] = I[y * (w + 1) + x + 1] + row; }
    }
    const r = Math.max(6, Math.round(Math.min(w, h) / 24));
    const bin = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) {
      const y0 = Math.max(0, y - r), y1 = Math.min(h, y + r + 1);
      for (let x = 0; x < w; x++) {
        const x0 = Math.max(0, x - r), x1 = Math.min(w, x + r + 1);
        const sum = I[y1 * (w + 1) + x1] - I[y0 * (w + 1) + x1] - I[y1 * (w + 1) + x0] + I[y0 * (w + 1) + x0];
        const mean = sum / ((x1 - x0) * (y1 - y0));
        bin[y * w + x] = g[y * w + x] < mean - 7 ? 1 : 0;
      }
    }
    return bin;
  }

  function hull(pts) { // monotone chain, pts [[x,y]]
    pts.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const cr = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    const lo = [], up = [];
    for (const p of pts) { while (lo.length >= 2 && cr(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop(); lo.push(p); }
    for (let i = pts.length - 1; i >= 0; i--) { const p = pts[i]; while (up.length >= 2 && cr(up[up.length - 2], up[up.length - 1], p) <= 0) up.pop(); up.push(p); }
    up.pop(); lo.pop();
    return lo.concat(up);
  }
  const polyArea = (q) => { let a = 0; for (let i = 0; i < q.length; i++) { const p = q[i], n = q[(i + 1) % q.length]; a += p[0] * n[1] - n[0] * p[1]; } return a / 2; };

  function quadFromHull(H) {
    if (H.length < 4) return null;
    let cx = 0, cy = 0; H.forEach(p => { cx += p[0]; cy += p[1]; }); cx /= H.length; cy /= H.length;
    let i0 = 0, best = -1;
    H.forEach((p, i) => { const d = (p[0] - cx) ** 2 + (p[1] - cy) ** 2; if (d > best) { best = d; i0 = i; } });
    let i2 = 0; best = -1;
    H.forEach((p, i) => { const d = (p[0] - H[i0][0]) ** 2 + (p[1] - H[i0][1]) ** 2; if (d > best) { best = d; i2 = i; } });
    const a = H[i0], b = H[i2];
    const side = (p) => (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
    let i1 = -1, i3 = -1, m1 = 0, m3 = 0;
    H.forEach((p, i) => { const s = side(p); if (s > m1) { m1 = s; i1 = i; } if (-s > m3) { m3 = -s; i3 = i; } });
    if (i1 < 0 || i3 < 0) return null;
    // order by hull index -> consistent winding
    return [i0, i1, i2, i3].sort((x, y) => x - y).map(i => H[i].slice());
  }

  // fit lines to boundary points of each side, intersect -> subpixel corners
  function refine(q, boundary) {
    const lines = [];
    for (let s = 0; s < 4; s++) {
      const a = q[s], b = q[(s + 1) % 4];
      const dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy);
      if (L < 4) return q;
      const nx = -dy / L, ny = dx / L;
      let sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0, n = 0;
      for (const p of boundary) {
        const t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (L * L);
        if (t < 0.12 || t > 0.88) continue;
        if (Math.abs((p[0] - a[0]) * nx + (p[1] - a[1]) * ny) > 2.5) continue;
        sx += p[0]; sy += p[1]; sxx += p[0] * p[0]; syy += p[1] * p[1]; sxy += p[0] * p[1]; n++;
      }
      if (n < 5) return q;
      const mx = sx / n, my = sy / n;
      const cxx = sxx / n - mx * mx, cyy = syy / n - my * my, cxy = sxy / n - mx * my;
      const th = 0.5 * Math.atan2(2 * cxy, cxx - cyy); // principal direction
      lines.push({ px: mx, py: my, dx: Math.cos(th), dy: Math.sin(th) });
    }
    const out = [];
    for (let s = 0; s < 4; s++) {
      const l1 = lines[(s + 3) % 4], l2 = lines[s];
      const den = l1.dx * l2.dy - l1.dy * l2.dx;
      if (Math.abs(den) < 1e-6) return q;
      const t = ((l2.px - l1.px) * l2.dy - (l2.py - l1.py) * l2.dx) / den;
      const p = [l1.px + l1.dx * t, l1.py + l1.dy * t];
      if (Math.hypot(p[0] - q[s][0], p[1] - q[s][1]) > 4) return q;
      out.push(p);
    }
    return out;
  }

  function sample(g, w, h, x, y) {
    const xi = Math.max(0, Math.min(w - 1, Math.round(x))), yi = Math.max(0, Math.min(h - 1, Math.round(y)));
    return g[yi * w + xi];
  }

  /**
   * Detect markers in an ImageData. Returns [{id, corners:[[x,y] x4 TL,TR,BR,BL in marker order], area}]
   * Corners are in the ImageData's pixel coordinates (+0.5 pixel-centre convention).
   */
  function detect(img) {
    const w = img.width, h = img.height;
    const g = toGray(img);
    const bin = threshold(g, w, h);
    const lab = new Int32Array(w * h);
    const stack = new Int32Array(w * h);
    const found = [];
    let next = 1;
    const minA = Math.max(60, w * h * 0.0004), maxA = w * h * 0.4;
    for (let start = 0; start < w * h; start++) {
      if (!bin[start] || lab[start]) continue;
      const L = next++;
      let sp = 0, cnt = 0, x0 = w, x1 = 0, y0 = h, y1 = 0;
      stack[sp++] = start; lab[start] = L;
      const boundary = [];
      while (sp) {
        const i = stack[--sp]; cnt++;
        const x = i % w, y = (i / w) | 0;
        if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
        let edge = false;
        if (x > 0) { const j = i - 1; if (bin[j]) { if (!lab[j]) { lab[j] = L; stack[sp++] = j; } } else edge = true; } else edge = true;
        if (x < w - 1) { const j = i + 1; if (bin[j]) { if (!lab[j]) { lab[j] = L; stack[sp++] = j; } } else edge = true; } else edge = true;
        if (y > 0) { const j = i - w; if (bin[j]) { if (!lab[j]) { lab[j] = L; stack[sp++] = j; } } else edge = true; } else edge = true;
        if (y < h - 1) { const j = i + w; if (bin[j]) { if (!lab[j]) { lab[j] = L; stack[sp++] = j; } } else edge = true; } else edge = true;
        if (edge && boundary.length < 20000) boundary.push([x + 0.5, y + 0.5]);
      }
      const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
      if (cnt < minA * 0.3 || bw * bh < minA || bw * bh > maxA || bw < 10 || bh < 10) continue;
      if (x0 === 0 || y0 === 0 || x1 === w - 1 || y1 === h - 1) continue; // touches the frame edge
      const H = hull(boundary.map(p => p.slice()));
      let q = quadFromHull(H);
      if (!q) continue;
      const aq = Math.abs(polyArea(q)), ah = Math.abs(polyArea(H));
      if (aq < minA || aq / ah < 0.88) continue;
      if (polyArea(q) < 0) q.reverse(); // clockwise in image (y down) => positive area here
      // reject very skinny quads
      const sides = q.map((p, i) => Math.hypot(q[(i + 1) % 4][0] - p[0], q[(i + 1) % 4][1] - p[1]));
      if (Math.min(...sides) / Math.max(...sides) < 0.15) continue;
      q = refine(q, boundary);
      const dec = decode(g, w, h, q);
      if (dec) found.push({ id: dec.id, corners: dec.corners, area: aq, err: dec.err });
    }
    // keep the best instance per id
    const byId = new Map();
    for (const f of found) { const o = byId.get(f.id); if (!o || f.area > o.area) byId.set(f.id, f); }
    return [...byId.values()];
  }

  function decode(g, w, h, q) {
    // homography unit grid (0..6) -> image quad
    const Hm = G.homography([[0, 0], [6, 0], [6, 6], [0, 6]], q);
    if (!Hm) return null;
    const at = (cx, cy) => { const p = G.applyH(Hm, cx, cy); return sample(g, w, h, p[0] - 0.5, p[1] - 0.5); };
    const cellVal = (r, c) => { let s = 0; for (const dy of [0.3, 0.5, 0.7]) for (const dx of [0.3, 0.5, 0.7]) s += at(c + dx, r + dy); return s / 9; };
    const vals = [];
    for (let r = 0; r < 6; r++) { const row = []; for (let c = 0; c < 6; c++) row.push(cellVal(r, c)); vals.push(row); }
    let border = 0, nb = 0;
    for (let r = 0; r < 6; r++) for (let c = 0; c < 6; c++) if (r === 0 || c === 0 || r === 5 || c === 5) { border += vals[r][c]; nb++; }
    border /= nb;
    let outside = 0, no = 0;
    for (let i = 0; i < 6; i++) for (const [cx, cy] of [[i + 0.5, -0.4], [i + 0.5, 6.4], [-0.4, i + 0.5], [6.4, i + 0.5]]) { outside += at(cx, cy); no++; }
    outside /= no;
    if (outside - border < 30) return null;
    const thr = (outside + border) / 2;
    let bad = 0;
    for (let r = 0; r < 6; r++) for (let c = 0; c < 6; c++) if ((r === 0 || c === 0 || r === 5 || c === 5) && vals[r][c] > thr) bad++;
    if (bad > 2) return null;
    let code = 0;
    for (let r = 1; r < 5; r++) for (let c = 1; c < 5; c++) if (vals[r][c] > thr) code |= 1 << ((r - 1) * 4 + (c - 1));
    // match against dictionary in 4 rotations
    let best = null;
    let cur = code;
    for (let k = 0; k < 4; k++) {
      for (let id = 0; id < DICT.length; id++) {
        const d = ham(cur, DICT[id]);
        if (d <= 1 && (!best || d < best.err)) best = { id, k, err: d };
      }
      cur = rot(cur);
    }
    if (!best) return null;
    // the sampled grid rotated k times clockwise equals the marker => marker TL sits at sampled corner (4-k)%4
    const corners = [0, 1, 2, 3].map(i => q[(i + 4 - best.k) % 4]);
    return { id: best.id, corners, err: best.err };
  }

  // ------------------------------------------------------------ pose
  /** Rotation matrix whose columns are the marker's x, y, z axes in world coordinates. */
  function markerFrame(m) {
    const yaw = (m.yaw || 0) * Math.PI / 180;
    if (m.mount === 'floor') return { O: [m.x, m.y, m.z || 0], X: [Math.cos(yaw), Math.sin(yaw), 0], Y: [-Math.sin(yaw), Math.cos(yaw), 0], Z: [0, 0, 1] };
    const Z = [Math.cos(yaw), Math.sin(yaw), 0], Y = [0, 0, 1];
    return { O: [m.x, m.y, m.z == null ? 1.2 : m.z], X: G.cross(Y, Z), Y, Z };
  }

  /** World-space positions of the marker's 4 corners (TL, TR, BR, BL). */
  function markerCornersWorld(m) {
    const F = markerFrame(m), s = (m.size || 0.18) / 2;
    return [[-s, s], [s, s], [s, -s], [-s, -s]].map(([a, b]) => [0, 1, 2].map(i => F.O[i] + F.X[i] * a + F.Y[i] * b));
  }

  // ------------------------------------------------------------ rotation helpers
  function expRot(w) { // Rodrigues
    const th = Math.hypot(w[0], w[1], w[2]);
    if (th < 1e-12) return [[1, -w[2], w[1]], [w[2], 1, -w[0]], [-w[1], w[0], 1]];
    const k = w.map(v => v / th), c = Math.cos(th), s = Math.sin(th), C1 = 1 - c;
    return [[c + k[0] * k[0] * C1, k[0] * k[1] * C1 - k[2] * s, k[0] * k[2] * C1 + k[1] * s],
            [k[1] * k[0] * C1 + k[2] * s, c + k[1] * k[1] * C1, k[1] * k[2] * C1 - k[0] * s],
            [k[2] * k[0] * C1 - k[1] * s, k[2] * k[1] * C1 + k[0] * s, c + k[2] * k[2] * C1]];
  }
  function rotAngle(A, B) { // angle between two rotations (deg)
    const M = G.mat3Mul(A, G.mat3T(B));
    return Math.acos(Math.max(-1, Math.min(1, (M[0][0] + M[1][1] + M[2][2] - 1) / 2))) * 180 / Math.PI;
  }
  function rotBetween(a, b) { // minimal rotation taking unit a to unit b
    const ax = G.cross(a, b), s = G.norm(ax), c = G.dot(a, b);
    if (s < 1e-9) return [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    return expRot(ax.map(v => v / s * Math.atan2(s, c)));
  }

  /**
   * Gauss-Newton pose refinement.  Minimises reprojection error of world points, plus optional priors:
   *   opts.up    : world up (0,0,1) expressed in camera coords (from the accelerometer)
   *   opts.Rprior: predicted rotation (from the gyro)
   * Returns {R, C, cost, rms}
   */
  function refinePose(K, P3, uv, R0, C0, opts = {}) {
    let R = G.orthonormal(R0), C = C0.slice();
    const wUp = opts.up ? (opts.upWeight || 400) : 0, wPr = opts.Rprior ? (opts.priorWeight || 300) : 0;
    const fy = K.fy || K.f;
    const resid = (R, C) => {
      const r = [];
      for (let i = 0; i < P3.length; i++) {
        const c = G.mat3Vec(R, [P3[i][0] - C[0], P3[i][1] - C[1], P3[i][2] - C[2]]);
        if (c[2] <= 1e-3) { r.push(1e3, 1e3); continue; }
        r.push(K.f * c[0] / c[2] + K.cx - uv[i][0], fy * c[1] / c[2] + K.cy - uv[i][1]);
      }
      if (wUp) { const u = [R[0][2], R[1][2], R[2][2]]; for (let k = 0; k < 3; k++) r.push(wUp * (u[k] - opts.up[k])); }
      if (wPr) { const D = G.mat3Mul(R, G.mat3T(opts.Rprior)); r.push(wPr * (D[2][1] - D[1][2]) / 2, wPr * (D[0][2] - D[2][0]) / 2, wPr * (D[1][0] - D[0][1]) / 2); }
      return r;
    };
    const cost = (r) => r.reduce((a, v) => a + v * v, 0);
    const apply = (R, C, d) => [G.mat3Mul(expRot([d[0], d[1], d[2]]), R), [C[0] + d[3], C[1] + d[4], C[2] + d[5]]];
    let r = resid(R, C), E = cost(r), lam = 1e-3, info = null;
    for (let it = 0; it < 20; it++) {
      const J = [];
      for (let k = 0; k < 6; k++) {
        const d = [0, 0, 0, 0, 0, 0]; d[k] = k < 3 ? 1e-5 : 1e-5;
        const [R2, C2] = apply(R, C, d);
        const r2 = resid(R2, C2);
        J.push(r2.map((v, i) => (v - r[i]) / 1e-5));
      }
      const A = Array.from({ length: 6 }, (_, i) => Array.from({ length: 6 }, (_, j) => J[i].reduce((a, v, n) => a + v * J[j][n], 0)));
      info = A;
      const g = Array.from({ length: 6 }, (_, i) => -J[i].reduce((a, v, n) => a + v * r[n], 0));
      let improved = false;
      for (let tries = 0; tries < 6; tries++) {
        const Ad = A.map((row, i) => row.map((v, j) => v + (i === j ? lam * (A[i][i] + 1e-9) : 0)));
        const d = G.solve(Ad, g);
        if (!d) break;
        const [R2, C2] = apply(R, C, d);
        const r2 = resid(R2, C2), E2 = cost(r2);
        if (E2 < E) { R = G.orthonormal(R2); C = C2; r = r2; lam = Math.max(1e-7, lam / 5); improved = E - E2 > 1e-9 * E; E = E2; break; }
        lam *= 10;
      }
      if (!improved) break;
    }
    let rep = 0; for (let i = 0; i < P3.length; i++) rep += r[2 * i] ** 2 + r[2 * i + 1] ** 2;
    return { R, C, cost: E, rms: Math.sqrt(rep / P3.length), info };
  }

  /** One-sigma position (m) and heading (rad) error of a refined pose for a corner error of px pixels. */
  function uncertainty(r, px) {
    if (!r.info) return { sp: 1, st: 1 };
    const col = (k) => G.solve(r.info.map((row, i) => row.map((v, j) => v + (i === j ? 1e-9 : 0))), [0, 1, 2, 3, 4, 5].map(i => i === k ? 1 : 0));
    const V = [0, 1, 2, 3, 4, 5].map(col);
    if (V.some(v => !v)) return { sp: 1, st: 1 };
    const u = [r.R[0][2], r.R[1][2], r.R[2][2]];                 // world up in camera axes: turning about it is heading
    let vy = 0; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) vy += u[i] * V[i][j] * u[j];
    return { sp: px * Math.sqrt(Math.max(0, (V[3][3] + V[4][4] + V[5][5]) / 3)), st: px * Math.sqrt(Math.max(0, vy)) };
  }

  /**
   * Where is a marker that is NOT in the layout yet? cam: this camera's world pose. Tries "on a wall" and "on the
   * floor" and keeps the one that agrees with gravity. Returns {id, x, y, z, yaw (deg), mount, size, rms, sp, st} or null.
   */
  function place(d, cam, size) {
    const K = cam.K, up = [cam.R[0][2], cam.R[1][2], cam.R[2][2]];
    let best = null;
    for (const mount of ['wall', 'floor']) {
      const s = solve([d], [{ id: d.id, x: 0, y: 0, z: 0, yaw: 0, mount, size }], K.W, K.H, 60, { K, up, upWeight: 800 });
      if (s && (!best || s.cost < best.s.cost)) best = { s, mount, second: best ? best.s.cost : Infinity };
      else if (s && best) best.second = s.cost;
    }
    if (!best || best.s.rms > 3) return null;
    const Mz = G.mat3Mul(G.mat3T(G.orthonormal(cam.R)), G.orthonormal(best.s.cam.R));       // world <- marker's own level frame
    const yaw = Math.atan2(Mz[1][0] - Mz[0][1], Mz[0][0] + Mz[1][1]), c = Math.cos(yaw), s = Math.sin(yaw), q = best.s.cam.C;
    return { id: d.id, x: cam.C[0] - (c * q[0] - s * q[1]), y: cam.C[1] - (s * q[0] + c * q[1]), z: cam.C[2] - q[2], yaw: yaw * 180 / Math.PI,
      mount: best.mount, size, rms: best.s.rms, sp: best.s.sp, st: best.s.st, dist: Math.hypot(...q) };
  }

  /**
   * Camera pose from detected markers (all corners used jointly).
   * dets: from detect(); layoutMarkers: [{id,x,y,z,yaw,mount,size}]
   * opts: { up, Rprior }  (see refinePose); opts.K = the real lens values when known (AR mode), else fovDeg is used
   * Returns {cam, ids, rms} or null.
   */
  function solve(dets, layoutMarkers, W, H, fovDeg, opts = {}) {
    const use = [];
    for (const d of dets) { const m = (layoutMarkers || []).find(m => +m.id === d.id); if (m) use.push({ d, m }); }
    if (!use.length) return null;
    use.sort((a, b) => b.d.area - a.d.area);
    const K = opts.K || G.intrinsics(W, H, fovDeg);
    const P3 = [], uv = [];
    use.forEach(({ d, m }) => { markerCornersWorld(m).forEach((P, i) => { P3.push(P); uv.push(d.corners[i]); }); });
    // initial guesses from the largest marker's homography + its planar-ambiguity twin
    const { d, m } = use[0];
    const s = (m.size || 0.18) / 2;
    const plane = [[-s, s], [s, s], [s, -s], [-s, -s]];
    const cm = G.cameraFromPoints(plane.map((p, i) => ({ x: p[0], y: p[1], u: d.corners[i][0], v: d.corners[i][1] })), W, H, fovDeg, opts.K);
    if (!cm) return null;
    const F = markerFrame(m);
    const Mw = [[F.X[0], F.Y[0], F.Z[0]], [F.X[1], F.Y[1], F.Z[1]], [F.X[2], F.Y[2], F.Z[2]]];
    const R1 = G.mat3Mul(G.orthonormal(cm.R), G.mat3T(Mw));
    const C1 = G.mat3Vec(Mw, cm.C).map((v, i) => v + F.O[i]);
    const dv = C1.map((v, i) => v - F.O[i]), dist = G.norm(dv), vh = dv.map(v => v / dist);
    const vt = (() => { const k = 2 * G.dot(F.Z, vh); return F.Z.map((z, i) => k * z - vh[i]); })(); // mirrored about the normal
    const Q = rotBetween(vh, vt.map(v => v / G.norm(vt)));
    const C2 = G.mat3Vec(Q, dv).map((v, i) => v + F.O[i]);
    const R2 = G.mat3Mul(R1, G.mat3T(Q));
    const inits = [[R1, C1], [R2, C2]];
    if (opts.Rprior && opts.Cprior) inits.push([opts.Rprior, opts.Cprior]);
    let best = null;
    for (const [R0, C0] of inits) {
      const r = refinePose(K, P3, uv, R0, C0, opts);
      if (!isFinite(r.cost)) continue;
      if (!best || r.cost < best.cost) best = r;
    }
    if (!best || best.rms > 6) return null;
    const cam = G.camFromRC(K, best.R, best.C);
    cam.fov = fovDeg; cam.reprojErr = best.rms; cam.markerIds = use.map(u => u.d.id);
    return { cam, ids: cam.markerIds, rms: best.rms, cost: best.cost, area: use[0].d.area, ...uncertainty(best, opts.pxSigma || 0.5) };
  }

  /**
   * Find the lens field of view from the markers themselves: the value at which all marker corners line up
   * best. Needs two or more known markers in view (one flat square does not pin the lens down).
   * Returns {fov, rms, gain} or null. `gain` = how much worse the fit is 10 degrees away (higher = surer).
   */
  function estimateFov(dets, layoutMarkers, W, H, opts = {}) {
    const known = dets.filter(d => (layoutMarkers || []).some(m => +m.id === d.id));
    if (known.length < 2) return null;
    const rmsAt = (f) => { const r = solve(known, layoutMarkers, W, H, f, opts); return r ? r.rms : Infinity; };
    let best = { fov: 0, rms: Infinity };
    for (let f = 44; f <= 112; f += 4) { const r = rmsAt(f); if (r < best.rms) best = { fov: f, rms: r }; }
    if (!isFinite(best.rms)) return null;
    for (let f = best.fov - 3; f <= best.fov + 3; f += 0.5) { const r = rmsAt(f); if (r < best.rms) best = { fov: f, rms: r }; }
    const side = Math.min(rmsAt(best.fov - 10), rmsAt(best.fov + 10));
    const gain = side / Math.max(0.05, best.rms);
    if (best.rms > 2.5 || gain < 2.5 || best.fov <= 45 || best.fov >= 111) return null;
    return { fov: best.fov, rms: best.rms, gain };
  }

  const Markers = { DICT, cells, svg, detect, solve, place, estimateFov, refinePose, markerFrame, markerCornersWorld, rot, rotAngle, expRot };
  if (typeof module !== 'undefined' && module.exports) module.exports = Markers;
  else root.Markers = Markers;
})(typeof window !== 'undefined' ? window : globalThis);
