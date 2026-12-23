/*
 * EYE — geometry core.
 *
 * Conventions
 *  - World / ground frame: X, Y on the floor (metres), Z up. The layout points
 *    (A, B, C, D ...) define it.
 *  - Camera frame (OpenCV style): x right, y down, z forward.
 *  - Image coords: pixels of the video frame, origin top-left.
 *
 * Pipeline
 *  1. Calibration: user taps where known floor points appear in the image
 *     -> homography H (ground XY -> image uv).
 *  2. With an assumed focal length (from FOV) H is decomposed into a full
 *     camera P = K [R | t]  (pose in the shared ground map).
 *  3. Detection bbox bottom-centre --H^-1--> ground position of the object.
 *     bbox top --> object height via the vertical line above the foot point.
 *  4. Any other camera projects that 3D box with its own P => x-ray overlay.
 *
 * Works in browser (window.Geom) and node (module.exports).
 */
(function (root) {
  'use strict';

  // ---------- small linear algebra ----------
  function solve(A, b) {
    // Gaussian elimination with partial pivoting. A: n x n (array of rows), b: n
    const n = b.length;
    const M = A.map((r, i) => r.slice().concat([b[i]]));
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      if (Math.abs(M[p][c]) < 1e-12) return null;
      [M[c], M[p]] = [M[p], M[c]];
      for (let r = 0; r < n; r++) {
        if (r === c) continue;
        const f = M[r][c] / M[c][c];
        if (f === 0) continue;
        for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
      }
    }
    return M.map((r, i) => r[n] / r[i]);
  }

  function mat3Mul(A, B) {
    const C = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++)
      C[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j];
    return C;
  }
  function mat3Vec(A, v) {
    return [A[0][0] * v[0] + A[0][1] * v[1] + A[0][2] * v[2],
            A[1][0] * v[0] + A[1][1] * v[1] + A[1][2] * v[2],
            A[2][0] * v[0] + A[2][1] * v[1] + A[2][2] * v[2]];
  }
  function mat3T(A) { return [[A[0][0], A[1][0], A[2][0]], [A[0][1], A[1][1], A[2][1]], [A[0][2], A[1][2], A[2][2]]]; }
  function mat3Inv(m) {
    const [a, b, c] = m[0], [d, e, f] = m[1], [g, h, i] = m[2];
    const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
    const det = a * A + b * B + c * C;
    if (Math.abs(det) < 1e-15) return null;
    const s = 1 / det;
    return [[A * s, -(b * i - c * h) * s, (b * f - c * e) * s],
            [B * s, (a * i - c * g) * s, -(a * f - c * d) * s],
            [C * s, -(a * h - b * g) * s, (a * e - b * d) * s]];
  }
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = (a) => Math.hypot(a[0], a[1], a[2]);
  const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];

  // ---------- homography ----------
  /** src: [[x,y]...] (ground), dst: [[u,v]...] (image). n >= 4. Returns 3x3 H with dst ~ H*src. */
  function homography(src, dst) {
    const n = src.length;
    if (n < 4) return null;
    // Normalise for numerical stability (Hartley)
    const nrm = (pts) => {
      let mx = 0, my = 0; pts.forEach(p => { mx += p[0]; my += p[1]; }); mx /= pts.length; my /= pts.length;
      let d = 0; pts.forEach(p => { d += Math.hypot(p[0] - mx, p[1] - my); }); d /= pts.length;
      const s = d > 1e-12 ? Math.SQRT2 / d : 1;
      return { T: [[s, 0, -s * mx], [0, s, -s * my], [0, 0, 1]], pts: pts.map(p => [(p[0] - mx) * s, (p[1] - my) * s]) };
    };
    const ns = nrm(src), nd = nrm(dst);
    // Least squares with h33 = 1 -> normal equations (8x8)
    const AtA = Array.from({ length: 8 }, () => new Array(8).fill(0));
    const Atb = new Array(8).fill(0);
    const addRow = (r, b) => {
      for (let i = 0; i < 8; i++) { Atb[i] += r[i] * b; for (let j = 0; j < 8; j++) AtA[i][j] += r[i] * r[j]; }
    };
    for (let i = 0; i < n; i++) {
      const [x, y] = ns.pts[i], [u, v] = nd.pts[i];
      addRow([x, y, 1, 0, 0, 0, -u * x, -u * y], u);
      addRow([0, 0, 0, x, y, 1, -v * x, -v * y], v);
    }
    const h = solve(AtA, Atb);
    if (!h) return null;
    const Hn = [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1]];
    const H = mat3Mul(mat3Inv(nd.T), mat3Mul(Hn, ns.T));
    const s = H[2][2];
    return H.map(r => r.map(v => v / s));
  }

  function applyH(H, x, y) {
    const w = H[2][0] * x + H[2][1] * y + H[2][2];
    return [(H[0][0] * x + H[0][1] * y + H[0][2]) / w, (H[1][0] * x + H[1][1] * y + H[1][2]) / w, w];
  }

  // ---------- camera model ----------
  /** Intrinsics guess. fovDeg is measured along the LONGER image side. */
  function intrinsics(W, H, fovDeg) {
    const f = (Math.max(W, H) / 2) / Math.tan((fovDeg * Math.PI / 180) / 2);
    return { f, fy: f, cx: W / 2, cy: H / 2, W, H };
  }

  /**
   * Build a full camera from ground<->image correspondences.
   * pts: [{x,y,u,v}] (ground metres, image pixels), at least 4.
   * Returns camera object or null.
   */
  function cameraFromPoints(pts, W, Hh, fovDeg, Kgiven) {
    if (!pts || pts.length < 4) return null;
    const Hm = homography(pts.map(p => [p.x, p.y]), pts.map(p => [p.u, p.v]));
    if (!Hm) return null;
    const K = Kgiven || intrinsics(W, Hh, fovDeg), fyK = K.fy || K.f;
    const Kinv = [[1 / K.f, 0, -K.cx / K.f], [0, 1 / fyK, -K.cy / fyK], [0, 0, 1]];
    const M = mat3Mul(Kinv, Hm);
    let m1 = [M[0][0], M[1][0], M[2][0]], m2 = [M[0][1], M[1][1], M[2][1]], m3 = [M[0][2], M[1][2], M[2][2]];
    let lam = 2 / (norm(m1) + norm(m2));
    // points must be in front of the camera (z > 0)
    const zc = lam * (m1[2] * pts[0].x + m2[2] * pts[0].y + m3[2]);
    if (zc < 0) lam = -lam;
    const r1 = scale(m1, lam), r2 = scale(m2, lam), t = scale(m3, lam);
    let r3 = cross(r1, r2); r3 = scale(r3, 1 / norm(r3));
    let cam = buildCam(K, r1, r2, r3, t, Hm);
    if (cam.C[2] < 0) cam = buildCam(K, r1, r2, scale(r3, -1), t, Hm); // make Z point up (camera above floor)
    // reprojection error (pixels)
    let err = 0; pts.forEach(p => { const q = project(cam, [p.x, p.y, 0]); err += Math.hypot(q[0] - p.u, q[1] - p.v); });
    cam.reprojErr = err / pts.length;
    cam.fov = fovDeg;
    return cam;
  }

  function buildCam(K, r1, r2, r3, t, Hm) {
    const R = [[r1[0], r2[0], r3[0]], [r1[1], r2[1], r3[1]], [r1[2], r2[2], r3[2]]]; // world -> cam (columns r1 r2 r3)
    const Rinv = mat3Inv(R);
    const C = scale(mat3Vec(Rinv, t), -1);
    const cam = { K, R, t, C, H: Hm, Hinv: mat3Inv(Hm) };
    cam.forward = [R[2][0], R[2][1], R[2][2]]; // camera z axis in world (approx, R near-orthonormal)
    cam.right = [R[0][0], R[0][1], R[0][2]];
    cam.yaw = Math.atan2(cam.forward[1], cam.forward[0]);
    cam.pitch = Math.asin(Math.max(-1, Math.min(1, cam.forward[2] / (norm(cam.forward) || 1))));
    return cam;
  }

  /** Orthonormalise rotation (columns), keeping its handedness. */
  function orthonormal(R) {
    let c1 = [R[0][0], R[1][0], R[2][0]], c2 = [R[0][1], R[1][1], R[2][1]], c3 = [R[0][2], R[1][2], R[2][2]];
    const handed = Math.sign(dot(cross(c1, c2), c3)) || 1;
    c1 = scale(c1, 1 / norm(c1));
    c2 = sub(c2, scale(c1, dot(c1, c2))); c2 = scale(c2, 1 / norm(c2));
    c3 = scale(cross(c1, c2), handed);
    return [[c1[0], c2[0], c3[0]], [c1[1], c2[1], c3[1]], [c1[2], c2[2], c3[2]]];
  }

  /** Camera with a new rotation, same centre (used for gyro head tracking). */
  function withRotation(cam, Rnew) {
    const out = camFromRC(cam.K, Rnew, cam.C);
    out.reprojErr = cam.reprojErr; out.fov = cam.fov;
    return out;
  }

  /** Camera from intrinsics K ({f, fy?, cx, cy, W, H}), rotation R (cam <- world) and centre C (world). */
  function camFromRC(K, R, C) {
    const t = scale(mat3Vec(R, C), -1);
    const r1 = [R[0][0], R[1][0], R[2][0]], r2 = [R[0][1], R[1][1], R[2][1]], r3 = [R[0][2], R[1][2], R[2][2]];
    const fy = K.fy || K.f;
    const Kc = (v) => [K.f * v[0] + K.cx * v[2], fy * v[1] + K.cy * v[2], v[2]];
    const c1 = Kc(r1), c2 = Kc(r2), c3 = Kc(t);
    const Hm = [[c1[0], c2[0], c3[0]], [c1[1], c2[1], c3[1]], [c1[2], c2[2], c3[2]]];
    const cam = buildCam(K, r1, r2, r3, t, Hm);
    cam.C = C.slice();
    return cam;
  }

  /** world [X,Y,Z] -> camera coords */
  function toCam(cam, P) { return add(mat3Vec(cam.R, P), cam.t); }

  /** world -> [u, v, zCam]. zCam <= 0 means behind the camera. */
  function project(cam, P) {
    const c = toCam(cam, P);
    const K = cam.K;
    return [K.f * c[0] / c[2] + K.cx, (K.fy || K.f) * c[1] / c[2] + K.cy, c[2]];
  }

  /** image (u,v) -> ground [X, Y] via H^-1 (assumes the point lies on the floor). */
  function imageToGround(cam, u, v) {
    const g = applyH(cam.Hinv, u, v);
    // the ray must hit the floor in front of the camera
    const c = toCam(cam, [g[0], g[1], 0]);
    if (!(c[2] > 0)) return null;
    return [g[0], g[1]];
  }

  /** Estimate horizontal ground distance from anatomical keypoint spans (MonoLoco-style stature prior). */
  function statureDepth(cam, kp, uCenter, bh = 0) {
    if (!kp || kp.length < 17) return null;
    const fy = cam.K.fy || cam.K.f;
    const avgY = (ids, thr = 0.35) => {
      const pts = ids.map(i => kp[i]).filter(k => k && k[2] > thr);
      return pts.length ? pts.reduce((s, k) => s + k[1], 0) / pts.length : NaN;
    };
    const avgX = (ids, thr = 0.35) => {
      const pts = ids.map(i => kp[i]).filter(k => k && k[2] > thr);
      return pts.length ? pts.reduce((s, k) => s + k[0], 0) / pts.length : NaN;
    };
    const faceY = avgY([0, 1, 2], 0.35), shY = avgY([5, 6], 0.35);
    const hipY = avgY([11, 12], 0.25), kneeY = avgY([13, 14], 0.35), ankleY = avgY([15, 16], 0.35);
    const torsoPx = (isFinite(shY) && isFinite(hipY) && (hipY - shY) > 10) ? (hipY - shY)
      : (isFinite(faceY) && isFinite(hipY) && (hipY - faceY) > 14 ? (hipY - faceY) * 0.69 : NaN);
    // Seated / bent-leg posture: thighs are horizontal or legs tucked, so ankle/knee vertical span is compressed
    const seated = isFinite(torsoPx) && (
      (isFinite(kneeY) && (kneeY - hipY) < 0.42 * torsoPx) ||
      (isFinite(ankleY) && (ankleY - hipY) < 1.05 * torsoPx)
    );
    const candidates = seated ? [
      [faceY, hipY,   0.72, 0.14],
      [shY,   hipY,   0.50, 0.17],
    ] : [
      [faceY, ankleY, 1.50, 0.11],
      [shY,   ankleY, 1.34, 0.11],
      [faceY, kneeY,  1.12, 0.13],
      [hipY,  ankleY, 0.84, 0.14],
      [faceY, hipY,   0.72, 0.14],
      [shY,   hipY,   0.50, 0.17],
    ];
    let best = null;
    for (const [y0, y1, realM, relErr] of candidates) {
      if (!isFinite(y0) || !isFinite(y1)) continue;
      const px = y1 - y0;
      if (px < Math.max(20, (bh || 0) * 0.22)) continue;
      if (bh > 45 && px < (realM / 1.75) * bh * 0.42) continue; // corrupted/crushed joint span relative to box
      if (!best || px > best.px) best = { px, realM, relErr, vMid: (y0 + y1) / 2 };
    }
    if (!best) return null;
    const cx = avgX([11, 12, 5, 6], 0.25);
    const u = isFinite(cx) ? cx : uCenter;
    const dCam = [(u - cam.K.cx) / cam.K.f, (best.vMid - cam.K.cy) / fy, 1];
    const dW = mat3Vec(mat3T(cam.R), dCam);
    const dN = norm(dW) || 1;
    const horiz = Math.hypot(dW[0], dW[1]) / dN;
    const dist3 = (best.realM * fy) / best.px;
    const r = Math.max(0.35, dist3 * Math.max(0.25, horiz));
    if (bh > 40 && r > Math.max(12, 2.2 * ((1.70 * fy) / Math.max(20, bh)))) return null;
    return { r, sig: best.relErr * r + 0.16, ux: dW[0] / (Math.hypot(dW[0], dW[1]) || 1), uy: dW[1] / (Math.hypot(dW[0], dW[1]) || 1), u, seated };
  }

  /**
   * Object from a detection bbox [x, y, w, h] in image px.
   * Returns {x, y, h, w, dist, ux, uy, sigR, sigT} in metres or null.
   */
  function bboxToWorld(cam, bbox, foot, opts) {
    const [bx, by, bw, bh] = bbox;
    const K = cam.K, fy = K.fy || K.f;
    const kp = opts && opts.kp;
    const torsoPts = kp ? [11, 12, 5, 6].map(i => kp[i]).filter(k => k && k[2] > 0.25) : [];
    const uCenter = torsoPts.length ? torsoPts.reduce((s, k) => s + k[0], 0) / torsoPts.length : (foot ? foot[0] : bx + bw / 2);
    const footU = foot ? foot[0] : uCenter, footV = foot ? foot[1] : by + bh;
    const g = imageToGround(cam, footU, footV);
    const sz = kp ? statureDepth(cam, kp, uCenter, bh) : null;
    const seated = !!(sz && sz.seated);
    const realAnkles = !!(kp && !seated && [15, 16].some(i => kp[i] && kp[i][2] > 0.35) && !(foot && foot.estimated));

    if (!g && !sz) return null;

    // Bearing unit vector on the ground plane
    const rayRef = mat3Vec(mat3T(cam.R), [(uCenter - K.cx) / K.f, (by + bh * 0.5 - K.cy) / fy, 1]);
    let ux = rayRef[0], uy = rayRef[1];
    let ul = Math.hypot(ux, uy);
    const hasHw = !!(opts && isFinite(opts.hwDepth) && opts.hwDepth > 0.35 && opts.hwDepth < 14);
    const hasAi = !!(opts && isFinite(opts.aiDepth) && opts.aiDepth > 0.30 && opts.aiDepth < 16);
    if (sz && (seated || !g || !realAnkles)) {
      ux = sz.ux; uy = sz.uy; ul = 1;
    } else if (g && !hasHw && !hasAi && (!kp || realAnkles)) {
      const gx = g[0] - cam.C[0], gy = g[1] - cam.C[1];
      const gl = Math.hypot(gx, gy);
      if (gl > 1e-4) { ux = gx; uy = gy; ul = gl; }
    }
    if (ul < 1e-6) return null;
    ux /= ul; uy /= ul;

    // Steeply overhead (true drone / ceiling camera >= 2.2m high without depth sensor)
    const gDist = g ? Math.hypot(g[0] - cam.C[0], g[1] - cam.C[1]) : (sz ? sz.r : 99);
    const steep = cam.C[2] >= 2.2 && Math.atan2(cam.C[2], gDist) > 55 * Math.PI / 180 && !hasHw && !hasAi;
    if (steep && g) {
      const d = mat3Vec(mat3T(cam.R), [(bx + bw / 2 - K.cx) / K.f, (by + bh / 2 - K.cy) / fy, 1]);
      const zMid = opts && opts.midZ != null ? opts.midZ : 0.85;
      if (d[2] < -1e-6 && cam.C[2] > zMid + 1e-6) {
        const s = (zMid - cam.C[2]) / d[2];
        const x = cam.C[0] + d[0] * s, y = cam.C[1] + d[1] * s;
        const dist = Math.hypot(x - cam.C[0], y - cam.C[1]);
        return { x, y, h: 0, w: 0, dist, steep, ux, uy, sigR: 0.35, sigT: 0.35 };
      }
      return { x: g[0], y: g[1], h: 0, w: 0, dist: gDist, steep, ux, uy, sigR: 0.35, sigT: 0.35 };
    }

    // Fused range along (ux, uy): combine hardware ARCore depth, AI metric depth, stature depth, and ground ray
    let hwR = null, hwSig = null;
    if (hasHw) {
      const vCam = [(uCenter - K.cx) / K.f, (by + bh * 0.38 - K.cy) / fy, 1];
      const vW = mat3Vec(mat3T(cam.R), vCam);
      const rCand = Math.max(0.35, opts.hwDepth * Math.hypot(vW[0], vW[1]));
      if (!sz || rCand <= sz.r * 1.85) { hwR = rCand; hwSig = 0.20 + 0.03 * hwR; }
    }
    let aiR = null, aiSig = null;
    if (hasAi) {
      const vCam = [(uCenter - K.cx) / K.f, (by + bh * 0.36 - K.cy) / fy, 1];
      const vW = mat3Vec(mat3T(cam.R), vCam);
      const rCand = Math.max(0.30, opts.aiDepth * Math.hypot(vW[0], vW[1]));
      if (!sz || (rCand <= sz.r * 2.15 && rCand >= sz.r * 0.35)) { aiR = rCand; aiSig = 0.22 + 0.075 * aiR; }
    }

    let dist, sigR;
    if (hwR != null || aiR != null) {
      const srcs = [];
      if (hwR != null) srcs.push([hwR, hwSig]);
      if (aiR != null) srcs.push([aiR, aiSig]);
      const baseR = srcs.reduce((s, a) => s + a[0], 0) / srcs.length;
      if (sz && sz.r < baseR * 1.65 && sz.r > baseR * 0.50) srcs.push([sz.r, sz.sig]);
      if (g && realAnkles) {
        const sigRay = Math.max(0.18, ((gDist * gDist + cam.C[2] * cam.C[2]) / Math.max(0.25, Math.abs(cam.C[2]))) * 0.030);
        if (gDist <= baseR * 1.55 && gDist >= baseR * 0.55) srcs.push([gDist, sigRay]);
      }
      let wSum = 0, rSum = 0;
      for (const [r, s] of srcs) { const wi = 1 / (s * s); wSum += wi; rSum += wi * r; }
      dist = rSum / wSum;
      sigR = Math.sqrt(1 / wSum);
    } else if (!kp) {
      dist = gDist;
      sigR = Math.max(0.18, ((dist * dist + cam.C[2] * cam.C[2]) / Math.max(0.25, Math.abs(cam.C[2]))) * 0.025);
    } else if (g && realAnkles) {
      const sigRay = Math.max(0.16, ((gDist * gDist + cam.C[2] * cam.C[2]) / Math.max(0.25, Math.abs(cam.C[2]))) * 0.028);
      if (sz && (gDist > sz.r * 1.75 || gDist < sz.r * 0.45)) {
        dist = sz.r; sigR = sz.sig;
      } else if (sz) {
        const w1 = 1 / (sigRay * sigRay), w2 = 1 / (sz.sig * sz.sig);
        dist = (w1 * gDist + w2 * sz.r) / (w1 + w2);
        sigR = Math.sqrt(1 / (w1 + w2));
      } else {
        // Torso keypoints missing (edge/cropped turn frame): do not over-trust low-angle foot ray
        dist = gDist; sigR = Math.max(0.85, sigRay * 2.2);
      }
    } else if (sz) {
      dist = sz.r; sigR = sz.sig;
    } else {
      dist = gDist;
      sigR = Math.max(0.55, ((dist * dist + cam.C[2] * cam.C[2]) / Math.max(0.25, Math.abs(cam.C[2]))) * 0.045);
    }
    if (opts && isFinite(opts.turnRate) && opts.turnRate > 25) {
      sigR = Math.max(sigR, sigR * (1 + Math.min(2.5, (opts.turnRate - 20) / 35)));
    }

    const x = (!kp && g && hwR == null && aiR == null) ? g[0] : (cam.C[0] + ux * dist);
    const y = (!kp && g && hwR == null && aiR == null) ? g[1] : (cam.C[1] + uy * dist);
    const c0 = toCam(cam, [x, y, 0]);
    const r3 = [cam.R[0][2], cam.R[1][2], cam.R[2][2]];
    const a = (by - K.cy) / fy;
    const den = a * r3[2] - r3[1];
    let h = Math.abs(den) > 1e-9 ? (c0[1] - a * c0[2]) / den : NaN;
    if (!isFinite(h) || h <= 0) h = bh * Math.max(0.3, c0[2]) / fy;
    if (kp && (!realAnkles || h < 0.8 || h > 2.4)) h = Math.max(1.2, Math.min(2.0, h > 0 ? h : 1.7));
    const w = bw * Math.max(0.3, c0[2]) / K.f;
    const sigT = Math.max(0.20, 0.07 * dist);
    return { x, y, h, w, dist, steep: false, ux, uy, sigR, sigT };
  }

  /**
   * Billboard quad (facing the camera) for an object standing at (x,y) with size w x h.
   * Returns {pts:[bl, br, tr, tl] in image px, foot:[u,v], visible, inFrame, angle, dist}
   */
  function objectQuad(cam, x, y, w, h, z0 = 0) {
    let dx = x - cam.C[0], dy = y - cam.C[1];
    const dist = Math.hypot(dx, dy) || 1e-6;
    dx /= dist; dy /= dist;
    const px = -dy * w / 2, py = dx * w / 2;
    const world = [[x - px, y - py, z0], [x + px, y + py, z0], [x + px, y + py, z0 + h], [x - px, y - py, z0 + h]];
    const pr = world.map(p => project(cam, p));
    const foot = project(cam, [x, y, z0]);
    const head = project(cam, [x, y, z0 + h]);
    const visible = pr.every(p => p[2] > 0.05);
    // which image side does it lie on? -> use camera-relative angle
    const v = [x - cam.C[0], y - cam.C[1], z0 + h / 2 - cam.C[2]];
    const cc = mat3Vec(cam.R, v);
    const angle = Math.atan2(cc[0], cc[2]); // + right, - left
    let inFrame = false;
    if (visible) {
      const W = cam.K.W, H = cam.K.H;
      const us = pr.map(p => p[0]), vs = pr.map(p => p[1]);
      inFrame = Math.max(...us) > 0 && Math.min(...us) < W && Math.max(...vs) > 0 && Math.min(...vs) < H;
    }
    // ensure left-to-right ordering on screen
    if (visible && pr[0][0] > pr[1][0]) { [pr[0], pr[1]] = [pr[1], pr[0]]; [pr[2], pr[3]] = [pr[3], pr[2]]; }
    return { pts: pr, foot, head, visible, inFrame, angle, dist };
  }

  // ---------- device orientation (gyro head tracking) ----------
  const deg = Math.PI / 180;
  /** W3C DeviceOrientation -> rotation matrix earth <- device  (R = Rz(a) Rx(b) Ry(g)) */
  function deviceRotation(alpha, beta, gamma) {
    const a = (alpha || 0) * deg, b = (beta || 0) * deg, g = (gamma || 0) * deg;
    const ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b), cg = Math.cos(g), sg = Math.sin(g);
    const Rz = [[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]];
    const Rx = [[1, 0, 0], [0, cb, -sb], [0, sb, cb]];
    const Ry = [[cg, 0, sg], [0, 1, 0], [-sg, 0, cg]];
    return mat3Mul(Rz, mat3Mul(Rx, Ry));
  }
  /** device <- camera for the rear camera, given screen orientation angle (deg). */
  function deviceFromCam(screenAngle) {
    const th = -(screenAngle || 0) * deg;
    const Rz = [[Math.cos(th), -Math.sin(th), 0], [Math.sin(th), Math.cos(th), 0], [0, 0, 1]];
    return mat3Mul(Rz, [[1, 0, 0], [0, -1, 0], [0, 0, -1]]);
  }
  /**
   * Gyro anchor: given the calibrated camera and the device orientation at calibration,
   * returns f(currentOrientation) -> updated camera (rotation only; position fixed).
   */
  function gyroAnchor(cam, ori0, screenAngle) {
    const D = deviceFromCam(screenAngle);
    const Gc = mat3T(orthonormal(cam.R)); // ground <- cam
    const E = mat3Mul(Gc, mat3Mul(mat3Inv(D), mat3T(deviceRotation(ori0.alpha, ori0.beta, ori0.gamma)))); // ground <- earth
    return function (ori) {
      const Gt = mat3Mul(E, mat3Mul(deviceRotation(ori.alpha, ori.beta, ori.gamma), D));
      return withRotation(cam, mat3T(Gt));
    };
  }

  /** Ground-truth camera looking from C at target (used by the simulator / tests). */
  function lookAt(C, target, W, Hh, fovDeg) {
    const K = intrinsics(W, Hh, fovDeg);
    let f = sub(target, C); f = scale(f, 1 / norm(f));
    let r = cross(f, [0, 0, 1]); r = scale(r, 1 / norm(r));
    const d = cross(f, r);
    const R = [r, d, f]; // rows = camera axes in world
    const t = scale(mat3Vec(R, C), -1);
    const r1 = [R[0][0], R[1][0], R[2][0]], r2 = [R[0][1], R[1][1], R[2][1]], r3 = [R[0][2], R[1][2], R[2][2]];
    const Kc = (v) => [K.f * v[0] + K.cx * v[2], K.f * v[1] + K.cy * v[2], v[2]];
    const c1 = Kc(r1), c2 = Kc(r2), c3 = Kc(t);
    const Hm = [[c1[0], c2[0], c3[0]], [c1[1], c2[1], c3[1]], [c1[2], c2[2], c3[2]]];
    const cam = buildCam(K, r1, r2, r3, t, Hm);
    cam.C = C.slice(); cam.fov = fovDeg; cam.reprojErr = 0;
    return cam;
  }

  /** Ground footprint of the camera's view (polygon, clipped at maxRange metres). */
  function footprint(cam, maxRange = 12) {
    const K = cam.K, W = K.W, H = K.H, Rt = mat3T(cam.R);
    const border = [];
    const N = 8;
    for (let i = 0; i <= N; i++) border.push([W * i / N, H]);       // bottom edge L->R
    for (let i = 1; i <= N; i++) border.push([W, H - H * i / N]);   // right edge
    for (let i = 1; i <= N; i++) border.push([W - W * i / N, 0]);   // top edge R->L
    for (let i = 1; i < N; i++) border.push([0, H * i / N]);        // left edge
    const out = [];
    for (const [u, v] of border) {
      const d = mat3Vec(Rt, [(u - K.cx) / K.f, (v - K.cy) / (K.fy || K.f), 1]); // ray dir in world
      let p = null;
      if (d[2] < -1e-6) { const s = -cam.C[2] / d[2]; p = [cam.C[0] + d[0] * s, cam.C[1] + d[1] * s]; }
      const hl = Math.hypot(d[0], d[1]);
      if (!p || Math.hypot(p[0] - cam.C[0], p[1] - cam.C[1]) > maxRange) {
        if (hl < 1e-6) continue;
        p = [cam.C[0] + d[0] / hl * maxRange, cam.C[1] + d[1] / hl * maxRange];
      }
      out.push([+p[0].toFixed(2), +p[1].toFixed(2)]);
    }
    return out;
  }

  /** Camera as sent to the hub with detections (for 3D skeletons): K as image fractions, rotation rows, centre. */
  function wireCam(cam) {
    if (!cam || !cam.K || !cam.R) return null;
    const K = cam.K, R = cam.R, r = (v, d) => +v.toFixed(d);
    return { K: [r(K.f / K.W, 5), r((K.fy || K.f) / K.H, 5), r(K.cx / K.W, 5), r(K.cy / K.H, 5)],
      R: [R[0][0], R[0][1], R[0][2], R[1][0], R[1][1], R[1][2], R[2][0], R[2][1], R[2][2]].map(v => r(v, 5)), C: cam.C.map(v => r(v, 3)) };
  }
  /** Joints in pixels -> image fractions. */
  function wireKp(kp, W, H) {
    return kp && kp.length === 17 ? kp.map(k => [+(k[0] / W).toFixed(4), +(k[1] / H).toFixed(4), +(+k[2]).toFixed(2)]) : undefined;
  }
  /** Floor (height in metres) a camera stands on: the highest floor at least 0.3 m below it. */
  function floorOf(cam, floors) {
    const zs = (floors || []).map(f => +f.z).filter(isFinite).sort((a, b) => a - b);
    if (!cam || zs.length < 2) return 0;
    let best = zs[0];
    for (const z of zs) if (z <= cam.C[2] - 0.3) best = z;
    return best;
  }
  /** The same camera with its floor at height fz moved down to z = 0 (so floor-plane maths works on any floor). */
  const floorCache = new WeakMap();
  function onFloor(cam, fz) {
    if (!cam || !fz) return cam;
    const hit = floorCache.get(cam);
    if (hit && hit.fz === fz) return hit.cam;
    const out = camFromRC(cam.K, cam.R, [cam.C[0], cam.C[1], cam.C[2] - fz]);
    out.fov = cam.fov; out.reprojErr = cam.reprojErr;
    floorCache.set(cam, { fz, cam: out });
    return out;
  }

  /** Serializable pose summary for the map. */
  function poseSummary(cam, fz = 0) {
    if (!cam) return null;
    return { C: cam.C.map(v => +v.toFixed(3)), yaw: +cam.yaw.toFixed(4), pitch: +cam.pitch.toFixed(4),
             fov: cam.fov, hfov: 2 * Math.atan((cam.K.W / 2) / cam.K.f), err: +(cam.reprojErr || 0).toFixed(2),
             foot: footprint(onFloor(cam, fz)), fz: fz || undefined };
  }

  const Geom = { solve, homography, applyH, intrinsics, cameraFromPoints, project, toCam, imageToGround,
    bboxToWorld, objectQuad, wireCam, wireKp, floorOf, onFloor, deviceRotation, deviceFromCam, gyroAnchor, withRotation, camFromRC, orthonormal, poseSummary, lookAt, footprint,
    mat3Mul, mat3Vec, mat3T, mat3Inv, cross, dot, norm };
  if (typeof module !== 'undefined' && module.exports) module.exports = Geom;
  else root.Geom = Geom;
})(typeof window !== 'undefined' ? window : globalThis);
