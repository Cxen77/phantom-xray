/**
 * EYE camera-motion & parallax disentanglement (browser + Node test UMD).
 *
 * Uses the camera's ARCore 6-DoF translation C(t) together with each tracked person's bearing u(t)
 * and monocular/AI depth to:
 *   1. Triangulate range via 2-ray linear least squares when the user pans or sways sideways
 *      (motion parallax across frames: solves n_i^T X = n_i^T C_i).
 *   2. Separate camera forward/backward movement from real target motion: when the camera moves
 *      while rays + sliding-window backprojections agree on a stationary target P_bar (within
 *      sensor noise / alternating jitter), subtract camera ego-motion directly (rStatic = (P_bar - C).u);
 *      when directional divergence persists (person genuinely walks away), drop the lock cleanly.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.ParallaxTracker = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  function ParallaxTracker(opts = {}) {
    this.winMs = opts.winMs || 18000;
    this.staleMs = opts.staleMs || 25000;
    this.tracks = new Map();
  }

  ParallaxTracker.prototype.clear = function () {
    this.tracks.clear();
  };

  ParallaxTracker.prototype._triangulate = function (samples, cx, cy, ux, uy, rawDist) {
    if (samples.length < 4) return null;
    const first = samples[0], last = samples[samples.length - 1];
    let maxPerp = 0;
    for (const s of samples) {
      const dx = s.cx - first.cx, dy = s.cy - first.cy;
      const p = Math.abs(dx * uy - dy * ux);
      if (p > maxPerp) maxPerp = p;
    }
    if (maxPerp < 0.16) return null;

    // Solve weighted linear system Sum w_i (n_i n_i^T) X = Sum w_i (n_i^T C_i) n_i
    let a00 = 0, a01 = 0, a11 = 0, b0 = 0, b1 = 0, wSum = 0;
    const tNow = last.t;
    for (const s of samples) {
      const ageS = Math.max(0, (tNow - s.t) / 1000);
      const wi = Math.exp(-ageS / 1.8) / Math.max(0.04, s.sigT * s.sigT);
      const nx = -s.uy, ny = s.ux;
      const rhs = nx * s.cx + ny * s.cy;
      a00 += wi * nx * nx;
      a01 += wi * nx * ny;
      a11 += wi * ny * ny;
      b0 += wi * rhs * nx;
      b1 += wi * rhs * ny;
      wSum += wi;
    }
    const tr = a00 + a11;
    const det = a00 * a11 - a01 * a01;
    if (tr <= 1e-6 || det <= 1e-6) return null;
    const cross = (2 * Math.sqrt(det)) / tr;
    if (cross < 0.09) return null;

    const px = (a11 * b0 - a01 * b1) / det;
    const py = (a00 * b1 - a01 * b0) / det;
    const vx = px - cx, vy = py - cy;
    const rTri = vx * ux + vy * uy;
    if (!(rTri > 0.35 && rTri < 14)) return null;
    if (rawDist > 0.3 && (rTri > rawDist * 1.9 || rTri < rawDist * 0.45)) return null;

    let err2 = 0;
    for (const s of samples) {
      const wi = Math.exp(-Math.max(0, (tNow - s.t) / 1000) / 1.8);
      const d = (-s.uy) * (px - s.cx) + s.ux * (py - s.cy);
      err2 += wi * d * d;
    }
    const rms = Math.sqrt(err2 / Math.max(1e-6, wSum));
    if (rms > 0.24) return null;

    const sigTri = Math.max(0.14, 0.12 + 0.45 * rms + 0.015 * rTri);
    return { r: rTri, sig: sigTri, rms, baseline: maxPerp };
  };

  ParallaxTracker.prototype._worldMean = function (samples) {
    let sx = 0, sy = 0, ws = 0;
    for (const s of samples) {
      const w = 1 / Math.max(0.04, s.sigR * s.sigR);
      sx += w * (s.cx + s.ux * s.r);
      sy += w * (s.cy + s.uy * s.r);
      ws += w;
    }
    return ws > 0 ? [sx / ws, sy / ws] : [0, 0];
  };

  ParallaxTracker.prototype.refine = function (tid, cam, w, now = Date.now(), meta = {}) {
    if (!w || tid == null || !cam || !cam.C || !isFinite(w.dist)) return w;
    for (const [k, st] of this.tracks) if (now - st.tLast > this.staleMs) this.tracks.delete(k);

    const cx = cam.C[0], cy = cam.C[1];
    const ux = w.ux, uy = w.uy;
    const rawR = w.dist;
    const rawSigR = Math.max(0.22, w.sigR || 0.32);
    const sigT = Math.max(0.14, w.sigT || 0.22);
    const turnRate = meta.turnRate || 0;
    const sceneStatic = !!meta.sceneStatic;
    const pureRot = !!meta.pureRot;
    const rotating = pureRot || turnRate > 9;

    let st = this.tracks.get(tid);
    if (!st) {
      st = {
        samples: [{ cx, cy, ux, uy, r: rawR, sigR: rawSigR, sigT, t: now }],
        anchor: { x: w.x, y: w.y, cX: cx, cY: cy },
        signedDiv: 0,
        divFrames: 0,
        divStartT: now,
        crossDiv: 0,
        movingUntil: 0,
        tLast: now,
      };
      this.tracks.set(tid, st);
      return { ...w, sigR: Math.max(0.24, rawSigR), egoMode: 'raw' };
    }

    st.tLast = now;
    // Reference stationary world estimate from recent non-diverging consensus
    const ref = this._worldMean(st.samples);
    const ax = st.samples.length >= 3 ? ref[0] : 0.45 * st.anchor.x + 0.55 * ref[0];
    const ay = st.samples.length >= 3 ? ref[1] : 0.45 * st.anchor.y + 0.55 * ref[1];
    const dvx = ax - cx, dvy = ay - cy;
    const rStatic = dvx * ux + dvy * uy;
    const dAnc = Math.hypot(dvx, dvy);
    const dTheta = dAnc > 0.25 ? Math.acos(Math.max(-1, Math.min(1, rStatic / dAnc))) : 0;
    const camStep = Math.hypot(cx - st.anchor.cX, cy - st.anchor.cY);

    // Background-relative visual verification: if person stays locked to static walls/chair, suppress motion breaks
    const sErr = rawR - rStatic;
    const stepThr = Math.max(0.28, (rotating ? 1.65 : 0.9) * rawSigR);
    if (sceneStatic) {
      st.signedDiv *= 0.3;
      st.divFrames = 0;
      st.crossDiv = Math.max(0, st.crossDiv - 1);
      st.divStartT = now;
    } else if (rStatic <= 0.25 || Math.abs(sErr) > stepThr) {
      if (st.signedDiv !== 0 && Math.sign(sErr) !== Math.sign(st.signedDiv)) {
        st.signedDiv = sErr * 0.25;
        st.divFrames = 1;
        st.divStartT = now;
      } else {
        if (!st.divFrames) st.divStartT = now;
        st.signedDiv += sErr;
        st.divFrames = (st.divFrames || 0) + 1;
      }
      if (!rotating && dTheta > 0.10 && Math.hypot(w.x - ax, w.y - ay) > 0.50) st.crossDiv += 1;
    } else {
      st.signedDiv *= 0.4;
      st.divFrames = Math.max(0, (st.divFrames || 0) - 1);
      if (!st.divFrames) st.divStartT = now;
      st.crossDiv = Math.max(0, st.crossDiv - 1);
    }

    const divDur = now - (st.divStartT || now);
    const minBreakFrames = rotating ? 7 : 5;
    const minBreakMs = rotating ? 850 : 500;
    const movedNow = !sceneStatic && (
      (st.divFrames >= minBreakFrames && divDur >= minBreakMs && Math.abs(st.signedDiv) > Math.max(1.10, (rotating ? 4.2 : 3.0) * rawSigR))
      || (!rotating && st.crossDiv >= 4)
      || (!rotating && st.divFrames >= 4 && divDur >= 450 && Math.hypot(w.x - ax, w.y - ay) > 1.8)
    );
    if (movedNow) st.movingUntil = now + 550;

    if (movedNow || now < st.movingUntil) {
      if (movedNow) {
        st.samples = st.samples.slice(-1);
        st.signedDiv = 0;
        st.divFrames = 0;
        st.divStartT = now;
        st.crossDiv = 0;
      }
      st.samples.push({ cx, cy, ux, uy, r: rawR, sigR: rawSigR, sigT, t: now });
      if (st.samples.length > 6) st.samples.shift();
      st.anchor = { x: w.x, y: w.y, cX: cx, cY: cy };
      return { ...w, sigR: Math.max(0.24, rawSigR), egoMode: 'move' };
    }

    // Do not let fast camera-rotation samples poison the established stationary room anchor (ax, ay)
    if (!rotating || st.samples.length < 3) {
      st.samples.push({ cx, cy, ux, uy, r: rawR, sigR: rawSigR, sigT, t: now });
      while (st.samples.length > 60 || (st.samples.length > 2 && now - st.samples[0].t > this.winMs)) {
        st.samples.shift();
      }
    }

    // Recompute consensus center with clean sample history
    const meanXY = this._worldMean(st.samples);
    const rCons = (meanXY[0] - cx) * ux + (meanXY[1] - cy) * uy;
    const nEff = Math.min(18, st.samples.length);
    const sigCons = Math.max(0.12, (0.72 * rawSigR) / Math.sqrt(nEff));

    // When person is visually glued to static background during camera rotation, lock to room anchor cleanly
    if (sceneStatic && rotating && st.samples.length >= 3) {
      const lx = 0.93 * meanXY[0] + 0.07 * w.x;
      const ly = 0.93 * meanXY[1] + 0.07 * w.y;
      st.anchor.x = meanXY[0];
      st.anchor.y = meanXY[1];
      return { ...w, x: lx, y: ly, dist: Math.hypot(lx - cx, ly - cy), sigR: 0.18, sigT: 0.16, egoMode: 'scene-lock' };
    }

    const tri = (!pureRot && turnRate <= 12) ? this._triangulate(st.samples, cx, cy, ux, uy, rawR) : null;
    let dist = rawR;
    let sigR = rawSigR;
    let egoMode = 'raw';
    const maxAngleRad = (sceneStatic || rotating) ? 0.28 : 0.095;

    if (tri) {
      const wRaw = 1 / (rawSigR * rawSigR);
      const wTri = 1 / (tri.sig * tri.sig);
      dist = (wRaw * rawR + wTri * tri.r) / (wRaw + wTri);
      sigR = Math.max(0.22, Math.sqrt(1 / (wRaw + wTri)));
      egoMode = 'parallax';
      st.anchor.x = 0.7 * st.anchor.x + 0.3 * (cx + ux * dist);
      st.anchor.y = 0.7 * st.anchor.y + 0.3 * (cy + uy * dist);
    } else if (camStep >= 0.08 && dTheta < maxAngleRad && rCons > 0.30) {
      // Forward/backward camera ego-motion: subtract camera step using stationary consensus P_bar
      const sigSta = Math.max(0.12, sigCons + 0.02 * camStep);
      const wRaw = 1 / (rawSigR * rawSigR);
      const wSta = 1 / (sigSta * sigSta);
      dist = (wRaw * rawR + wSta * rCons) / (wRaw + wSta);
      sigR = Math.max(0.22, Math.sqrt(1 / (wRaw + wSta)));
      egoMode = 'ego-lock';
      st.anchor.x = meanXY[0];
      st.anchor.y = meanXY[1];
    } else if (dTheta < maxAngleRad && rCons > 0.30) {
      const wRaw = 1 / (rawSigR * rawSigR);
      const wSta = 1 / (sigCons * sigCons);
      dist = (wRaw * rawR + wSta * rCons) / (wRaw + wSta);
      sigR = Math.max(0.22, Math.sqrt(1 / (wRaw + wSta)));
      st.anchor.x = meanXY[0];
      st.anchor.y = meanXY[1];
      egoMode = 'steady';
    }

    const x = cx + ux * dist;
    const y = cy + uy * dist;
    return { ...w, x, y, dist, sigR: Math.max(0.22, sigR), egoMode };
  };

  return ParallaxTracker;
});
