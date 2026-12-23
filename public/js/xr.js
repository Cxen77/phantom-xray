/*
 * EYE WebXR mode (Android Chrome + ARCore): markerless 6-DoF SLAM tracking.
 *
 * ARCore tracks the phone in its own "XR space". We align XR space to the shared EYE world once:
 *   - automatically, the moment a printed EYE marker is seen (needs the 'camera-access' feature), or
 *   - by aiming the centre reticle at >= 2 floor calibration points and tapping "Mark".
 * After that the phone knows where it is at every frame, even when walking around and no marker is visible.
 *
 * Frames from the AR camera are copied to a small canvas for the person detector + marker detector.
 */
(function (root) {
  'use strict';
  const G = (typeof window !== 'undefined' && window.Geom) || require('./geom.js');
  const M = (typeof window !== 'undefined' && window.Markers) || null;
  const S = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]; // EYE axes <- XR axes  (XR: y up, -z forward)

  class EyeXR {
    static async supported() {
      try { return !!(navigator.xr && await navigator.xr.isSessionSupported('immersive-ar')); } catch (e) { return false; }
    }

    constructor(opts = {}) {
      this.overlay = opts.overlay;       // DOM overlay root element
      this.canvas = opts.canvas;         // 2D HUD canvas inside the overlay
      this.onFrame = opts.onFrame;       // (cam|null, info) per XR frame
      this.onImage = opts.onImage;       // (canvas, camAtCapture) ~6-8 Hz when camera access is available
      this.canGrabImage = opts.canGrabImage || (() => true);
      this.getLayout = opts.getLayout;
      this.align = null;                 // {theta, b:[x,y,z], mirror}
      this.alignObs = [];                // marker-derived alignment observations
      this.marks = {};                   // floor point name -> XR position
      this.hitPos = null;
      this.lastImg = 0; this.lastCap = null; this.lastCam = null; this.lastCamT = 0;
      this.hasDepth = false; this.hasPlanes = false; this.hasAnchors = false;
      this.turnRate = 0; this._lastFrameT = 0;
      this._vioBias = [0, 0, 0]; this._rawPrev = null; this._holdUntil = 0;
      this._imuLinEma = 0.5; this._imuGyroEma = 0; this._lastImuT = 0; this._gravPrev = null;
      this._bgStatic = false; this._bgStaticT = 0; this._pureRot = false; this._pureRotT = 0; this.vioFixes = 0;
      this.img = typeof document !== 'undefined' ? document.createElement('canvas') : null;
      this.imgCtx = this.img ? this.img.getContext('2d', { willReadFrequently: true }) : null;
    }

    setBgStatic(flag, now = (typeof performance !== 'undefined' ? performance.now() : Date.now())) {
      this._bgStatic = !!flag;
      this._bgStaticT = flag ? now : 0;
    }

    setVisionMotion(opts = {}, now = (typeof performance !== 'undefined' ? performance.now() : Date.now())) {
      if ('bgStatic' in opts) this.setBgStatic(opts.bgStatic, now);
      if ('pureRot' in opts) {
        this._pureRot = !!opts.pureRot;
        this._pureRotT = opts.pureRot ? now : 0;
      }
    }

    _bindImu() {
      if (typeof window === 'undefined' || this._onMotion) return;
      this._onMotion = (ev) => {
        const now = (typeof performance !== 'undefined' ? performance.now() : Date.now());
        this._lastImuT = now;
        const a = ev.acceleration;
        let lin = NaN;
        if (a && isFinite(a.x) && isFinite(a.y) && isFinite(a.z)) {
          lin = Math.hypot(a.x, a.y, a.z);
        } else if (ev.accelerationIncludingGravity && isFinite(ev.accelerationIncludingGravity.x)) {
          const g = ev.accelerationIncludingGravity;
          if (this._gravPrev) lin = Math.hypot(g.x - this._gravPrev[0], g.y - this._gravPrev[1], g.z - this._gravPrev[2]) * 1.4;
          this._gravPrev = [g.x, g.y, g.z];
        }
        if (isFinite(lin)) this._imuLinEma = 0.72 * this._imuLinEma + 0.28 * lin;
        const r = ev.rotationRate;
        if (r && isFinite(r.alpha)) {
          const gr = Math.hypot(r.alpha || 0, r.beta || 0, r.gamma || 0);
          this._imuGyroEma = 0.70 * this._imuGyroEma + 0.30 * gr;
        }
      };
      window.addEventListener('devicemotion', this._onMotion);
    }

    _unbindImu() {
      if (typeof window !== 'undefined' && this._onMotion) {
        window.removeEventListener('devicemotion', this._onMotion);
        this._onMotion = null;
      }
    }

    _imuStill(now) {
      return this._lastImuT > 0 && (now - this._lastImuT) < 600 && this._imuLinEma < 0.28 && this._imuGyroEma < 7.0;
    }

    _imuWalk(now) {
      return this._lastImuT > 0 && (now - this._lastImuT) < 600 && this._imuLinEma > 0.60;
    }

    async start() {
      const baseOpts = {
        requiredFeatures: ['local'],
        optionalFeatures: ['dom-overlay', 'hit-test', 'camera-access', 'local-floor'],
        domOverlay: { root: this.overlay },
      };
      let session = null;
      const tiers = [
        { ...baseOpts, optionalFeatures: [...baseOpts.optionalFeatures, 'depth-sensing', 'plane-detection', 'anchors'],
          depthSensing: { usagePreference: ['cpu-optimized'], dataFormatPreference: ['luminance-alpha', 'float32'] } },
        { ...baseOpts, optionalFeatures: [...baseOpts.optionalFeatures, 'depth-sensing'],
          depthSensing: { usagePreference: ['cpu-optimized'], dataFormatPreference: ['luminance-alpha', 'float32'] } },
        baseOpts,
      ];
      for (const opt of tiers) {
        try { session = await navigator.xr.requestSession('immersive-ar', opt); break; } catch (e) {}
      }
      if (!session) throw new Error('immersive-ar session unavailable');
      this.session = session;
      const glc = document.createElement('canvas');
      const gl = this.gl = glc.getContext('webgl2', { xrCompatible: true, alpha: true }) || glc.getContext('webgl', { xrCompatible: true, alpha: true });
      await gl.makeXRCompatible?.();
      session.updateRenderState({ baseLayer: new XRWebGLLayer(session, gl) });
      this.binding = (typeof XRWebGLBinding !== 'undefined') ? new XRWebGLBinding(session, gl) : null;
      this.ref = await session.requestReferenceSpace('local-floor').then(r => { this.hasLocalFloor = true; return r; })
        .catch(() => { this.hasLocalFloor = false; return session.requestReferenceSpace('local'); });
      this.lastCxY = 0; this.autoFloor = null;
      try { this.viewer = await session.requestReferenceSpace('viewer'); this.hitSrc = await session.requestHitTestSource({ space: this.viewer }); } catch (e) { this.hitSrc = null; }
      const en = session.enabledFeatures || [];
      this.cameraAccess = !!en.includes('camera-access');
      this.hasDepth = !!en.includes('depth-sensing');
      this.hasPlanes = !!en.includes('plane-detection');
      this.hasAnchors = !!en.includes('anchors');
      this._roomAnchor = null; this._anchorWait = false;
      this._bindImu();
      this._initBlit();
      session.addEventListener('end', () => { this._unbindImu(); this.session = null; this.onEnd && this.onEnd(); });
      // ARCore re-based its map (tracking was lost and found again): our alignment to the shared map is void
      // unless the browser tells us exactly how the frame moved.
      this.ref.addEventListener('reset', (ev) => this._onReset(ev));
      session.requestAnimationFrame((t, f) => this._frame(t, f));
      return session;
    }
    end() { this._unbindImu(); if (this.session) this.session.end(); }

    /** Estimated Z offset mapping XR Y to floor = 0. Trust local-floor first; fall back to floor hit-test or hand height. */
    floorOffset() {
      if (this.hasLocalFloor) return 0;
      if (this.autoFloor != null) return -this.autoFloor;
      return -(this.lastCxY - 1.25);
    }

    /** Build a level, metric camera in local XR space (floor = 0) for auto-calibration before alignment. */
    localCam(cap) {
      const b = [0, 0, this.floorOffset()];
      const R = G.mat3Mul(cap.Rcx, G.mat3T(S));
      const q = G.mat3Vec(S, cap.Cx);
      return G.camFromRC(cap.K, R, [q[0] + b[0], q[1] + b[1], q[2] + b[2]]);
    }

    /** This device's position in its own level, metric frame (before alignment): [x, y, z]. */
    localPos() {
      const cap = this.lastCap; if (!cap) return null;
      const q = G.mat3Vec(S, cap.Cx);
      return [q[0], q[1], q[2] + this.floorOffset()];
    }

    /** The hub / OnlineAnchor found a drift: world' = R(dtheta) * world + (dx, dy, dz). Blend it into alignment. */
    applyCorrection(dtheta, dx, dy, dz = 0) {
      const a = this.align; if (!a) return false;
      const c = Math.cos(dtheta), s = Math.sin(dtheta);
      a.b = [c * a.b[0] - s * a.b[1] + dx, s * a.b[0] + c * a.b[1] + dy, a.b[2] + (dz || 0)];
      a.theta += dtheta;
      this.alignObs = [];           // older marker sightings were in the uncorrected frame
      this.corrections = (this.corrections || 0) + 1;
      return true;
    }

    _onReset(ev) {
      const t = ev && ev.transform;
      if (this.align && t && t.matrix) {
        // new XR coordinates p' relate to old ones by p_old = M * p'. Keep world = A(p_old) valid: fold M's
        // turn about the vertical axis and its shift into the alignment.
        const m = t.matrix, yaw = Math.atan2(m[8], m[0]);
        const o = G.mat3Vec(S, [m[12], m[13], m[14]]);
        const a = this.align, c = Math.cos(a.theta), s = Math.sin(a.theta);
        a.b = [a.b[0] + c * o[0] - s * o[1], a.b[1] + s * o[0] + c * o[1], a.b[2] + o[2]];
        a.theta += yaw;
      } else if (this.align && this.alignSource !== 'auto-origin') {
        this.align = null; this.alignSource = null;     // unknown jump: re-align (marker / mutual sighting) rather than be wrong
      }
      this.alignObs = []; this.lastCam = null; this._stab = null; this._vioBias = [0, 0, 0]; this._rawPrev = null;
      this.onReset && this.onReset(!!this.align);
    }

    /** Anchor this first AR phone as (0, 0) on the shared 3D map until a marker/manual/auto alignment overrides it. */
    setAutoOrigin() {
      if (this.align && this.alignSource !== 'auto-origin') return false;
      this.align = { theta: 0, b: [0, 0, this.floorOffset()], mirror: false, err: 0 };
      this.alignSource = 'auto-origin';
      return true;
    }

    /** Instant cross-wall sync: align this phone with a calibrated peer when held right beside it facing the same way. */
    syncFromPeer(peerPose) {
      const cap = this.lastCap;
      if (!cap || !peerPose || !peerPose.C || peerPose.yaw == null) return false;
      const loc = this.localCam(cap);
      const theta = peerPose.yaw - loc.yaw;
      const c = Math.cos(theta), s = Math.sin(theta);
      const q = G.mat3Vec(S, cap.Cx);
      const b = [
        peerPose.C[0] - (c * q[0] - s * q[1]),
        peerPose.C[1] - (s * q[0] + c * q[1]),
        peerPose.C[2] - q[2]
      ];
      this.align = { theta, b, mirror: false, err: 0.15 };
      this.alignSource = 'peer-sync';
      return true;
    }

    // ---------------------------------------------------------------- alignment XR -> world
    toWorld(p) { // XR point -> world
      const a = this.align, q = G.mat3Vec(S, p);
      const x = a.mirror ? q[0] : q[0], y = a.mirror ? -q[1] : q[1];
      const c = Math.cos(a.theta), s = Math.sin(a.theta);
      return [c * x - s * y + a.b[0], s * x + c * y + a.b[1], q[2] + a.b[2]];
    }
    worldRot() { // world <- XR rotation (3x3)
      const a = this.align, c = Math.cos(a.theta), s = Math.sin(a.theta);
      const Rz = [[c, -s, 0], [s, c, 0], [0, 0, 1]];
      const F = a.mirror ? [[1, 0, 0], [0, -1, 0], [0, 0, 1]] : [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
      return G.mat3Mul(Rz, G.mat3Mul(F, S));
    }

    /** Mark the floor point `name` at the reticle (centre-screen hit test). */
    mark(name) {
      if (!this.hitPos) return false;
      this.marks[name] = this.hitPos.slice();
      this._solveMarks();
      return true;
    }
    _solveMarks() {
      const L = this.getLayout(); if (!L) return;
      const pairs = L.points.filter(p => this.marks[p.name]).map(p => ({ a: G.mat3Vec(S, this.marks[p.name]), b: [p.x, p.y] }));
      if (pairs.length < 2) return;
      let best = null;
      for (const mirror of [false, true]) {
        const A = pairs.map(p => [p.a[0], mirror ? -p.a[1] : p.a[1]]), B = pairs.map(p => p.b);
        const ma = [A.reduce((s, p) => s + p[0], 0) / A.length, A.reduce((s, p) => s + p[1], 0) / A.length];
        const mb = [B.reduce((s, p) => s + p[0], 0) / B.length, B.reduce((s, p) => s + p[1], 0) / B.length];
        let sxx = 0, sxy = 0, syx = 0, syy = 0;
        A.forEach((p, i) => { const ax = p[0] - ma[0], ay = p[1] - ma[1], bx = B[i][0] - mb[0], by = B[i][1] - mb[1]; sxx += ax * bx; sxy += ax * by; syx += ay * bx; syy += ay * by; });
        const theta = Math.atan2(sxy - syx, sxx + syy), c = Math.cos(theta), s = Math.sin(theta);
        const b = [mb[0] - (c * ma[0] - s * ma[1]), mb[1] - (s * ma[0] + c * ma[1])];
        let err = 0; A.forEach((p, i) => { err += Math.hypot(c * p[0] - s * p[1] + b[0] - B[i][0], s * p[0] + c * p[1] + b[1] - B[i][1]); });
        if (pairs.length < 3 && mirror) continue; // can't tell handedness from 2 points; assume proper
        const floor = -pairs.reduce((s, p) => s + p.a[2], 0) / pairs.length;
        if (!best || err < best.err) best = { theta, b: [b[0], b[1], floor], mirror, err: err / pairs.length };
      }
      if (best) { this.align = best; this.alignSource = 'floor points'; }
    }
    /** Alignment from a world pose found some other way (survey map): R cam<-world, C world, XR pose at the same instant. */
    alignFromWorld(R, C, Rcx, Cx, source) {
      if (this.alignSource !== source) this.alignObs = [];
      this._alignFromMarker({ R, C }, Rcx, Cx);
      this.alignSource = source;
    }
    /** Alignment from a marker fix: camWorld (EYE camera) seen at the same instant as XR camera (Rcx, Cx). */
    _alignFromMarker(camWorld, Rcx, Cx) {
      // world <- XR = Rcw^T * Rcx ; constrain to a rotation about Z after the fixed axis swap S
      const A = G.mat3Mul(G.mat3T(G.orthonormal(camWorld.R)), Rcx);
      const Mz = G.mat3Mul(A, G.mat3T(S));
      const theta = Math.atan2(Mz[1][0] - Mz[0][1], Mz[0][0] + Mz[1][1]);
      const c = Math.cos(theta), s = Math.sin(theta);
      const q = G.mat3Vec(S, Cx);
      const b = [camWorld.C[0] - (c * q[0] - s * q[1]), camWorld.C[1] - (s * q[0] + c * q[1]), camWorld.C[2] - q[2]];
      this.alignObs.push({ theta, b });
      if (this.alignObs.length > 30) this.alignObs.shift();
      // robust average
      const n = this.alignObs.length;
      const st = this.alignObs.reduce((a, o) => [a[0] + Math.cos(o.theta), a[1] + Math.sin(o.theta)], [0, 0]);
      const mb = [0, 1, 2].map(i => this.alignObs.reduce((a, o) => a + o.b[i], 0) / n);
      this.align = { theta: Math.atan2(st[1], st[0]), b: mb, mirror: false, err: 0 };
      this.alignSource = 'marker';
    }

    // ---------------------------------------------------------------- per frame
    _frame(t, frame) {
      const session = frame.session;
      session.requestAnimationFrame((t2, f2) => this._frame(t2, f2));
      const gl = this.gl, layer = session.renderState.baseLayer;
      gl.bindFramebuffer(gl.FRAMEBUFFER, layer.framebuffer);
      gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
      const pose = frame.getViewerPose(this.ref);
      if (!pose) {
        const held = (this.align && this.lastCam) ? this.lastCam : null;
        this.onFrame(held, { tracking: false, recovering: !!held, aligned: !!this.align, cameraAccess: this.cameraAccess });
        return;
      }
      if (this.hitSrc) { const h = frame.getHitTestResults(this.hitSrc); this.hitPos = h.length ? (() => { const p = h[0].getPose(this.ref).transform.position; return [p.x, p.y, p.z]; })() : null; }
      // Use ARCore horizontal detectedPlanes to lock room floor height even over low-texture floors
      if (!this.hasLocalFloor && this.hasPlanes && frame.detectedPlanes) {
        for (const pl of frame.detectedPlanes) {
          if (pl.orientation !== 'horizontal') continue;
          const pp = frame.getPose(pl.planeSpace, this.ref);
          if (!pp) continue;
          const dFloor = (this.lastCxY || 1.2) - pp.transform.position.y;
          if (dFloor >= 0.65 && dFloor <= 2.2) {
            this.autoFloor = this.autoFloor == null ? pp.transform.position.y : this.autoFloor + 0.08 * (pp.transform.position.y - this.autoFloor);
          }
        }
      }
      // Plant one persistent spatial anchor near the user's starting viewpoint so ARCore keeps local geometry anchored
      if (this.hasAnchors && !this._roomAnchor && !this._anchorWait && !pose.emulatedPosition && frame.createAnchor && typeof XRRigidTransform !== 'undefined') {
        this._anchorWait = true;
        const p0 = pose.views[0].transform.position;
        this._anchorOrigin = [p0.x, p0.y, p0.z];
        frame.createAnchor(new XRRigidTransform({ x: p0.x, y: p0.y, z: p0.z }), this.ref)
          .then(a => { this._roomAnchor = a; })
          .catch(() => {})
          .finally(() => { this._anchorWait = false; });
      }
      const view = pose.views[0];
      const W = this.canvas.width, H = this.canvas.height;
      // XR camera: rotation cam(cv) <- XR, centre in XR (with ZUPT + RD-VIO rotation-drift + GPS-denied runaway guards)
      const m = view.transform.matrix;
      const Rxv = [[m[0], m[4], m[8]], [m[1], m[5], m[9]], [m[2], m[6], m[10]]]; // XR <- view
      const D0 = [[1, 0, 0], [0, -1, 0], [0, 0, -1]];
      let Rcx = G.mat3Mul(D0, G.mat3T(Rxv));
      const p = view.transform.position;
      let Cx = [p.x, p.y, p.z];
      // If ARCore shifted its origin silently relative to our persistent physical anchor, subtract that shift cleanly
      if (this._roomAnchor && this._anchorOrigin) {
        try {
          const ap = frame.getPose(this._roomAnchor.anchorSpace, this.ref);
          if (ap && !ap.emulatedPosition) {
            const q = ap.transform.position;
            const dx = q.x - this._anchorOrigin[0], dy = q.y - this._anchorOrigin[1], dz = q.z - this._anchorOrigin[2];
            if (Math.hypot(dx, dy, dz) < 5.0) { Cx[0] -= dx; Cx[1] -= dy; Cx[2] -= dz; }
          }
        } catch (e) {}
      }
      const st = this._stabilize(Rcx, Cx, t, !!pose.emulatedPosition);
      Rcx = st.R; Cx = st.C;
      this.lastCxY = Cx[1];
      if (this.hitPos && !this.hasLocalFloor) {
        const dFloor = this.lastCxY - this.hitPos[1];
        if (dFloor >= 0.65 && dFloor <= 2.2) {
          this.autoFloor = this.autoFloor == null ? this.hitPos[1] : this.autoFloor + 0.05 * (this.hitPos[1] - this.autoFloor);
        }
      }
      if (this.alignSource === 'auto-origin' && this.align) this.align.b[2] = this.floorOffset();
      const P = view.projectionMatrix;
      const K = { f: P[0] * W / 2, fy: P[5] * H / 2, cx: (1 - P[8]) * W / 2, cy: (1 + P[9]) * H / 2, W, H };
      this.lastCap = { K, Rcx, Cx, W, H };
      let cam = null;
      if (this.align) {
        const Rwx = this.worldRot();
        const R = G.mat3Mul(Rcx, G.mat3T(Rwx)); // cam <- world  (Rwx is orthogonal, possibly improper)
        cam = G.camFromRC(K, R, this.toWorld(Cx));
        cam.fov = 2 * Math.atan(Math.max(W / K.f, H / K.fy) / 2) * 180 / Math.PI;
        cam.reprojErr = this.align.err || 0;
        this.lastCam = cam; this.lastCamT = t;
      }
      const vioHealthy = !pose.emulatedPosition && t > this._holdUntil;
      // camera image -> compact canvas for detectors (paused when VIO lost tracking or recovering from a spike)
      if (vioHealthy && this.cameraAccess && this.binding && view.camera && t - this.lastImg > 130 && this.canGrabImage()) {
        this.lastImg = t;
        try {
          const tex = this.binding.getCameraImage(view.camera);
          this._blit(tex, view.camera.width, view.camera.height);
          const depth = this._sampleDepth(frame, view);
          const captured = { cam, K, Rcx, Cx, W, H, depth, turnRate: this.turnRate };
          this.onImage && this.onImage(this.img, captured);
          // marker-based alignment (automatic)
          const L = this.getLayout();
          if (L && L.markers && L.markers.length && !this.markerBusy) this._markerAlign(captured, L);
        } catch (e) { console.warn('camera image', e); }
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, layer.framebuffer);
      this.onFrame(cam, { tracking: !pose.emulatedPosition, emulated: pose.emulatedPosition, recovering: t <= this._holdUntil, vioFixes: this.vioFixes, hit: this.hitPos, K, aligned: !!this.align, cameraAccess: this.cameraAccess });
    }

    _sampleDepth(frame, view) {
      if (!this.hasDepth || !frame.getDepthInformation) return null;
      try {
        const di = frame.getDepthInformation(view);
        if (!di || !di.getDepthInMeters) return null;
        const gw = 32, gh = 24, data = new Float32Array(gw * gh);
        for (let j = 0; j < gh; j++) {
          const vy = (j + 0.5) / gh;
          for (let i = 0; i < gw; i++) {
            const vx = (i + 0.5) / gw;
            const d = di.getDepthInMeters(vx, vy);
            data[j * gw + i] = (isFinite(d) && d > 0.2 && d < 20) ? d : 0;
          }
        }
        return { gw, gh, data };
      } catch (e) { return null; }
    }

    /** Hardware depth in metres at normalized image coords [0..1, 0..1], sampling a small patch median-low to ignore background. */
    static sampleDepthBox(depth, u0, v0, u1, v1) {
      if (!depth || !depth.data) return null;
      const { gw, gh, data } = depth;
      const c0 = Math.max(0, Math.floor(u0 * gw)), c1 = Math.min(gw - 1, Math.floor(u1 * gw));
      const r0 = Math.max(0, Math.floor(v0 * gh)), r1 = Math.min(gh - 1, Math.floor(v1 * gh));
      const vals = [];
      for (let r = r0; r <= r1; r++) for (let c = c0; c <= c1; c++) {
        const v = data[r * gw + c];
        if (v > 0.35 && v < 14) vals.push(v);
      }
      if (vals.length < 2) return null;
      vals.sort((a, b) => a - b);
      return vals[Math.floor(vals.length * 0.35)]; // 35th percentile rejects far wall behind shoulders/torso
    }

    _stabilize(R, rawC, t, emulated = false) {
      const dt = Math.max(0.008, Math.min(0.25, (t - (this._lastFrameT || t)) / 1000 || 0.033));
      this._lastFrameT = t;
      if (!this._stab) {
        this._stab = { R: R.map(r => r.slice()), C: rawC.slice() };
        this._rawPrev = rawC.slice();
        this._vioBias = [0, 0, 0];
        this.turnRate = 0;
        return { R: this._stab.R, C: this._stab.C.slice() };
      }
      const s = this._stab;
      const dDot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
      const rCos = Math.max(-1, Math.min(1, Math.min(dDot(R[0], s.R[0]), dDot(R[2], s.R[2]))));
      const degStep = Math.acos(rCos) * 180 / Math.PI;
      const instTurn = degStep / dt;
      this.turnRate = 0.7 * this.turnRate + 0.3 * instTurn;

      const dRaw = [rawC[0] - this._rawPrev[0], rawC[1] - this._rawPrev[1], rawC[2] - this._rawPrev[2]];
      this._rawPrev = rawC.slice();
      const C = [rawC[0] - this._vioBias[0], rawC[1] - this._vioBias[1], rawC[2] - this._vioBias[2]];
      const dc = Math.hypot(C[0] - s.C[0], C[1] - s.C[1], C[2] - s.C[2]);
      const speed = dc / dt;
      const imuActive = this._lastImuT > 0 && (t - this._lastImuT) < 900;
      const imuWalk = this._imuWalk(t);
      const maxSpeed = imuWalk ? 2.8 : 1.75;
      const bgStill = this._bgStatic && (t - this._bgStaticT) < 650 && !imuWalk;
      const visionRot = this._pureRot && (t - this._pureRotT) < 900 && !imuWalk;
      const zuptStill = this._imuStill(t) || bgStill;
      const notWalking = (imuActive && !imuWalk) || bgStill || visionRot;
      // RD-VIO + Pirchheim homography guard: during pure rotation without walking steps, absorb spurious translation at ANY speed
      const rotDrift = (this.turnRate > 8 || instTurn > 10) && notWalking;

      if (emulated) {
        // 3-DoF fallback during blank-wall loss: freeze translation completely into bias
        for (let i = 0; i < 3; i++) this._vioBias[i] += dRaw[i];
      } else if (dc > 0.35 || speed > maxSpeed) {
        // Featureless VIO runaway or teleport recovery jump: subtract jump into bias cleanly
        for (let i = 0; i < 3; i++) this._vioBias[i] += dRaw[i];
        this._holdUntil = t + 280;
        this.vioFixes += 1;
      } else if (visionRot && dc > 0.002) {
        // Server background optical flow verified H = K * R_rel * K^-1 (~0 translation) -> freeze drift
        this._vioBias[0] += dRaw[0] * 0.97;
        this._vioBias[1] += dRaw[1] * 0.99;
        this._vioBias[2] += dRaw[2] * 0.97;
        if (speed > 0.08) this.vioFixes += 1;
      } else if (rotDrift && dc > 0.002) {
        // Absorb 96% horizontal + 98% vertical translation induced by IMU lever-arm during pure rotation (no slow-drift gap)
        this._vioBias[0] += dRaw[0] * 0.96;
        this._vioBias[1] += dRaw[1] * 0.98;
        this._vioBias[2] += dRaw[2] * 0.96;
        if (speed > 0.12) this.vioFixes += 1;
      } else if (zuptStill && dc < 0.14) {
        // Zero-Velocity Update (ZUPT): IMU/visual flow says phone is still -> cancel blank-wall creep
        for (let i = 0; i < 3; i++) this._vioBias[i] += dRaw[i] * 0.95;
      } else {
        // Even without rotation flag, do not let height sink/climb while not walking; damp slow turn creep without IMU steps
        if (!imuWalk && Math.abs(dRaw[1]) > 0.002) this._vioBias[1] += dRaw[1] * 0.95;
        if ((this.turnRate > 10 || imuActive) && !imuWalk && speed < 0.28 && dc > 0.002) {
          this._vioBias[0] += dRaw[0] * 0.85;
          this._vioBias[2] += dRaw[2] * 0.85;
        }
      }

      const adjC = [rawC[0] - this._vioBias[0], rawC[1] - this._vioBias[1], rawC[2] - this._vioBias[2]];
      const adjDc = Math.hypot(adjC[0] - s.C[0], adjC[1] - s.C[1], adjC[2] - s.C[2]);
      const ap = adjDc < 0.015 ? 0.02 : adjDc < 0.04 ? 0.10 : Math.min(0.85, adjDc / 0.07);
      // Never lag behind real camera turns: only damp sub-0.5 deg micro-tremor
      const ar = rCos > 0.99996 ? 0.14 : rCos > 0.9997 ? 0.65 : 0.95;
      for (let i = 0; i < 3; i++) s.C[i] += ap * (adjC[i] - s.C[i]);
      const Rmix = [0, 1, 2].map(i => [0, 1, 2].map(j => s.R[i][j] + ar * (R[i][j] - s.R[i][j])));
      s.R = G.orthonormal(Rmix);
      return { R: s.R, C: s.C.slice() };
    }

    _markerAlign(cap, L) {
      const dets = M.detect(this.imgCtx.getImageData(0, 0, this.img.width, this.img.height));
      if (!dets.length) return;
      // detections are in image px; express in overlay px (same frustum, different size)
      const sx = cap.W / this.img.width, sy = cap.H / this.img.height;
      const d2 = dets.map(d => ({ ...d, corners: d.corners.map(c => [c[0] * sx, c[1] * sy]) }));
      const K = cap.K;
      // gravity in camera coords is known exactly from ARCore: XR up (0,1,0) -> cam
      const up = G.mat3Vec(cap.Rcx, [0, 1, 0]);
      const fov = 2 * Math.atan((K.W / 2) / K.f) * 180 / Math.PI;
      const sol = M.solve(d2, L.markers, cap.W, cap.H, fov, { up, upWeight: 800 });
      if (sol && sol.rms < 3) this._alignFromMarker(sol.cam, cap.Rcx, cap.Cx);
    }

    // ---------------------------------------------------------------- GPU blit of the camera texture
    _initBlit() {
      const gl = this.gl;
      const vs = 'attribute vec2 p; varying vec2 uv; void main(){ uv = p * 0.5 + 0.5; gl_Position = vec4(p, 0.0, 1.0); }';
      const fs = 'precision mediump float; varying vec2 uv; uniform sampler2D t; void main(){ gl_FragColor = texture2D(t, uv); }';
      const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; };
      const prog = gl.createProgram();
      gl.attachShader(prog, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, fs)); gl.linkProgram(prog);
      this.prog = prog;
      this.vbo = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
      this.fbo = gl.createFramebuffer(); this.rtex = gl.createTexture(); this.rw = 0; this.rh = 0;
    }
    _blit(tex, cw, ch) {
      const gl = this.gl;
      const sc = Math.min(1, 640 / Math.max(cw, ch));
      const w = Math.max(16, Math.round(cw * sc)), h = Math.max(16, Math.round(ch * sc));
      if (this.rw !== w || this.rh !== h) {
        gl.bindTexture(gl.TEXTURE_2D, this.rtex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.rtex, 0);
        this.rw = w; this.rh = h; this.px = new Uint8Array(w * h * 4);
        this.img.width = w; this.img.height = h; this.imgData = this.imgCtx.createImageData(w, h);
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
      gl.viewport(0, 0, w, h);
      gl.useProgram(this.prog);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.uniform1i(gl.getUniformLocation(this.prog, 't'), 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
      const loc = gl.getAttribLocation(this.prog, 'p');
      gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, this.px);
      // GL rows are bottom-up -> flip
      const out = this.imgData.data, row = w * 4;
      for (let y = 0; y < h; y++) out.set(this.px.subarray((h - 1 - y) * row, (h - y) * row), y * row);
      this.imgCtx.putImageData(this.imgData, 0, 0);
    }
  }

  if (typeof module === 'object' && module.exports) module.exports = EyeXR;
  else root.EyeXR = EyeXR;
})(typeof self !== 'undefined' ? self : this);
