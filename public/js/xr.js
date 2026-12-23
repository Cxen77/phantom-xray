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
  const M = (typeof window !== 'undefined' && window.Markers) || (typeof module === 'object' ? require('./markers.js') : null);
  const A = (typeof window !== 'undefined' && window.EyeAnchor) || require('./anchor.js');
  const S = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]; // EYE axes <- XR axes  (XR: y up, -z forward)

  const SCAN_CM = 2;   // typical error of the room scan itself, from one side of the room to the other (measured: scripts/bench_track.py)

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
      this.marks = {};                   // floor point name -> XR position
      this.hitPos = null;
      this.lastImg = 0; this.lastCap = null; this.lastCam = null; this.lastCamT = 0;
      this.hasDepth = false; this.hasPlanes = false; this.hasAnchors = false;
      this.turnRate = 0; this._lastFrameT = 0; this._prevR = null;
      this.guard = new A.MotionGuard(); this.solver = new A.AlignSolver(); this.floor = new A.FloorFinder();
      this.onMarkers = opts.onMarkers;   // (report) where markers are in this phone's own frame, for the hub's marker map
      this.run = Math.random().toString(36).slice(2, 10);   // name of this tracking session, with the epoch: own()
      this.epoch = 1; this.odo = 0; this._odoPrev = null; this._room = null;   // epoch: changes when ARCore re-bases its frame
      this._ramp = null; this.residual = null; this.vioFixes = 0;
      this._imuLinEma = 0.5; this._lastImuT = 0; this._gravPrev = null;
      this.img = typeof document !== 'undefined' ? document.createElement('canvas') : null;
      this.imgCtx = this.img ? this.img.getContext('2d', { willReadFrequently: true }) : null;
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
      };
      window.addEventListener('devicemotion', this._onMotion);
    }

    _unbindImu() {
      if (typeof window !== 'undefined' && this._onMotion) {
        window.removeEventListener('devicemotion', this._onMotion);
        this._onMotion = null;
      }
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
      this.lastCxY = 0;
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

    /** Height of the AR frame above the floor. Measured from real surfaces; until one is found it is Chrome's fixed
     *  1.2 m guess ('local-floor' on ARCore is not a measurement), or hand height. */
    floorOffset() {
      if (this.floor.level != null) return -this.floor.level;
      if (this.hasLocalFloor) return 0;
      return -(this.lastCxY - 1.25);
    }
    get floorKnown() { return this.floor.level != null; }

    /** Build a level, metric camera in local XR space (floor = 0) for auto-calibration before alignment. */
    localCam(cap) {
      const b = [0, 0, this.floorOffset()];
      const R = G.mat3Mul(cap.Rcx, G.mat3T(S));
      const q = G.mat3Vec(S, cap.Cx);
      return G.camFromRC(cap.K, R, [q[0] + b[0], q[1] + b[1], q[2] + b[2]]);
    }

    /** A picture's pose in this phone's own level frame, for the hub: it solves the pictures of one walk together. */
    own(cap) {
      const A = G.mat3Mul(cap.Rcx, G.mat3T(S)), q = G.mat3Vec(S, cap.CxRaw.map((v, i) => v - this.guard.bias[i]));
      return { run: this.run + '-' + cap.epoch, aR: A[0].concat(A[1], A[2]).map(v => +v.toFixed(6)), aC: q.map(v => +v.toFixed(4)) };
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
      if (this.solver.sol) return false;                // markers / survey map fix this phone directly and more exactly
      const c = Math.cos(dtheta), s = Math.sin(dtheta);
      this._setAlign({ ...a, theta: a.theta + dtheta, b: [c * a.b[0] - s * a.b[1] + dx, s * a.b[0] + c * a.b[1] + dy, a.b[2] + (dz || 0)] }, this.alignSource);
      this.corrections = (this.corrections || 0) + 1;
      return true;
    }

    /** Change the alignment. Small changes glide in over 0.4 s so the x-ray figure never jumps. */
    _setAlign(next, source, now = (typeof performance !== 'undefined' ? performance.now() : Date.now())) {
      const cur = this.align && this._alignAt(now);
      const q = this.lastCap ? G.mat3Vec(S, this.lastCap.Cx) : [0, 0, 0];
      this.align = next; this.alignSource = source;
      this._ramp = null;
      if (!cur || cur.mirror !== next.mirror) return;
      const at = (a) => { const c = Math.cos(a.theta), s = Math.sin(a.theta); return [c * q[0] - s * q[1] + a.b[0], s * q[0] + c * q[1] + a.b[1], q[2] + a.b[2]]; };
      const p0 = at(cur), p1 = at(next), move = Math.hypot(p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]);
      if (move < 0.6 && Math.abs(A.wrap(next.theta - cur.theta)) < 0.25) this._ramp = { t0: now, q, p0, th0: cur.theta };
    }
    /** The alignment in force at time `now`: blended at the phone's position, so a turn does not swing it about. */
    _alignAt(now) {
      const a = this.align, r = this._ramp; if (!r) return a;
      const u = (now - r.t0) / 400; if (u >= 1) { this._ramp = null; return a; }
      const k = u <= 0 ? 0 : u * u * (3 - 2 * u), q = r.q;
      const cN = Math.cos(a.theta), sN = Math.sin(a.theta), p1 = [cN * q[0] - sN * q[1] + a.b[0], sN * q[0] + cN * q[1] + a.b[1], q[2] + a.b[2]];
      const th = r.th0 + k * A.wrap(a.theta - r.th0), P = r.p0.map((v, i) => v + k * (p1[i] - v)), c = Math.cos(th), s = Math.sin(th);
      return { ...a, theta: th, b: [P[0] - (c * q[0] - s * q[1]), P[1] - (s * q[0] + c * q[1]), P[2] - q[2]] };
    }

    _onReset(ev) {
      const t = ev && ev.transform;
      if (this.align && t && t.matrix) {
        // new XR coordinates p' relate to old ones by p_old = M * p'. Keep world = A(p_old) valid: fold M's
        // turn about the vertical axis and its shift into the alignment.
        const m = t.matrix, yaw = Math.atan2(m[8], m[0]);
        const o = G.mat3Vec(S, [m[12], m[13], m[14]]);
        const a = this.align, c = Math.cos(a.theta), s = Math.sin(a.theta);
        this._ramp = null;
        a.b = [a.b[0] + c * o[0] - s * o[1], a.b[1] + s * o[0] + c * o[1], a.b[2] + o[2]];
        a.theta += yaw;
      } else if (this.align && this.alignSource !== 'auto-origin') {
        this.align = null; this.alignSource = null;     // unknown jump: re-align (marker / mutual sighting) rather than be wrong
      }
      this.epoch++; this._odoPrev = null; this._room = null;
      this.lastCam = null; this.guard.reset(); this.solver.reset(); this.floor = new A.FloorFinder(); this._roomAnchor = null; this._prevR = null;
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
      this.solver.reset(); this._setAlign({ theta, b, mirror: false, err: 0.15 }, 'peer-sync');
      return true;
    }

    // ---------------------------------------------------------------- alignment XR -> world
    toWorld(p) { // XR point -> world
      const a = this._now || this.align, q = G.mat3Vec(S, p);
      const x = a.mirror ? q[0] : q[0], y = a.mirror ? -q[1] : q[1];
      const c = Math.cos(a.theta), s = Math.sin(a.theta);
      return [c * x - s * y + a.b[0], s * x + c * y + a.b[1], q[2] + a.b[2]];
    }
    worldRot() { // world <- XR rotation (3x3)
      const a = this._now || this.align, c = Math.cos(a.theta), s = Math.sin(a.theta);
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
      if (best) { this.solver.reset(); this._setAlign(best, 'floor points'); }
    }
    /**
     * An absolute sighting: the camera was at world pose (R cam<-world, C) at the instant the AR frame said (Rcx, Cx).
     * sp / st: its uncertainty (metres, radians). Returns true when the alignment was updated.
     */
    alignFromWorld(R, C, Rcx, Cx, source, sp = 0.05, st = 0.02, whole = false) {
      // world <- XR = R^T * Rcx ; gravity is shared, so only the turn about the vertical axis is free
      const Mz = G.mat3Mul(G.mat3Mul(G.mat3T(G.orthonormal(R)), Rcx), G.mat3T(S));
      const theta = Math.atan2(Mz[1][0] - Mz[0][1], Mz[0][0] + Mz[1][1]);
      const obs = { q: G.mat3Vec(S, Cx), P: C, theta, sp: Math.hypot(sp, 0.012), st: Math.hypot(st, whole ? 0 : 0.006), src: source, whole };
      // How wrong were we just before this sighting corrected us? The only honest accuracy figure there is.
      if (this.align && this.solver.sol) {
        const e = this.solver.errorAt(obs), gap = this.solver.walked - this.solver.sol.w;
        this.residual = { cm: e.pos * 100, deg: Math.abs(e.yaw) * 180 / Math.PI, walked: gap, src: source };
        if (gap > 1.5 && this.onResidual) this.onResidual(this.residual);
      }
      const sol = this.solver.add(obs);
      if (!sol) return false;
      this._setAlign({ theta: sol.theta, b: sol.b.slice(), mirror: false, err: sol.sPos }, source);
      return true;
    }

    /** How exactly this phone knows its place, cm: its fit to the map plus the error of the map itself. */
    quality() {
      const q = this.solver.quality(); if (!q) return null;
      const map = this.alignSource === 'map' ? SCAN_CM : this.alignSource === 'marker' ? this._mkCm || 0 : 0;
      return { ...q, cm: Math.hypot(q.cm, map) };
    }

    /** Like alignFromWorld, for a picture taken a moment ago (the answer came back over the network). Void if the AR frame changed since. */
    fixFromCapture(cap, R, C, source, sp, st, whole) {
      if (!cap || cap.epoch !== this.epoch) return false;
      return this.alignFromWorld(R, C, cap.Rcx, cap.CxRaw.map((v, i) => v - this.guard.bias[i]), source, sp, st, whole);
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
      const phoneY = pose.transform.position.y, room = (p) => this._room ? this._room(p) : p;
      this.hitPos = null;
      if (this.hitSrc) {
        const h = frame.getHitTestResults(this.hitSrc)[0], hp = h && h.getPose(this.ref);
        if (hp) {
          const hm = hp.transform.matrix, p = hp.transform.position;
          this.hitPos = this._local(room([p.x, p.y, p.z]));
          if (hm[5] > 0.97 && !pose.emulatedPosition && !this.guard.hold) this.floor.add(this.hitPos[1], this.lastCxY || phoneY);      // the surface faces up: floor or furniture
        }
      }
      if (this.hasPlanes && frame.detectedPlanes && t - (this._planeT || 0) > 250) {
        this._planeT = t;
        for (const pl of frame.detectedPlanes) {
          if (pl.orientation !== 'horizontal') continue;
          const pp = frame.getPose(pl.planeSpace, this.ref); if (!pp) continue;
          const g = pl.polygon || []; let area = 0;
          for (let i = 0; i < g.length; i++) { const u = g[i], v = g[(i + 1) % g.length]; area += u.x * v.z - v.x * u.z; }
          area = Math.abs(area) / 2;
          const o = pp.transform.position;
          if (area > 0.25 && !this.guard.hold) this.floor.add(this._local(room([o.x, o.y, o.z]))[1], this.lastCxY || phoneY, Math.min(8, 4 * area));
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
      // ARCore refines its map as it goes, which moves and turns physical places inside its own frame. Measuring from an
      // anchor fixed to the room keeps our frame tied to the room (turn about the vertical axis + shift).
      if (this._roomAnchor && this._anchorOrigin) {
        try {
          const ap = frame.getPose(this._roomAnchor.anchorSpace, this.ref);
          if (ap && !ap.emulatedPosition) {
            const am = ap.transform.matrix, o = ap.transform.position, a0 = this._anchorOrigin;
            const yaw = Math.atan2(am[8], am[0]);
            if (Math.hypot(o.x - a0[0], o.y - a0[1], o.z - a0[2]) < 5) {
              const c = Math.cos(yaw), s = Math.sin(yaw), Ry = [[c, 0, s], [0, 1, 0], [-s, 0, c]];   // XR <- anchor
              const Rt = G.mat3T(Ry), off = [o.x, o.y, o.z];
              this._room = (p) => G.mat3Vec(Rt, p.map((v, i) => v - off[i])).map((v, i) => v + a0[i]);
              Cx = this._room(Cx);
              Rcx = G.mat3Mul(Rcx, Ry);
            }
          }
        } catch (e) {}
      }
      const CxRaw = Cx.slice();
      Cx = this.guard.step(CxRaw, t, !!pose.emulatedPosition, { active: this._lastImuT > 0 && t - this._lastImuT < 900, lin: this._imuLinEma });
      this.vioFixes = this.guard.fixes;
      if (this.guard.lost) { this.guard.lost = false; this.solver.reset(); this.epoch++; this._odoPrev = null; this.onLost && this.onLost(); }   // resettled somewhere else: needs a fresh fix
      this._turn(Rcx, t);
      this.lastCxY = Cx[1];
      this.solver.move(G.mat3Vec(S, Cx));
      { const o = this._odoPrev, d = o ? Math.hypot(Cx[0] - o[0], Cx[1] - o[1], Cx[2] - o[2]) : 1; if (d >= 0.02) { if (o && d < 1) this.odo += d; this._odoPrev = Cx.slice(); } }
      if (this.alignSource === 'auto-origin' && this.align && Math.abs(this.align.b[2] - this.floorOffset()) > 0.02)
        this._setAlign({ ...this.align, b: [this.align.b[0], this.align.b[1], this.floorOffset()] }, 'auto-origin', t);
      this._now = this.align ? this._alignAt(t) : null;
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
      const vioHealthy = !pose.emulatedPosition && !this.guard.hold;
      // camera image -> compact canvas for detectors (paused when VIO lost tracking or recovering from a spike)
      if (vioHealthy && this.cameraAccess && this.binding && view.camera && t - this.lastImg > 130 && this.canGrabImage()) {
        this.lastImg = t;
        try {
          const tex = this.binding.getCameraImage(view.camera);
          this._blit(tex, view.camera.width, view.camera.height);
          const depth = this._sampleDepth(frame, view);
          const captured = { cam, K, Rcx, Cx, CxRaw, epoch: this.epoch, W, H, depth, turnRate: this.turnRate };
          this.onImage && this.onImage(this.img, captured);
          // marker-based alignment (automatic)
          const L = this.getLayout();
          if (L && t - (this._markT || 0) > 240 && this.turnRate < 60) { this._markT = t; this._markerAlign(captured, L); }
        } catch (e) { console.warn('camera image', e); }
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, layer.framebuffer);
      this.onFrame(cam, { tracking: !pose.emulatedPosition, emulated: pose.emulatedPosition, recovering: !!this.guard.hold, floorKnown: this.floorKnown, quality: this.quality(), vioFixes: this.vioFixes, hit: this.hitPos, K, aligned: !!this.align, cameraAccess: this.cameraAccess });
    }

    _local(p) { return p.map((v, i) => v - this.guard.bias[i]); }   // same drift correction as the phone's own position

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

    /** Drift the server proved from the pictures: motion (AR axes, metres) that ARCore reported but did not happen. */
    removeDrift(v, epoch) {
      if (epoch !== this.epoch || !Array.isArray(v) || v.length !== 3 || !v.every(isFinite) || Math.hypot(...v) > 1.5) return false;
      this.guard.remove(v); this._odoPrev = null;
      return true;
    }

    /** Turning speed, degrees per second (smoothed). */
    _turn(R, t) {
      const dt = Math.max(0.008, Math.min(0.25, (t - (this._lastFrameT || t)) / 1000 || 0.033)); this._lastFrameT = t;
      if (this._prevR) {
        const M3 = G.mat3Mul(R, G.mat3T(this._prevR)), cos = Math.max(-1, Math.min(1, (M3[0][0] + M3[1][1] + M3[2][2] - 1) / 2));
        this.turnRate = 0.7 * this.turnRate + 0.3 * Math.acos(cos) * 180 / Math.PI / dt;
      }
      this._prevR = R.map(r => r.slice());
    }

    /** Printed markers in this frame: known ones fix this phone, unknown ones are placed on the map by it. */
    _markerAlign(cap, L) {
      const dets = M.detect(this.imgCtx.getImageData(0, 0, this.img.width, this.img.height));
      this.markersSeen = dets.map(d => d.id); this.markersT = this._markT;
      if (!dets.length) return;
      // detections are in image px; express in overlay px (same frustum, different size)
      const sx = cap.W / this.img.width, sy = cap.H / this.img.height;
      const d2 = dets.map(d => ({ ...d, corners: d.corners.map(c => [c[0] * sx, c[1] * sy]) }));
      const known = (L.markers || []);
      const up = G.mat3Vec(cap.Rcx, [0, 1, 0]);          // gravity in camera axes, exact from ARCore
      const sol = known.length && M.solve(d2, known, cap.W, cap.H, 60, { K: cap.K, up, upWeight: 800 * sx, pxSigma: 0.5 * sx });
      if (sol && sol.rms < 1.6 * sx && sol.sp < 0.25) {
        const sig = known.filter(k => k.auto && !k.datum && d2.some(d => d.id === +k.id)).map(k => +k.sig || 0);
        this._mkCm = sig.length ? 141 * Math.min(...sig) : 0;       // two directions, metres -> cm
        this.alignFromWorld(sol.cam.R, sol.cam.C, cap.Rcx, cap.Cx, 'marker', sol.sp, sol.st);
      }
      // Report where every marker is in this phone's own frame. The hub joins the reports of all phones into the marker map.
      if (!this.onMarkers) return;
      const Rl = G.mat3Mul(cap.Rcx, G.mat3T(S)), q = G.mat3Vec(S, cap.Cx), lc = G.camFromRC(cap.K, Rl, q), items = [];
      for (const d of d2) {
        const k = known.find(m => +m.id === d.id), size = (k && !k.auto && k.size) || L.markerSize || 0.15, p = M.place(d, lc, size);
        if (p && p.rms < 1.6 * sx && p.dist < 4.5)
          items.push({ id: p.id, d: [p.x - q[0], p.y - q[1], p.z - q[2]].map(v => +v.toFixed(4)), yaw: +p.yaw.toFixed(3), mount: p.mount, size, sp: +(p.sp * 0.5 * sx / 0.5).toFixed(4), st: +(p.st * 0.5 * sx / 0.5).toFixed(4) });
      }
      if (!items.length) return;
      // a phone may define the world only while it is itself the origin, or stands firmly on a map that already exists
      const Q = this.solver.quality(), sure = this.align && !this.align.mirror && this.floorKnown && (this.alignSource === 'auto-origin' || (Q && Q.cm < 8));
      this.onMarkers({ epoch: this.epoch, odo: +this.odo.toFixed(3), q: q.map(v => +v.toFixed(4)), floor: this.floorKnown ? +this.floor.level.toFixed(4) : null,
        align: sure ? { theta: this.align.theta, b: this.align.b.slice() } : null, items });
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
      const sc = Math.min(1, 960 / Math.max(cw, ch));      // markers and map matching need the detail; the person detector gets 640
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
