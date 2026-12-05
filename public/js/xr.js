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
(function () {
  'use strict';
  const G = window.Geom, M = window.Markers;
  const S = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]; // EYE axes <- XR axes  (XR: y up, -z forward)

  class EyeXR {
    static async supported() {
      try { return !!(navigator.xr && await navigator.xr.isSessionSupported('immersive-ar')); } catch (e) { return false; }
    }

    constructor(opts) {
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
      this.img = document.createElement('canvas');
      this.imgCtx = this.img.getContext('2d', { willReadFrequently: true });
    }

    async start() {
      const session = await navigator.xr.requestSession('immersive-ar', {
        requiredFeatures: ['local'], optionalFeatures: ['dom-overlay', 'hit-test', 'camera-access', 'local-floor'],
        domOverlay: { root: this.overlay } });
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
      this.cameraAccess = !!(session.enabledFeatures && session.enabledFeatures.includes('camera-access'));
      this._initBlit();
      session.addEventListener('end', () => { this.session = null; this.onEnd && this.onEnd(); });
      // ARCore re-based its map (tracking was lost and found again): our alignment to the shared map is void
      // unless the browser tells us exactly how the frame moved.
      this.ref.addEventListener('reset', (ev) => this._onReset(ev));
      session.requestAnimationFrame((t, f) => this._frame(t, f));
      return session;
    }
    end() { if (this.session) this.session.end(); }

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

    /** The hub found a small drift: world' = R(dtheta) * world + (dx, dy). Blend it into the alignment. */
    applyCorrection(dtheta, dx, dy) {
      const a = this.align; if (!a) return false;
      const c = Math.cos(dtheta), s = Math.sin(dtheta);
      a.b = [c * a.b[0] - s * a.b[1] + dx, s * a.b[0] + c * a.b[1] + dy, a.b[2]];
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
      this.alignObs = []; this.lastCam = null;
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
      const view = pose.views[0];
      const W = this.canvas.width, H = this.canvas.height;
      // XR camera: rotation cam(cv) <- XR, centre in XR
      const m = view.transform.matrix;
      const Rxv = [[m[0], m[4], m[8]], [m[1], m[5], m[9]], [m[2], m[6], m[10]]]; // XR <- view
      const D0 = [[1, 0, 0], [0, -1, 0], [0, 0, -1]];
      const Rcx = G.mat3Mul(D0, G.mat3T(Rxv));
      const p = view.transform.position, Cx = [p.x, p.y, p.z];
      this.lastCxY = p.y;
      if (this.hitPos && !this.hasLocalFloor && this.hitPos[1] < this.lastCxY - 0.5) this.autoFloor = this.hitPos[1];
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
      // camera image -> compact canvas for detectors (skip GPU readback if detector is still busy)
      if (this.cameraAccess && this.binding && view.camera && t - this.lastImg > 130 && this.canGrabImage()) {
        this.lastImg = t;
        try {
          const tex = this.binding.getCameraImage(view.camera);
          this._blit(tex, view.camera.width, view.camera.height);
          const captured = { cam, K, Rcx, Cx, W, H };
          this.onImage && this.onImage(this.img, captured);
          // marker-based alignment (automatic)
          const L = this.getLayout();
          if (L && L.markers && L.markers.length && !this.markerBusy) this._markerAlign(captured, L);
        } catch (e) { console.warn('camera image', e); }
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, layer.framebuffer);
      this.onFrame(cam, { tracking: !pose.emulatedPosition, emulated: pose.emulatedPosition, hit: this.hitPos, K, aligned: !!this.align, cameraAccess: this.cameraAccess });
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
      const sc = Math.min(1, 480 / Math.max(cw, ch));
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

  window.EyeXR = EyeXR;
})();
