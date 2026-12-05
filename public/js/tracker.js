/*
 * EYE pose tracker — "where is this phone, and where is it looking" in the shared 3D world.
 *
 * Visual-inertial, like phone AR:
 *   - Visual fixes: printed EYE markers with known world poses (6-DoF, every frame they are visible),
 *     or a one-off manual floor calibration (tapping known floor points).
 *   - Inertial: the phone's orientation sensor gives gravity (removes the planar-marker ambiguity) and
 *     rotation between visual fixes (look around freely; position is held until the next fix).
 * (For full markerless SLAM use the WebXR mode in xr.js on ARCore phones.)
 */
(function () {
  'use strict';
  const G = window.Geom, M = window.Markers;

  class PoseTracker {
    constructor(opts = {}) {
      this.fov = opts.fov || 68;
      this.getLayout = opts.getLayout || (() => null);
      this.cam = null;            // last visual fix (world camera)
      this.anchor = null;         // IMU propagation from the last fix
      this.ori = null; this.screenAngle = 0; this.imu = false;
      this.source = null;         // 'markers' | 'manual'
      this.lastFix = 0; this.markerDets = []; this.markerScale = 1; this.markerMs = 0;
      this.busy = false; this.reqId = 0;
      this.work = document.createElement('canvas');
      this.wctx = this.work.getContext('2d', { willReadFrequently: true });
      try { this.worker = new Worker('/js/marker-worker.js'); this.worker.onmessage = (e) => this._onDets(e.data); }
      catch (e) { this.worker = null; }
      this._onOri = (e) => {
        if (e.beta == null) return;
        const raw = { alpha: e.alpha || 0, beta: e.beta, gamma: e.gamma || 0 };
        if (!this.ori) { this.ori = raw; return; }
        const wrap = (d) => ((d + 540) % 360) - 180;
        const da = wrap(raw.alpha - this.ori.alpha), db = wrap(raw.beta - this.ori.beta), dg = wrap(raw.gamma - this.ori.gamma);
        const mx = Math.max(Math.abs(da), Math.abs(db), Math.abs(dg));
        const a = mx < 0.35 ? 0.05 : mx < 1.5 ? 0.22 : 0.7;
        this.ori = { alpha: (this.ori.alpha + a * da + 360) % 360, beta: this.ori.beta + a * db, gamma: wrap(this.ori.gamma + a * dg) };
      };
    }

    /** Ask for motion-sensor permission (iOS needs a user gesture) and start listening. */
    async enableIMU() {
      try {
        if (typeof DeviceOrientationEvent !== 'undefined' && DeviceOrientationEvent.requestPermission) {
          const r = await DeviceOrientationEvent.requestPermission();
          if (r !== 'granted') return false;
        }
      } catch (e) { return false; }
      window.addEventListener('deviceorientation', this._onOri);
      this.imu = true;
      this._updateScreen();
      window.addEventListener('orientationchange', () => this._updateScreen());
      if (screen.orientation) screen.orientation.addEventListener('change', () => this._updateScreen());
      return true;
    }
    disableIMU() { window.removeEventListener('deviceorientation', this._onOri); this.imu = false; this.anchor = null; }
    _updateScreen() {
      this.screenAngle = (screen.orientation && screen.orientation.angle) || window.orientation || 0;
      if (this.cam && this.ori) this.anchor = G.gyroAnchor(this.cam, this.ori, this.screenAngle);
    }

    /** World "up" in camera coordinates, from the accelerometer-backed orientation. */
    up() {
      if (!this.imu || !this.ori) return null;
      const Red = G.deviceRotation(this.ori.alpha, this.ori.beta, this.ori.gamma); // earth <- device
      const upDev = [Red[2][0], Red[2][1], Red[2][2]];
      const D = G.deviceFromCam(this.screenAngle); // device <- cam
      return G.mat3Vec(G.mat3T(D), upDev);
    }

    /** Current best camera estimate. A fixed camera keeps its solved pose: the motion sensor's compass
     *  direction drifts over minutes, which would slowly turn a camera that is not moving at all. */
    current() {
      if (this.fixed && this.cam) return this.cam;
      if (this.anchor && this.ori && this.imu) { try { return this.anchor(this.ori); } catch (e) {} }
      return this.cam;
    }

    /** Fixed cameras: has the phone been bumped or moved since its pose was solved? (gravity direction changed) */
    moved() {
      const up = this.up();
      if (!this.fixed || !this.cam || !up) return false;
      if (!this.upAtFix) { this.upAtFix = up; return false; }
      const d = up[0] * this.upAtFix[0] + up[1] * this.upAtFix[1] + up[2] * this.upAtFix[2];
      return d < Math.cos(6 * Math.PI / 180);
    }

    /** The hub found a small drift: world' = R(dtheta) * world + (dx, dy). */
    applyCorrection(dtheta, dx, dy) {
      const cam = this.cam; if (!cam || this.source === 'markers') return false;
      const c = Math.cos(dtheta), s = Math.sin(dtheta);
      const RzT = [[c, s, 0], [-s, c, 0], [0, 0, 1]];                       // world <- world'
      const C = [c * cam.C[0] - s * cam.C[1] + dx, s * cam.C[0] + c * cam.C[1] + dy, cam.C[2]];
      const next = G.camFromRC(cam.K, G.mat3Mul(cam.R, RzT), C);
      next.fov = cam.fov; next.reprojErr = cam.reprojErr;
      this.cam = next;
      this.anchor = this.ori && this.imu ? G.gyroAnchor(next, this.ori, this.screenAngle) : null;
      return true;
    }

    status() {
      if (!this.cam) return this.hasMarkers() ? 'looking for a marker…' : 'not localized';
      const age = (performance.now() - this.lastFix) / 1000;
      if (this.source === 'markers') return age < 0.5 ? `6DoF via marker #${(this.cam.markerIds || []).join(',')}` : `IMU (marker lost ${age.toFixed(0)}s)`;
      if (this.fixed) return (this.source === 'auto' ? 'auto-calibrated' : this.source === 'reloc' ? 'placed from survey map' : 'calibrated') + ' · fixed';
      if (this.source === 'reloc') return this.imu ? 'placed from survey map + IMU' : 'placed from survey map';
      if (this.source === 'auto') return this.imu ? 'auto-calibrated + IMU' : 'auto-calibrated';
      return this.imu ? 'manual calib + IMU' : 'manual calib';
    }

    /** With two or more markers in view, measure the real lens angle instead of trusting the default guess. */
    _learnFov(L, p) {
      const now = performance.now();
      if (this.markerDets.length < 2 || now - (this.fovT || 0) < 2000) return;
      this.fovT = now;
      const est = M.estimateFov(this.markerDets, L.markers, p.W, p.H, { up: this.up() });
      if (!est) return;
      const h = this.fovHist || (this.fovHist = []);
      h.push(est.fov); if (h.length > 7) h.shift();
      if (h.length < 3) return;
      const sorted = h.slice().sort((a, b) => a - b), med = sorted[sorted.length >> 1];
      if (sorted[sorted.length - 1] - sorted[0] > 5 || Math.abs(med - this.fov) < 2) return;   // not settled, or already right
      this.fov = med; this.fovKnown = true;
      this.onFov && this.onFov(med);
    }

    hasMarkers() { const L = this.getLayout(); return !!(L && L.markers && L.markers.length); }

    /** Manual floor calibration result. */
    setManual(cam) {
      this.cam = cam; this.source = cam ? 'manual' : null; this.lastFix = performance.now(); this.upAtFix = this.up();
      this.anchor = cam && this.ori ? G.gyroAnchor(cam, this.ori, this.screenAngle) : null;
    }

    /** Feed a video frame; marker detection runs in a worker. */
    feed(video, maxW = 960) {
      if (!this.worker || this.busy || !this.hasMarkers()) return;
      const W = video.videoWidth || video.width, H = video.videoHeight || video.height;
      if (!W) return;
      const s = Math.min(1, maxW / W), w = Math.round(W * s), h = Math.round(H * s);
      if (this.work.width !== w || this.work.height !== h) { this.work.width = w; this.work.height = h; }
      this.wctx.drawImage(video, 0, 0, w, h);
      const img = this.wctx.getImageData(0, 0, w, h);
      this.busy = true;
      this.pending = { id: ++this.reqId, W, H, s, ori: this.ori && { ...this.ori }, t: performance.now() };
      this.worker.postMessage({ id: this.reqId, width: w, height: h, buf: img.data.buffer }, [img.data.buffer]);
      setTimeout(() => { if (this.pending && this.pending.id === this.reqId && performance.now() - this.pending.t > 1500) this.busy = false; }, 1600);
    }

    _onDets({ id, dets, ms }) {
      this.busy = false; this.markerMs = ms;
      const p = this.pending; if (!p || p.id !== id) return;
      this.markerScale = 1 / p.s;
      this.markerDets = dets.map(d => ({ ...d, corners: d.corners.map(c => [c[0] / p.s, c[1] / p.s]) }));
      this.markerDetsT = performance.now();
      if (!this.markerDets.length) return;
      const L = this.getLayout();
      this._learnFov(L, p);
      const pred = this.current();
      const sol = M.solve(this.markerDets, L.markers, p.W, p.H, this.fov, {
        up: this.up(), Rprior: pred && this.source === 'markers' && performance.now() - this.lastFix < 3000 ? pred.R : null,
        priorWeight: 150, Cprior: pred ? pred.C : null });
      if (!sol) return;
      let cam = sol.cam;
      // light temporal smoothing of position (reject nothing: markers are the ground truth)
      if (this.cam && this.source === 'markers' && performance.now() - this.lastFix < 500) {
        const prev = this.cam.C, jump = Math.hypot(cam.C[0] - prev[0], cam.C[1] - prev[1], cam.C[2] - prev[2]);
        if (jump < 0.5) { const a = 0.6; cam = G.camFromRC(cam.K, cam.R, cam.C.map((v, i) => a * v + (1 - a) * prev[i])); cam.fov = this.fov; cam.markerIds = sol.ids; cam.reprojErr = sol.rms; }
      }
      this.cam = cam; this.source = 'markers'; this.lastFix = performance.now(); this.upAtFix = this.up();
      this.anchor = this.ori && this.imu ? G.gyroAnchor(cam, p.ori || this.ori, this.screenAngle) : null;
    }
  }

  window.PoseTracker = PoseTracker;
})();
