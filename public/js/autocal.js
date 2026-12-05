/*
 * EYE walk-around auto-calibration — cameras find their real-world pose from a person walking through them.
 *
 * Per camera (on the phone):
 *   - tilt/roll from gravity (motion sensor)  -> a local, level, metric frame with the camera at (0, 0, h)
 *   - height h from people of known height:  the estimated person height scales linearly with h,
 *     so h = H_person / median(height estimated with h = 1)
 *   - the walker's foot positions in that local frame, timestamped with the hub clock
 * At the hub: time-matched tracks from two cameras -> 2D rigid transform (RANSAC + Kabsch). All cameras are
 * chained to the chosen origin camera, which becomes the world's anchor (origin under it, x along its view).
 */
(function () {
  'use strict';
  const G = window.Geom;

  /** Level local camera: R from the gravity direction (world up expressed in camera coords), centre (0,0,h). */
  function localCam(K, upCam, h) {
    const u = upCam.map(v => v / G.norm(upCam));
    let f = [0, 0, 1];
    f = [f[0] - u[0] * u[2], f[1] - u[1] * u[2], f[2] - u[2] * u[2]];
    const n = G.norm(f);
    if (n < 0.05) return null; // looking straight up/down: yaw undefined, use the camera's 'down' axis instead
    const X = f.map(v => v / n), Z = u, Y = G.cross(Z, X);
    const R = [[X[0], Y[0], Z[0]], [X[1], Y[1], Z[1]], [X[2], Y[2], Z[2]]]; // cam <- local (columns = local axes in cam)
    return G.camFromRC(K, R, [0, 0, h]);
  }

  function median(a) { const s = a.slice().sort((x, y) => x - y); return s.length ? s[s.length >> 1] : NaN; }

  class AutoCal {
    constructor(opts) {
      this.client = opts.client;
      this.onResult = opts.onResult || (() => {});
      this.active = false; this.personH = 1.7;
      this.ratios = []; this.h = null; this.buf = []; this.n = 0; this.result = null; this.lastSend = 0; this.steep = 0;
      this.client.on('autocal', (m) => this._cmd(m));
      this.client.on('autocal-result', (m) => { this.result = m; this.active = false; this.onResult(m, this); });
    }
    _cmd(m) {
      if (m.action === 'start') { this.active = true; this.personH = m.personH || 1.7; this.ratios = []; this.buf = []; this.n = 0; this.h = null; this.result = null; this.steep = 0; }
      if (m.action === 'stop') this.active = false;
    }
    status() {
      if (this.active) return `auto-cal: collecting · ${this.n} steps${this.h ? ` · height ${this.h.toFixed(2)} m` : ''}`;
      if (this.result) return `auto-calibrated (±${(this.result.err * 100).toFixed(0)} cm)`;
      return null;
    }

    /**
     * Feed one detector frame. dets in camera pixel coords (with kp/foot), K intrinsics, upCam gravity in cam coords,
     * tServer = capture time in hub clock (ms).
     */
    process(dets, K, upCam, tServer) {
      if (!this.active || !upCam) return;
      const cam1 = localCam(K, upCam, 1);
      if (!cam1) return;
      const people = dets.filter(d => d.cls === 'person');
      // height ratio from fully visible upright people
      for (const d of people) {
        const [, by, , bh] = d.bbox;
        const kp = d.kp;
        const full = kp ? (kp[0][2] > 0.4 && (kp[15][2] > 0.4 || kp[16][2] > 0.4)) : (by > K.H * 0.01 && by + bh < K.H * 0.985);
        if (!full) continue;
        const w = G.bboxToWorld(cam1, d.bbox, d.foot);
        if (w && w.h > 0.2 && w.h < 8 && !w.steep) { this.ratios.push(w.h); if (this.ratios.length > 80) this.ratios.shift(); }
      }
      if (this.ratios.length >= 5) this.h = this.personH / median(this.ratios);
      // footsteps of everyone in view. Each person carries this camera's own track id (k) so the hub can
      // match people between cameras; without ids (on-device detector) only single-person frames are safe.
      const usable = people.every(d => d.tid != null) ? people.slice(0, 4) : (people.length === 1 ? people : []);
      for (const d of usable) {
        // midZ 0 keeps positions scale-invariant (they scale exactly with the unknown height)
        const w = G.bboxToWorld(cam1, d.bbox, d.foot, { midZ: 0 });
        if (w && isFinite(w.x) && Math.hypot(w.x, w.y) < 40) { this.buf.push({ t: Math.round(tServer), x: +w.x.toFixed(4), y: +w.y.toFixed(4), k: d.tid || 0 }); this.n++; if (w.steep) this.steep++; }
      }
      const now = performance.now();
      if (now - this.lastSend > 400 && (this.buf.length || this.h)) {
        this.lastSend = now;
        this.client.send({ type: 'autocal-samples', h: this.h, steep: this.steep > this.n / 2, items: this.buf.splice(0) });
      }
    }

    /** AR-mode phones: already metric & level (XR space) -> push the walker's local position directly (h = 1). */
    pushLocal(people, tServer, tids) {
      if (!this.active) return;
      this.h = 1;
      const ok = tids && tids.length === people.length && tids.every(t => t != null);
      (ok ? people.slice(0, 4) : people.length === 1 ? people : []).forEach((p, i) => {
        if (p) { this.buf.push({ t: Math.round(tServer), x: +p[0].toFixed(4), y: +p[1].toFixed(4), k: ok ? tids[i] : 0 }); this.n++; }
      });
      const now = performance.now();
      if (now - this.lastSend > 400) { this.lastSend = now; this.client.send({ type: 'autocal-samples', h: 1, fixedScale: true, items: this.buf.splice(0) }); }
    }

    /** Convert a hub result into a world camera (fixed camera). */
    worldCam(K, upCam, res) {
      const loc = localCam(K, upCam, res.h);
      if (!loc) return null;
      const c = Math.cos(res.theta), s = Math.sin(res.theta);
      const Rz = [[c, -s, 0], [s, c, 0], [0, 0, 1]];
      const R = G.mat3Mul(loc.R, G.mat3T(Rz)); // cam <- world
      const C = [res.tx, res.ty, res.h];        // local (0,0,h) -> world
      const cam = G.camFromRC(K, R, C);
      cam.reprojErr = res.err; cam.fov = 2 * Math.atan((K.W / 2) / K.f) * 180 / Math.PI;
      return cam;
    }
  }

  window.AutoCal = AutoCal;
  window.AutoCal.localCam = localCam;
})();
