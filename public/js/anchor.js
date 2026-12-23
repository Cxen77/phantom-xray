/*
 * EYE alignment: where does this phone's private AR map sit in the shared world?
 *
 * ARCore tracks a phone very well relative to where it was a moment ago (about 1 cm per metre walked), but in its own
 * private frame. Gravity levels that frame, so only a turn about the vertical axis and a shift are unknown:
 *      world = Rz(theta) * q + b          q = phone position in its AR frame, EYE axes (z up)
 *
 * AlignSolver  finds (theta, b) from absolute sightings (printed markers, survey map). It solves all recent sightings
 *              together instead of averaging them. Two sightings a few metres apart fix the direction far better than
 *              any single one, because a 3 cm position error over 3 m is only 0.6 degrees. Old sightings fade with the
 *              distance walked since (that is what makes ARCore drift), not with time.
 * FloorFinder  finds the real floor height from horizontal surfaces. Chrome's "local-floor" is NOT measured: it is a
 *              fixed 1.2 m below wherever the phone was when AR started.
 * MotionGuard  passes ARCore's motion through untouched, except when it is physically impossible (tracking runaway).
 *
 * Works in the browser (window.EyeAnchor) and in node (tests).
 */
(function (root) {
  'use strict';
  const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));
  const DEG = Math.PI / 180;

  class AlignSolver {
    constructor(opts = {}) {
      this.max = opts.max || 60;
      this.driftPos = opts.driftPos || 0.012;          // metres of drift per metre walked
      this.driftYaw = opts.driftYaw || 0.12 * DEG;     // radians of drift per metre walked
      this.reset();
    }
    reset() { this.obs = []; this.walked = 0; this._prev = null; this.sol = null; this.rejects = []; }

    /** Feed the raw AR position every frame: measures how far the phone has moved (drift grows with it). */
    move(q) {
      if (this._prev) {
        const d = Math.hypot(q[0] - this._prev[0], q[1] - this._prev[1], q[2] - this._prev[2]);
        if (d < 0.02) return;                          // hand tremor is not walking
        if (d < 1) this.walked += d;
      }
      this._prev = q.slice();
    }

    /**
     * One absolute sighting: at AR position q the phone was really at world position P, and the AR frame is turned by
     * theta. sp / st: how uncertain that is (metres / radians). Returns the new solution, or null if it was held back.
     * whole: this sighting already contains all earlier ones of its kind (the hub solved the last pictures together), so it takes their place.
     */
    add({ q, P, theta, sp = 0.05, st = 2 * DEG, src = 'marker', t = 0, whole = false }) {
      const o = { q: q.slice(), P: P.slice(), theta, sp, st, src, t, w: this.walked };
      if (whole) {
        const rest = this.obs.filter(a => a.src !== src);
        if (!rest.length) { o.n = 1; this.obs = [o]; this.rejects = []; return this._solve(); }
        if (rest.length < this.obs.length) { this.obs = rest; this._solve(); }        // is it in line with the other kinds (markers)?
      }
      if (this.sol) {
        const e = this.errorAt(o), tol = this._sigma();
        const bad = e.pos > 0.12 + 3.5 * Math.hypot(sp, tol.pos) || Math.abs(e.yaw) > 4 * DEG + 3.5 * Math.hypot(st, tol.yaw);
        if (bad) {                                     // one odd sighting is a mistake, several that agree are the truth
          this.rejects = this.rejects.filter(r => this.walked - r.w < 6 && this._agree(r, o));
          this.rejects.push(o);
          if (this.rejects.length < 4) return null;
          this.obs = this.rejects; this.rejects = [];
          return this._solve();
        }
        this.rejects = [];
      }
      // keep sightings spread out: a new one from the same spot replaces the old one unless the old one was better
      const near = this.obs.findIndex(a => a.src === src && this.walked - a.w < 0.6 && Math.hypot(a.q[0] - q[0], a.q[1] - q[1], a.q[2] - q[2]) < 0.10 && Math.abs(wrap(a.theta - theta)) < 12 * DEG && a.n < 12);
      if (near >= 0) {                                 // merge: averages out the noise of repeated looks from one spot
        const a = this.obs[near], n = a.n + 1, k = 1 / n;
        const dq = a.q.map((v, i) => v + k * (q[i] - v)), dP = a.P.map((v, i) => v + k * (P[i] - v));
        Object.assign(a, { q: dq, P: dP, theta: wrap(a.theta + k * wrap(theta - a.theta)), sp: Math.min(a.sp, sp), st: Math.min(a.st, st), n, w: this.walked, t });
      } else {
        o.n = 1; this.obs.push(o);
        if (this.obs.length > this.max) this.obs.shift();
      }
      return this._solve();
    }

    _agree(a, b) {   // do two sightings imply the same alignment?
      const c = Math.cos(b.theta), s = Math.sin(b.theta), dx = a.q[0] - b.q[0], dy = a.q[1] - b.q[1];
      const px = b.P[0] + c * dx - s * dy, py = b.P[1] + s * dx + c * dy;
      const lever = Math.hypot(dx, dy);
      return Math.hypot(px - a.P[0], py - a.P[1]) < 0.25 + 0.15 * lever && Math.abs(wrap(a.theta - b.theta)) < 10 * DEG;
    }
    _weights(o) {
      const d = Math.max(0, this.walked - o.w), rep = 1 / Math.sqrt(Math.min(4, o.n || 1));   // repeated looks share the same bias
      return { p: 1 / ((o.sp * rep) ** 2 + (this.driftPos * d) ** 2), y: 1 / ((o.st * rep) ** 2 + (this.driftYaw * d) ** 2) };
    }

    _solve() {
      if (!this.obs.length) return null;
      const W = this.obs.map(o => this._weights(o));
      let th = this.sol ? this.sol.theta : this.obs[this.obs.length - 1].theta, b = [0, 0, 0], H = null;
      const rob = this.obs.map(() => 1);
      for (let it = 0; it < 12; it++) {
        // best shift for this turn, then one Gauss-Newton step on turn + shift together
        let sw = 0; const mq = [0, 0], mP = [0, 0];
        this.obs.forEach((o, i) => { const w = W[i].p * rob[i]; sw += w; for (let k = 0; k < 2; k++) { mq[k] += w * o.q[k]; mP[k] += w * o.P[k]; } });
        for (let k = 0; k < 2; k++) { mq[k] /= sw; mP[k] /= sw; }
        const c = Math.cos(th), s = Math.sin(th);
        let g = 0, h = 0;
        this.obs.forEach((o, i) => {
          const w = W[i].p * rob[i], x = o.q[0] - mq[0], y = o.q[1] - mq[1];
          const rx = c * x - s * y - (o.P[0] - mP[0]), ry = s * x + c * y - (o.P[1] - mP[1]);
          const jx = -s * x - c * y, jy = c * x - s * y;
          g += w * (jx * rx + jy * ry); h += w * (jx * jx + jy * jy);
          const wy = W[i].y * rob[i]; g += wy * wrap(th - o.theta); h += wy;
        });
        const d = -g / h; th = wrap(th + d); H = { h, sw };
        const c2 = Math.cos(th), s2 = Math.sin(th);
        b = [mP[0] - (c2 * mq[0] - s2 * mq[1]), mP[1] - (s2 * mq[0] + c2 * mq[1]), 0];
        this.obs.forEach((o, i) => {                   // Cauchy: a sighting that disagrees with the rest loses its say
          const rx = c2 * o.q[0] - s2 * o.q[1] + b[0] - o.P[0], ry = s2 * o.q[0] + c2 * o.q[1] + b[1] - o.P[1];
          rob[i] = 1 / (1 + (rx * rx + ry * ry) * W[i].p / 6);
        });
        if (Math.abs(d) < 1e-7 && it > 3) break;
      }
      let sz = 0, wz = 0, se = 0, sr = 0;
      this.obs.forEach((o, i) => { const w = W[i].p * rob[i]; sz += w * (o.P[2] - o.q[2]); wz += w; });
      b[2] = sz / wz;
      this.sol = { theta: th, b, n: this.obs.length, w: this.walked, sYaw: Math.sqrt(1 / H.h), sPos: Math.sqrt(1 / H.sw), err: 0 };
      this.obs.forEach((o, i) => { const e = this.errorAt(o); se += W[i].p * rob[i] * e.pos * e.pos; sr += W[i].p * rob[i]; });
      this.sol.err = Math.sqrt(se / sr);
      return this.sol;
    }

    /** How uncertain is the current solution, including drift since the last sighting? */
    _sigma() {
      const d = this.sol ? this.walked - this.sol.w : 0;
      return { pos: Math.hypot(this.sol ? this.sol.sPos : 1, this.driftPos * d), yaw: Math.hypot(this.sol ? this.sol.sYaw : 1, this.driftYaw * d) };
    }
    /** Disagreement between a sighting and the current solution, at the phone's own position. */
    errorAt(o) {
      const { theta, b } = this.sol, c = Math.cos(theta), s = Math.sin(theta);
      return { pos: Math.hypot(c * o.q[0] - s * o.q[1] + b[0] - o.P[0], s * o.q[0] + c * o.q[1] + b[1] - o.P[1], o.q[2] + b[2] - o.P[2]), yaw: wrap(theta - o.theta) };
    }
    quality() { const s = this._sigma(); return this.sol ? { cm: s.pos * 100, deg: s.yaw / DEG, n: this.sol.n, since: this.walked - this.sol.w } : null; }
  }

  /** Floor height (AR frame, y up) from horizontal surfaces: the lowest well-supported level under the phone. */
  class FloorFinder {
    constructor() { this.bins = new Map(); this.level = null; this.locked = false; }
    /** y: height of a horizontal surface; phoneY: phone height; support: 1 per hit, more for a large plane. */
    add(y, phoneY, support = 1) {
      const below = phoneY - y;
      if (!(below > 0.35 && below < 2.4)) return this.level;
      const k = Math.round(y / 0.05), e = this.bins.get(k) || { w: 0, sum: 0 };
      if (e.w < 400) { e.w += support; e.sum += support * y; }
      this.bins.set(k, e);
      const at = (i) => this.bins.get(i) || { w: 0, sum: 0 };
      let best = null;
      for (const i of [...this.bins.keys()].sort((a, b) => a - b)) {          // lowest first: tables and beds are above the floor
        const w = at(i - 1).w + at(i).w + at(i + 1).w;
        if (w >= 12) {
          let j = i; if (at(i + 1).w > at(i).w) j = i + 1;                    // centre on the fullest of the neighbouring bins
          const W = at(j - 1).w + at(j).w + at(j + 1).w;
          best = { y: (at(j - 1).sum + at(j).sum + at(j + 1).sum) / W, w: W }; break;
        }
      }
      if (best) {
        // settled floors stay put; only a clearly lower surface (we had locked on to a table) moves it
        if (!this.locked || best.y < this.level - 0.12) this.level = best.y;
        if (best.w >= 40) this.locked = true;
      }
      return this.level;
    }
  }

  /**
   * Passes ARCore's motion through unchanged. Two exceptions, both based on evidence:
   *   - motion no person can make (runaway over a blank wall): hold the last good position until it settles;
   *   - drift the server has measured in the images (`remove`): subtract exactly that vector.
   */
  class MotionGuard {
    constructor() { this.bias = [0, 0, 0]; this.prev = null; this.hold = null; this.fixes = 0; this.lost = false; this.out = null; }
    reset() { this.prev = null; this.hold = null; this.bias = [0, 0, 0]; this.out = null; }
    remove(v) { for (let i = 0; i < 3; i++) this.bias[i] += v[i]; this.fixes++; }
    /** raw: ARCore position; t: ms; emulated: ARCore says the position is a guess; imu: {active, lin} m/s^2. */
    step(raw, t, emulated, imu) {
      const C = raw.map((v, i) => v - this.bias[i]);
      if (!this.prev) { this.prev = { raw: raw.slice(), t }; this.out = C; return C.slice(); }
      const dt = Math.max(0.004, (t - this.prev.t) / 1000);
      const step = Math.hypot(raw[0] - this.prev.raw[0], raw[1] - this.prev.raw[1], raw[2] - this.prev.raw[2]);
      const speed = step / dt;
      this.prev = { raw: raw.slice(), t };
      // nobody glides: moving faster than a slow walk always shakes the phone
      const limit = imu && imu.active && imu.lin < 0.3 ? 1.6 : 3.2;
      const wild = emulated || (speed > limit && step > 0.05);
      if (wild) {
        if (!this.hold) { this.hold = { t0: t, calm: 0 }; if (!emulated) this.fixes++; }
        this.hold.calm = 0;
      } else if (this.hold) {
        this.hold.calm += dt;
        if (this.hold.calm > 0.35) {
          // Settled. If ARCore came back near where we left it, it has found its own map again: trust it.
          const far = Math.hypot(C[0] - this.out[0], C[1] - this.out[1], C[2] - this.out[2]);
          const could = 0.4 + 1.6 * (t - this.hold.t0) / 1000;
          if (far > could) { for (let i = 0; i < 3; i++) this.bias[i] += C[i] - this.out[i]; this.lost = true; }
          this.hold = null;
          this.out = raw.map((v, i) => v - this.bias[i]);
          return this.out.slice();
        }
      }
      if (!this.hold) this.out = C;
      return this.out.slice();
    }
  }

  const api = { AlignSolver, FloorFinder, MotionGuard, wrap };
  if (typeof module === 'object' && module.exports) module.exports = api; else root.EyeAnchor = api;
})(typeof self !== 'undefined' ? self : this);
