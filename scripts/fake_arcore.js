// Stand-in for WebXR + ARCore, injected into the real phone page by scripts/e2e.js. It plays a recording with known camera
// poses: real pictures, true motion, plus the drift a real ARCore has. After every frame it compares where the page says the
// phone is with the truth. FAKE = { url, seq, K, yaw, shift, driftPos, driftYaw, dir, passes } is set before this runs.
(() => {
  'use strict';
  const F = window.FAKE, D = [1, -1, -1];
  // XR axes (x, up, back) <- map axes (x, y, up):  xr = (x, z, -y)
  const toXr = (p) => [p[0], p[2], -p[1]];
  const st = window.fakeState = { i: 0, frames: 0, done: false, walked: 0, log: [], ready: false, hold: false };
  let rows = null, K = null;
  const pics = new Map();
  const load = (i) => { if (i >= 0 && i < rows.length && !pics.has(i)) pics.set(i, fetch(F.url + rows[i].f).then(r => r.blob()).then(b => createImageBitmap(b, { imageOrientation: 'flipY' })).then(b => { pics.set(i, b); return b; })); };
  const begin = fetch(F.url + 'poses.json').then(r => r.json()).then(j => { rows = j.seq[F.seq]; K = j.K; for (let i = 0; i < 12; i++) load(i); st.ready = true; });

  const order = (n) => { const p = Math.floor(n / rows.length), k = n % rows.length; return p % 2 ? rows.length - 1 - k : k; };      // there and back again
  let dYaw = F.yaw, off = F.shift.slice(), prev = null, cur = null;
  const m4 = (R, p) => new Float32Array([R[0][0], R[1][0], R[2][0], 0, R[0][1], R[1][1], R[2][1], 0, R[0][2], R[1][2], R[2][2], 0, p[0], p[1], p[2], 1]);
  function step() {
    const r = rows[st.i], C = toXr(r.C);
    if (prev) {
      const d = Math.hypot(C[0] - prev[0], C[1] - prev[1], C[2] - prev[2]); st.walked += d;
      // drift: turn about where the phone is now, and a slow creep in one direction
      const a = F.driftYaw * d, c0 = Math.cos(dYaw), s0 = Math.sin(dYaw), c1 = Math.cos(dYaw + a), s1 = Math.sin(dYaw + a);
      off[0] += (c0 - c1) * C[0] + (s0 - s1) * C[2] + F.driftPos * d * F.dir[0]; off[2] += (s1 - s0) * C[0] + (c0 - c1) * C[2] + F.driftPos * d * F.dir[2]; off[1] += F.driftPos * d * F.dir[1];
      dYaw += a;
    }
    prev = C;
    const c = Math.cos(dYaw), s = Math.sin(dYaw), turn = (v) => [c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2]];
    const pos = turn(C).map((v, k) => v + off[k]);
    // columns: view axes (x right, y up, z back) in XR space.  rows of R are the picture axes (x right, y down, z forward) in map axes
    const cols = [0, 1, 2].map(k => turn(toXr(r.R[k].map(v => v * D[k]))));
    cur = { pos, M: m4([0, 1, 2].map(q => [cols[0][q], cols[1][q], cols[2][q]]), pos), floor: off[1], bmp: pics.get(st.i), truth: r };
  }

  const cbs = new Map(); let nextId = 1;
  const session = Object.assign(new EventTarget(), {
    renderState: {}, enabledFeatures: ['camera-access', 'dom-overlay', 'hit-test', 'local-floor'],
    updateRenderState(s) { Object.assign(this.renderState, s); },
    requestReferenceSpace: async () => new EventTarget(), requestHitTestSource: async () => ({}),
    requestAnimationFrame(cb) { cbs.set(nextId, cb); return nextId++; }, end: async () => {},
  });
  const frame = {
    session,
    getViewerPose() {
      const view = { camera: { width: 640, height: 480 }, transform: { matrix: cur.M, position: { x: cur.pos[0], y: cur.pos[1], z: cur.pos[2] } },
        projectionMatrix: [2 * K[0] / 640, 0, 0, 0, 0, 2 * K[1] / 480, 0, 0, 1 - 2 * K[2] / 640, 2 * K[3] / 480 - 1, -1, -1, 0, 0, -0.02, 0] };
      return { views: [view], transform: view.transform, emulatedPosition: false };
    },
    getHitTestResults() {   // now and then the phone finds the floor
      if (st.frames % 5) return [];
      const p = { x: cur.pos[0] + 0.5, y: cur.floor, z: cur.pos[2] }, m = m4([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [p.x, p.y, p.z]);
      return [{ getPose: () => ({ transform: { matrix: m, position: p } }) }];
    },
  };
  Object.defineProperty(navigator, 'xr', { configurable: true, value: { isSessionSupported: async () => true, requestSession: async () => { await begin; run(); return session; } } });
  window.XRWebGLLayer = class { constructor() { this.framebuffer = null; } };
  let tex = null;
  window.XRWebGLBinding = class {
    constructor(s, gl) { this.gl = gl; }
    getCameraImage() {
      const gl = this.gl;
      if (!tex) { tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex); for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v); }
      gl.bindTexture(gl.TEXTURE_2D, tex);   // already flipped when loaded: camera textures start at the bottom
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, cur.bmp);
      return tex;
    }
  };
  for (const c of [window.WebGLRenderingContext, window.WebGL2RenderingContext]) if (c) c.prototype.makeXRCompatible = async () => {};

  const dirErr = (R, T) => { let t = 0; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) t += R[i][j] * T[i][j]; return Math.acos(Math.max(-1, Math.min(1, (t - 1) / 2))) * 180 / Math.PI; };
  let first = null;
  function compare() {
    if (typeof xr === 'undefined' || !xr || !xr.align || !xrCam) return;
    const T = cur.truth, e = [0, 1, 2].map(k => xrCam.C[k] - T.C[k]);
    if (!first && xr.solver.sol) first = { a: { ...xr.align, b: xr.align.b.slice() }, w: st.walked };
    let once = null;
    if (first) {   // the same phone, had it been placed once and then left to its own tracking
      const keep = xr._now; xr._now = first.a; const p = xr.toWorld(cur.pos); xr._now = keep; once = Math.hypot(...p.map((v, k) => v - T.C[k]));
    }
    st.log.push({ w: +st.walked.toFixed(2), cm: 100 * Math.hypot(...e), deg: dirErr(xrCam.R, T.R), once: once == null ? null : 100 * once, src: xr.alignSource, q: xr.quality() ? xr.quality().cm : null });
  }
  function run() {
    let n = 0; const t0 = performance.now();
    const tick = () => {
      if (!st.hold) {
        if (n >= rows.length * F.passes) { st.done = true; return; }
        st.i = order(n); const bmp = pics.get(st.i);
        for (let k = 1; k < 14; k++) load(order(Math.min(n + k, rows.length * F.passes - 1)));
        if (!bmp || bmp instanceof Promise) { load(st.i); return setTimeout(tick, 5); }
        step(); n++;
        for (const [k, b] of pics) if (!(b instanceof Promise) && Math.abs(k - st.i) > 20) { b.close(); pics.delete(k); }
      }
      st.frames++;
      const list = [...cbs.values()]; cbs.clear();
      for (const cb of list) try { cb(performance.now(), frame); } catch (e) { (st.errors = st.errors || []).push(String(e && e.stack || e)); }
      compare();
      setTimeout(tick, Math.max(1, t0 + (st.frames + 1) * 1000 / 30 - performance.now()));
    };
    setTimeout(tick, 50);
  }
})();
