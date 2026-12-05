/* EYE client: WebSocket link to the hub + WebRTC video sharing between peers.
 *
 * - Clock: hub clock offset from the ping with the SHORTEST round trip in the last 30 pings
 *   (the least delayed sample is the most accurate; averaging all of them lets jitter in).
 * - Detection: detect(jpegBlob, opts) sends a binary frame on the same WebSocket and resolves with the
 *   detector's reply. Only one frame is in flight; a newer frame replaces one still waiting to be sent.
 * - World: 'world' messages may omit the camera list or unchanged outlines; they are filled in from the
 *   last ones received. predictedWorld() gives track positions moved forward to "now" and smoothed.
 */
(function () {
  'use strict';

  // One-Euro filter (Casiez et al., CHI 2012): smooths jitter when slow, follows quickly when fast.
  class OneEuro {
    constructor(minCutoff = 1.2, beta = 0.6, dCutoff = 1.0) { this.minCutoff = minCutoff; this.beta = beta; this.dCutoff = dCutoff; this.x = null; this.dx = 0; this.t = 0; }
    static alpha(cutoff, dt) { const tau = 1 / (2 * Math.PI * cutoff); return 1 / (1 + tau / dt); }
    filter(x, t) {
      if (this.x === null) { this.x = x; this.t = t; return x; }
      const dt = Math.max(1e-3, (t - this.t) / 1000); this.t = t;
      const dx = (x - this.x) / dt;
      this.dx += OneEuro.alpha(this.dCutoff, dt) * (dx - this.dx);
      const cutoff = this.minCutoff + this.beta * Math.abs(this.dx);
      this.x += OneEuro.alpha(cutoff, dt) * (x - this.x);
      return this.x;
    }
  }
  const ICE = [{ urls: 'stun:stun.l.google.com:19302' }, { urls: 'stun:stun1.l.google.com:19302' }];

  class EyeClient {
    constructor(opts) {
      this.role = opts.role || 'viewer';
      this.id = opts.id;
      this.name = opts.name || opts.id;
      this.sim = !!opts.sim;
      this.getStream = opts.getStream || (() => null);
      this.handlers = {};
      this.senders = new Map();   // viewerId -> RTCPeerConnection (we send our video)
      this.receivers = new Map(); // camId -> {pc, stream, resolve}
      this.connected = false;
      this.rtt = 0;
      this.layout = null;
      this.world = { tracks: [], cams: [] };
      this.shapes = new Map();      // track id -> last outline/skeleton received
      this.smooth = new Map();      // track id -> {fx, fy, seen}
      this.seq = 0; this.inflight = null; this.queued = null;
      this.clockOffset = 0; // hub clock - local clock (ms)
      this.pings = [];      // recent {rtt, off}
      this._connect();
      setInterval(() => this._ping(), 2000);
    }
    _ping() { this.send({ type: 'ping', t: performance.now(), e: Date.now() }); }
    serverNow() { return Date.now() + (this.clockOffset || 0); }
    on(type, fn) { (this.handlers[type] = this.handlers[type] || []).push(fn); return this; }
    _emit(type, v) { (this.handlers[type] || []).forEach(f => { try { f(v); } catch (e) { console.error(e); } }); }
    send(obj) { if (this.ws && this.ws.readyState === 1) this.ws.send(JSON.stringify(obj)); }

    _connect() {
      const url = (location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws' + (window.eyeToken ? '?k=' + encodeURIComponent(window.eyeToken) : '');
      const ws = this.ws = new WebSocket(url);
      ws.binaryType = 'arraybuffer';
      ws.onopen = () => {
        this.connected = true;
        this.send({ type: 'hello', role: this.role, id: this.id, name: this.name, sim: this.sim });
        for (let i = 0; i < 6; i++) setTimeout(() => this._ping(), 50 + i * 150); // quick clock lock on connect
        this._emit('open');
      };
      ws.onclose = () => {
        this.connected = false; this._emit('close');
        this._failFrames('disconnected');
        if (!this.stopped) setTimeout(() => this._connect(), 1500);
      };
      ws.onerror = () => {};
      ws.onmessage = (ev) => {
        let m; try { m = JSON.parse(ev.data); } catch (e) { return; }
        if (m.type === 'welcome') { this.layout = m.layout; this.sim = m.sim; this._emit('layout', m.layout); this._emit('peers', m.cams); this._emit('config', { sim: m.sim }); }
        else if (m.type === 'config') { this.sim = m.sim; this._emit('config', m); }
        else if (m.type === 'sim-off') { this.stopped = true; this._emit('sim-off'); }
        else if (m.type === 'layout') { this.layout = m.layout; this._emit('layout', m.layout); }
        else if (m.type === 'world') { this._onWorld(m); }
        else if (m.type === 'det-result') { this._onDetResult(m); }
        else if (m.type === 'peers') this._emit('peers', m.cams);
        else if (m.type === 'pong') {
          this.rtt = performance.now() - m.t;
          if (m.e) {
            const off = m.server - (m.e + Date.now()) / 2;
            this.pings.push({ rtt: this.rtt, off }); if (this.pings.length > 30) this.pings.shift();
            const best = this.pings.reduce((a, b) => (b.rtt < a.rtt ? b : a));
            this.clockOffset = best.off; this.clockSamples = this.pings.length;
          }
        }
        else if (m.type === 'signal') this._onSignal(m.from, m.data);
        else if (m.type === 'signal-gone') { this._closeSender(m.id); this._closeReceiver(m.id, true); }
        else this._emit(m.type, m); // autocal, autocal-result, autocal-status, ...
      };
    }

    // ---------------- world updates
    _onWorld(m) {
      m.camsFresh = !!m.cams;               // camera list included in this message (sent ~5 times/s)
      if (!m.cams) m.cams = this.world.cams || [];
      for (const t of m.tracks || []) {
        if (t.shape) this.shapes.set(t.id, t.shape);
        else if (t.sv != null) { const s = this.shapes.get(t.id); if (s && s.v === t.sv) t.shape = s; }
      }
      if (this.shapes.size > 300) { const live = new Set((m.tracks || []).map(t => t.id)); for (const k of this.shapes.keys()) if (!live.has(k)) this.shapes.delete(k); }
      m.rx = this.serverNow();
      this.world = m;
      this._emit('world', m);
    }

    /** Tracks moved forward to the current time with their velocity (max 0.4 s), then One-Euro smoothed. */
    predictedWorld() {
      const w = this.world, now = this.serverNow();
      if (!w || !w.tracks) return w;
      const dt = Math.min(0.4, Math.max(0, (now - (w.t || now)) / 1000));
      const tNow = performance.now();
      const tracks = w.tracks.map(t => {
        let s = this.smooth.get(t.id);
        if (!s) this.smooth.set(t.id, s = { fx: new OneEuro(0.75, 0.12, 1.0), fy: new OneEuro(0.75, 0.12, 1.0) });
        s.seen = tNow;
        const mv = Math.hypot(t.vx || 0, t.vy || 0) >= 0.22;
        const px = (t.coast || !mv) ? t.x : t.x + (t.vx || 0) * dt, py = (t.coast || !mv) ? t.y : t.y + (t.vy || 0) * dt;
        return { ...t, x: s.fx.filter(px, tNow), y: s.fy.filter(py, tNow) };
      });
      for (const [k, s] of this.smooth) if (tNow - s.seen > 3000) this.smooth.delete(k);
      return { ...w, tracks };
    }

    // ---------------- detection frames over the WebSocket
    /** Send one JPEG frame for detection. Resolves with the detector reply (or {dropped:true}). */
    /** Send a picture with a header that is not for detection (survey key image, relocalisation request). */
    async sendImage(header, blob) {
      if (!this.ws || this.ws.readyState !== 1) return false;
      const head = new TextEncoder().encode(JSON.stringify(header));
      const body = new Uint8Array(await blob.arrayBuffer());
      const buf = new Uint8Array(4 + head.length + body.length);
      new DataView(buf.buffer).setUint32(0, head.length, true);
      buf.set(head, 4); buf.set(body, 4 + head.length);
      this.ws.send(buf);
      return true;
    }

    detect(blob, opts = {}) {
      return new Promise((resolve) => {
        const job = { blob, opts, resolve };
        if (this.inflight) { if (this.queued) this.queued.resolve({ dropped: true, ready: true, dets: [] }); this.queued = job; return; }
        this._sendFrame(job);
      });
    }
    async _sendFrame(job) {
      if (!this.ws || this.ws.readyState !== 1) { job.resolve({ ready: false, dets: [], error: 'not connected' }); return; }
      const seq = ++this.seq;
      job.seq = seq; job.sent = performance.now();
      this.inflight = job;
      const payload = { seq, ts: Math.round(this.serverNow()), conf: job.opts.conf, objects: !!job.opts.objects, outline: job.opts.outline !== false };
      if (job.opts.pose) payload.pose = job.opts.pose;
      const head = new TextEncoder().encode(JSON.stringify(payload));
      const body = new Uint8Array(await job.blob.arrayBuffer());
      const buf = new Uint8Array(4 + head.length + body.length);
      new DataView(buf.buffer).setUint32(0, head.length, true);
      buf.set(head, 4); buf.set(body, 4 + head.length);
      if (this.inflight !== job) return;
      this.ws.send(buf);
      job.timer = setTimeout(() => { if (this.inflight === job) { this._finishFrame({ ready: true, dets: [], error: 'timeout' }); } }, 4000);
    }
    _onDetResult(m) {
      const job = this.inflight;
      if (!job || job.seq !== m.seq) return;
      const now = performance.now();
      m.rtt = now - job.sent;
      if (isFinite(m.ts)) m.down = this.serverNow() - m.ts;
      this._finishFrame(m);
    }
    _finishFrame(res) {
      const job = this.inflight; if (!job) return;
      clearTimeout(job.timer);
      this.inflight = null;
      job.resolve(res);
      if (this.queued) { const q = this.queued; this.queued = null; this._sendFrame(q); }
    }
    _failFrames(why) {
      if (this.inflight) this._finishFrame({ ready: false, dets: [], error: why });
      if (this.queued) { this.queued.resolve({ ready: false, dets: [], error: why }); this.queued = null; }
    }

    // ---------------- WebRTC: sending our camera to a viewer
    async _onSignal(from, d) {
      try {
        if (d.kind === 'want') {
          const stream = this.getStream();
          if (!stream) return this.send({ type: 'signal', to: from, data: { kind: 'nostream' } });
          this._closeSender(from);
          const pc = new RTCPeerConnection({ iceServers: ICE });
          this.senders.set(from, pc);
          stream.getVideoTracks().forEach(t => pc.addTrack(t, stream));
          pc.onicecandidate = (e) => e.candidate && this.send({ type: 'signal', to: from, data: { kind: 'ice', dir: 'toViewer', c: e.candidate } });
          pc.onconnectionstatechange = () => { if (['failed', 'closed'].includes(pc.connectionState)) this._closeSender(from); };
          const offer = await pc.createOffer();
          await pc.setLocalDescription(offer);
          this.send({ type: 'signal', to: from, data: { kind: 'offer', sdp: pc.localDescription } });
          this._emit('viewers', this.senders.size);
        } else if (d.kind === 'answer') {
          const pc = this.senders.get(from); if (pc) await pc.setRemoteDescription(d.sdp);
        } else if (d.kind === 'ice') {
          const pc = d.dir === 'toCam' ? this.senders.get(from) : (this.receivers.get(from) || {}).pc;
          if (pc) await pc.addIceCandidate(d.c).catch(() => {});
        } else if (d.kind === 'offer') {
          const r = this.receivers.get(from); if (!r) return;
          const pc = r.pc;
          await pc.setRemoteDescription(d.sdp);
          const ans = await pc.createAnswer();
          await pc.setLocalDescription(ans);
          this.send({ type: 'signal', to: from, data: { kind: 'answer', sdp: pc.localDescription } });
        } else if (d.kind === 'bye') {
          this._closeSender(from);
        } else if (d.kind === 'nostream') {
          const r = this.receivers.get(from); if (r && r.reject) r.reject(new Error('camera has no stream yet'));
          this._closeReceiver(from);
        }
      } catch (e) { console.warn('signal error', e); }
    }
    _closeSender(id) { const pc = this.senders.get(id); if (pc) { try { pc.close(); } catch (e) {} this.senders.delete(id); this._emit('viewers', this.senders.size); } }

    // ---------------- WebRTC: receiving another camera
    watch(camId) {
      const existing = this.receivers.get(camId);
      if (existing && existing.stream) return Promise.resolve(existing.stream);
      if (existing && existing.promise) return existing.promise;
      const pc = new RTCPeerConnection({ iceServers: ICE });
      const r = { pc, stream: null };
      r.promise = new Promise((resolve, reject) => { r.resolve = resolve; r.reject = reject; });
      this.receivers.set(camId, r);
      pc.addTransceiver('video', { direction: 'recvonly' });
      pc.ontrack = (e) => { r.stream = e.streams[0] || new MediaStream([e.track]); r.resolve(r.stream); };
      pc.onicecandidate = (e) => e.candidate && this.send({ type: 'signal', to: camId, data: { kind: 'ice', dir: 'toCam', c: e.candidate } });
      pc.onconnectionstatechange = () => { if (['failed', 'closed'].includes(pc.connectionState)) this._closeReceiver(camId, true); };
      this.send({ type: 'signal', to: camId, data: { kind: 'want' } });
      setTimeout(() => { if (!r.stream) { r.reject(new Error('timeout')); this._closeReceiver(camId); } }, 15000);
      return r.promise;
    }
    unwatch(camId) { this.send({ type: 'signal', to: camId, data: { kind: 'bye' } }); this._closeReceiver(camId); }
    _closeReceiver(id, notify) {
      const r = this.receivers.get(id);
      if (r) { try { r.pc.close(); } catch (e) {} this.receivers.delete(id); if (notify) this._emit('lost', id); }
    }
  }

  function stableId(prefix) {
    const k = 'eye-id-' + prefix;
    let id = null;
    try { id = localStorage.getItem(k); } catch (e) {}
    if (!id) { id = prefix + '-' + Math.random().toString(36).slice(2, 7); try { localStorage.setItem(k, id); } catch (e) {} }
    return id;
  }

  window.EyeClient = EyeClient;
  window.OneEuro = OneEuro;
  window.eyeStableId = stableId;
  // join token: comes in the QR link (?k=...), remembered for reloads. Not needed on the hub computer itself.
  try {
    const k = new URLSearchParams(location.search).get('k');
    if (k) localStorage.setItem('eye-k', k);
    window.eyeToken = k || localStorage.getItem('eye-k') || '';
  } catch (e) { window.eyeToken = ''; }
})();
