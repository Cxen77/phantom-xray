/* EYE client: WebSocket link to the hub + WebRTC video sharing between peers. */
(function () {
  'use strict';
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
      this._connect();
      this.clockOffset = 0; // hub clock - local clock (ms)
      setInterval(() => this.send({ type: 'ping', t: performance.now(), e: Date.now() }), 2000);
    }
    serverNow() { return Date.now() + (this.clockOffset || 0); }
    on(type, fn) { (this.handlers[type] = this.handlers[type] || []).push(fn); return this; }
    _emit(type, v) { (this.handlers[type] || []).forEach(f => { try { f(v); } catch (e) { console.error(e); } }); }
    send(obj) { if (this.ws && this.ws.readyState === 1) this.ws.send(JSON.stringify(obj)); }

    _connect() {
      const url = (location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws';
      const ws = this.ws = new WebSocket(url);
      ws.onopen = () => {
        this.connected = true;
        this.send({ type: 'hello', role: this.role, id: this.id, name: this.name, sim: this.sim });
        this._emit('open');
      };
      ws.onclose = () => {
        this.connected = false; this._emit('close');
        if (!this.stopped) setTimeout(() => this._connect(), 1500);
      };
      ws.onerror = () => {};
      ws.onmessage = (ev) => {
        let m; try { m = JSON.parse(ev.data); } catch (e) { return; }
        if (m.type === 'welcome') { this.layout = m.layout; this.sim = m.sim; this._emit('layout', m.layout); this._emit('peers', m.cams); this._emit('config', { sim: m.sim }); }
        else if (m.type === 'config') { this.sim = m.sim; this._emit('config', m); }
        else if (m.type === 'sim-off') { this.stopped = true; this._emit('sim-off'); }
        else if (m.type === 'layout') { this.layout = m.layout; this._emit('layout', m.layout); }
        else if (m.type === 'world') { this.world = m; this._emit('world', m); }
        else if (m.type === 'peers') this._emit('peers', m.cams);
        else if (m.type === 'pong') {
          this.rtt = performance.now() - m.t;
          if (m.e) { const off = m.server - (m.e + Date.now()) / 2; this.clockOffset = this.clockSamples ? 0.8 * this.clockOffset + 0.2 * off : off; this.clockSamples = (this.clockSamples || 0) + 1; }
        }
        else if (m.type === 'signal') this._onSignal(m.from, m.data);
        else if (m.type === 'signal-gone') { this._closeSender(m.id); this._closeReceiver(m.id, true); }
        else this._emit(m.type, m); // autocal, autocal-result, autocal-status, ...
      };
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
  window.eyeStableId = stableId;
})();
