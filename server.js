#!/usr/bin/env node
// EYE — multi-camera "see through walls" prototype server.
// Zero npm dependencies. Run:  node server.js
'use strict';
const http = require('http');
const https = require('https');
const fs = require('fs');
const path = require('path');
const os = require('os');
const { execFileSync, spawn } = require('child_process');
const VERSION = require('./package.json').version;
const WS = require('./lib/ws');
const { cleanCam, cleanKp } = require('./lib/skeleton3d');
const { Fusion } = require('./lib/fusion');
const { AutoCalSolver } = require('./lib/autocal');
const { Aligner } = require('./lib/align');
const crypto = require('crypto');
const { Stats } = require('./lib/stats');
const { Recorder } = require('./lib/recorder');
const { DiagLog } = require('./lib/diaglog');
const { MarkerMap, changed: markersChanged } = require('./lib/marker_map');
const { AimTest } = require('./lib/aim_test');

const HTTP_PORT = +process.env.HTTP_PORT || 8080;
const HTTPS_PORT = +process.env.HTTPS_PORT || 8443;
const GPU_PORT = +process.env.EYE_GPU_PORT || 8765;
const ROOT = __dirname;
const PUB = path.join(ROOT, 'public');
const DATA = process.env.EYE_DATA ? path.resolve(process.env.EYE_DATA) : path.join(ROOT, 'data');   // layout, token, scan, logs (models stay in data/models)
const CERTS = path.join(ROOT, 'certs');
fs.mkdirSync(DATA, { recursive: true });

// ---------------------------------------------------------------- access control
// Everything except this computer itself needs the join token (it is inside the QR link). EYE_OPEN=1 turns it off.
const TOKEN_FILE = path.join(DATA, 'token.txt');
let TOKEN = process.env.EYE_TOKEN || '';
if (!TOKEN) { try { TOKEN = fs.readFileSync(TOKEN_FILE, 'utf8').trim(); } catch (e) {} }
if (!/^[\w-]{8,64}$/.test(TOKEN)) { TOKEN = crypto.randomBytes(9).toString('base64url'); try { fs.writeFileSync(TOKEN_FILE, TOKEN); } catch (e) {} }
const OPEN = process.env.EYE_OPEN === '1';
function isLocal(req) {   // a tunnel (ngrok) also connects from this computer, but it adds a forwarding header
  const a = req.socket.remoteAddress || '';
  return (a === '127.0.0.1' || a === '::1' || a === '::ffff:127.0.0.1') && !req.headers['x-forwarded-for'];
}
function tokenOf(req) { const m = /[?&]k=([\w-]{8,64})/.exec(req.url || ''); return m ? m[1] : ''; }
function allowed(req) {
  if (OPEN || isLocal(req)) return true;
  const k = Buffer.from(tokenOf(req)), t = Buffer.from(TOKEN);
  return k.length === t.length && crypto.timingSafeEqual(k, t);
}

// ---------------------------------------------------------------- network
const lanIPs = () => require('./lib/lan').lanIPs(os.networkInterfaces());

// ---------------------------------------------------------------- TLS (self-signed)
function ensureCert() {
  // a trusted certificate if you provide one (EYE_CERT + EYE_KEY, or certs/custom/ from scripts/make_certs.sh with
  // mkcert): phones then open the camera page with no security warning once they trust its authority
  const ck = process.env.EYE_KEY || path.join(CERTS, 'custom', 'key.pem'), cc = process.env.EYE_CERT || path.join(CERTS, 'custom', 'cert.pem');
  if (fs.existsSync(ck) && fs.existsSync(cc)) {
    console.log(`  HTTPS: using your certificate ${path.relative(ROOT, cc) || cc}`);
    return { key: fs.readFileSync(ck), cert: fs.readFileSync(cc), custom: true };
  }
  const key = path.join(CERTS, 'key.pem'), cert = path.join(CERTS, 'cert.pem'), meta = path.join(CERTS, 'ips.txt');
  const ips = lanIPs().map(x => x.ip).sort().join(',');
  const fresh = fs.existsSync(key) && fs.existsSync(cert) && fs.existsSync(meta) && fs.readFileSync(meta, 'utf8') === ips;
  if (!fresh) {
    fs.mkdirSync(CERTS, { recursive: true });
    const san = ['DNS:localhost', 'IP:127.0.0.1', ...lanIPs().map(x => 'IP:' + x.ip)].join(',');
    const base = ['req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-keyout', key, '-out', cert, '-days', '825', '-subj', '/CN=eye-local'];
    try {
      execFileSync('openssl', base.concat(['-addext', 'subjectAltName=' + san]), { stdio: 'ignore' });
    } catch (e) {
      try { execFileSync('openssl', base, { stdio: 'ignore' }); }
      catch (e2) { console.warn('! openssl not available — HTTPS disabled. Use a tunnel (see docs/configuration.md).'); return null; }
    }
    fs.writeFileSync(meta, ips);
  }
  return { key: fs.readFileSync(key), cert: fs.readFileSync(cert) };
}

// ---------------------------------------------------------------- static files
const MIME = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8',
  '.json': 'application/json', '.woff2': 'font/woff2', '.png': 'image/png', '.svg': 'image/svg+xml', '.ico': 'image/x-icon', '.md': 'text/plain; charset=utf-8' };
const ROUTES = { '/': '/index.html', '/c': '/camera.html', '/join': '/camera.html', '/sim': '/sim.html', '/dashboard': '/index.html', '/markers': '/markers.html' };

function handler(req, res) {
  const fullUrl = req.url || '/';
  const qIdx = fullUrl.indexOf('?');
  const rawQuery = qIdx >= 0 ? fullUrl.slice(qIdx) : '';
  let url = decodeURIComponent(qIdx >= 0 ? fullUrl.slice(0, qIdx) : fullUrl);
  if (url === '/api/info') {
    const ips = lanIPs();
    const host = (req.headers.host || '').split(':')[0];
    const body = {
      https: ips.map(x => `https://${x.ip}:${HTTPS_PORT}`),
      http: ips.map(x => `http://${x.ip}:${HTTP_PORT}`),
      requestHost: req.headers.host, secure: !!req.socket.encrypted || req.headers['x-forwarded-proto'] === 'https',
      tunnel: !/^(localhost|127\.|10\.|192\.168\.|172\.)/.test(host) && !ips.some(x => x.ip === host),
      public: ngrok.url, ngrok: ngrok.status, ngrokMsg: ngrok.msg, sim: simEnabled,
      gpu: { status: gpu.status, ready: gpu.ready, device: gpu.device, ms: gpu.ms },
      layout, version: VERSION, recording: recorder.status(), survey: { frames: survey.frames, points: survey.points, built: survey.built },
      token: allowed(req) && !OPEN ? TOKEN : undefined, authed: allowed(req),
    };
    res.writeHead(200, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' });
    return res.end(JSON.stringify(body));
  }
  if (url === '/health') {
    const cl = [...clients.values()];
    res.writeHead(200, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' });
    return res.end(JSON.stringify({ ok: true, version: VERSION, uptime: Math.round(process.uptime()), cameras: cl.filter(c => c.role === 'camera').length,
      viewers: cl.filter(c => c.role === 'viewer').length, tracks: fusion.tracks.size, detector: gpu.status, device: gpu.device || null, restarts: gpu.restarts, recording: recorder.on,
      reid: !!gpu.reid, survey: { frames: survey.frames, points: survey.points, built: survey.built } }));
  }
  if (url === '/api/frame') {
    if (!allowed(req)) { res.writeHead(403); return res.end('join token needed'); }
    const q = new URLSearchParams(rawQuery);
    const f = latestFrames.get(q.get('id') || '');
    if (!f) { res.writeHead(404, { 'Content-Type': 'text/plain', 'Cache-Control': 'no-store' }); return res.end('no frame'); }
    res.writeHead(200, { 'Content-Type': 'image/jpeg', 'Cache-Control': 'no-store', 'X-Frame-Ts': String(f.ts) });
    return res.end(f.buf);
  }
  if (url === '/api/logs') {
    if (!allowed(req)) { res.writeHead(403); return res.end('join token needed'); }
    const q = new URLSearchParams(rawQuery);
    res.writeHead(200, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' });
    return res.end(JSON.stringify({ file: 'data/logs/eye.log.jsonl', entries: diag.recent(q.get('n')) }));
  }
  if (url === '/api/stats') {
    if (!allowed(req)) { res.writeHead(403); return res.end('join token needed'); }
    res.writeHead(200, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' });
    return res.end(JSON.stringify({ since: stats.since, stats: stats.summary(), gpu: { ...gpu, proc: undefined }, recording: recorder.status(),
      cams: camList().map(c => ({ id: c.id, name: c.name, fps: c.fps, calibrated: c.calibrated, track: c.track })) }));
  }
  if (url === '/api/detect' && req.method === 'POST') {
    if (!allowed(req)) { res.writeHead(403); return res.end('join token needed'); }
    const chunks = [];
    let total = 0;
    let aborted = false;
    req.on('data', (c) => {
      total += c.length;
      if (total > 4 * 1024 * 1024) { aborted = true; res.writeHead(413); res.end('too large'); req.destroy(); return; }
      chunks.push(c);
    });
    req.on('end', () => {
      if (aborted) return;
      if (gpu.status === 'off' || gpu.status === 'missing') {
        res.writeHead(200, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' });
        return res.end(JSON.stringify({ ready: false, offline: true, dets: [] }));
      }
      workerDetect(rawQuery, Buffer.concat(chunks)).then((j) => {
        res.writeHead(200, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' });
        res.end(JSON.stringify(j));
      });
    });
    return;
  }
  if (url === '/ca.pem' || url === '/ca.crt') {   // the mkcert authority, for phones to trust (only exists if you made one)
    const ca = path.join(CERTS, 'custom', 'rootCA.pem');
    if (!fs.existsSync(ca)) { res.writeHead(404, { 'Content-Type': 'text/plain' }); return res.end('No certificate authority here: run scripts/make_certs.sh on the hub first.'); }
    res.writeHead(200, { 'Content-Type': url.endsWith('.crt') ? 'application/x-x509-ca-cert' : 'application/x-pem-file', 'Content-Disposition': 'attachment; filename="eye-hub-ca' + path.extname(url) + '"' });
    return res.end(fs.readFileSync(ca));
  }
  url = ROUTES[url] || url;
  const file = path.normalize(path.join(PUB, url));
  if (!file.startsWith(PUB)) { res.writeHead(403); return res.end(); }
  fs.readFile(file, (err, buf) => {
    if (err) { res.writeHead(404, { 'Content-Type': 'text/plain' }); return res.end('not found'); }
    // large files that never change (backup detector models, fonts) may be cached by phones; app pages may not
    const fixed = url.startsWith('/vendor/') || url.startsWith('/fonts/');
    res.writeHead(200, { 'Content-Type': MIME[path.extname(file)] || 'application/octet-stream', 'Cache-Control': fixed ? 'public, max-age=604800' : 'no-store, max-age=0',
      'Permissions-Policy': 'camera=(self), accelerometer=(self), gyroscope=(self)' });
    res.end(buf);
  });
}

// ---------------------------------------------------------------- detection worker link
// One pool of kept-alive connections to the Python worker (no new TCP connection per frame).
const workerAgent = new http.Agent({ keepAlive: true, maxSockets: 32, keepAliveMsecs: 5000 });
function workerDetect(query, buf) { return workerCall('/detect' + query, buf, 8000); }
function workerCall(pathq, buf, deadline) {
  // Always settles: a reply, an error, or the deadline. A per-request socket timeout is NOT used: with a
  // kept-alive pool it can fire later on a socket that a newer request is already using.
  return new Promise((resolve) => {
    let done = false, pr = null;
    const finish = (j) => { if (done) return; done = true; clearTimeout(timer); resolve(j); };
    const fail = (why) => finish({ ready: false, dets: [], error: why });
    const timer = setTimeout(() => { fail('detector timeout'); if (pr) pr.destroy(); }, deadline);
    pr = http.request({
      hostname: '127.0.0.1', port: GPU_PORT, path: pathq, method: 'POST', agent: workerAgent,
      headers: { 'Content-Type': 'application/octet-stream', 'Content-Length': buf.length },
    }, (pRes) => {
      const parts = [];
      pRes.on('data', (d) => parts.push(d));
      pRes.on('end', () => { try { finish(JSON.parse(Buffer.concat(parts).toString('utf8'))); } catch (e) { fail('bad worker reply'); } });
      pRes.on('error', () => fail('worker connection lost'));
      pRes.on('close', () => fail('worker connection closed'));
    });
    pr.on('error', () => fail('worker unreachable'));
    pr.end(buf);
  });
}

/**
 * Binary camera frame over the camera's WebSocket:  [uint32 LE header length][header JSON][JPEG bytes]
 * header: { seq, ts (send time, hub clock ms), conf, objects, outline }
 * reply : { type: 'det-result', seq, ...worker result, hub: { up, total }, ts (reply time, hub clock) }
 */
const latestFrames = new Map(); // camId -> { buf, ts } latest JPEG uploaded by each camera
function onFrame(c, buf) {
  const tArr = Date.now();
  if (!c.id || c.role !== 'camera' || buf.length < 8) return;
  const hl = buf.readUInt32LE(0);
  if (hl > 4096 || 4 + hl > buf.length) return;
  let h; try { h = JSON.parse(buf.subarray(4, 4 + hl).toString('utf8')); } catch (e) { return; }
  const jpeg = buf.subarray(4 + hl);
  if (h.kind === 'survey' || h.kind === 'reloc') return onSurveyFrame(c, h, jpeg);
  latestFrames.set(c.id, { buf: Buffer.from(jpeg), ts: tArr });
  const seq = +h.seq || 0;
  const up = isFinite(h.ts) ? tArr - h.ts : NaN;
  if (recorder.on) recorder.frame(c.id, seq, jpeg, h);
  if (gpu.status === 'off' || gpu.status === 'missing') { send(c, { type: 'det-result', seq, offline: true, ready: false, dets: [] }); return; }
  const poseQ = (h.pose && typeof h.pose === 'object') ? `&pose=${encodeURIComponent(JSON.stringify(h.pose))}` : '';
  const q = `?cam=${encodeURIComponent(c.id)}&conf=${+h.conf || 0.35}&objects=${h.objects ? 1 : 0}&outline=${h.outline === false ? 0 : 1}${poseQ}`;
  workerDetect(q, jpeg).then((j) => {
    const tDone = Date.now();
    if (j.dropped) { stats.add('dropped', 1); }
    else if (j.ready && j.timing) {
      stats.add('upload', up); stats.addAll('', j.timing); stats.add('hub_total', tDone - tArr); stats.add('batch', j.batch || 1);
    }
    if (j.drift && !c.sim) { diag.write('false-motion', { cam: c.id, ...j.drift }); stats.add('false_motion_cm', 100 * Math.hypot(...j.drift.v)); }
    if (j.poseFix && !c.sim) diag.write('pose-fix', { cam: c.id, ...j.poseFix });
    send(c, { type: 'det-result', seq, ...j, hub: { up, total: tDone - tArr }, ts: tDone });
  });
}

// ---------------------------------------------------------------- shared state
// LIVE layout = only what you entered for the real world (saved). SIM layout = simulator walls/markers (memory only,
// never saved, never sent to real cameras or shown on the live map).
const LAYOUT_FILE = path.join(DATA, 'layout-live.json');
const EMPTY_LAYOUT = () => ({ points: [], walls: [], markers: [], floors: [{ name: 'Ground', z: 0 }] });
/** Highest floor at or below height z (metres). */
function floorUnder(z) {
  const fs_ = (layout.floors && layout.floors.length ? layout.floors : [{ z: 0 }]).map(f => f.z).sort((a, b) => a - b);
  let best = fs_[0];
  for (const f of fs_) if (f <= z + 0.3) best = f;
  return best;
}
let layout = EMPTY_LAYOUT();
try { layout = Object.assign(EMPTY_LAYOUT(), JSON.parse(fs.readFileSync(LAYOUT_FILE, 'utf8'))); } catch (e) {}
let simLayout = EMPTY_LAYOUT();
const saveLayout = () => fs.writeFile(LAYOUT_FILE, JSON.stringify(layout, null, 2), () => {});
const layoutFor = (c) => c.sim ? simLayout : layout;
function sendLayouts() {
  for (const c of clients.values()) send(c, { type: 'layout', layout: layoutFor(c) });
  broadcastViewers({ type: 'sim-layout', layout: simEnabled ? simLayout : null });
}
// Markers place themselves: phones report where they see them, this map works out where they are (lib/marker_map.js).
const markerMap = new MarkerMap();
setInterval(() => {
  if (!markerMap.dirty || Date.now() - markerMap.lastSolve < 1400) return;
  let got; try { got = markerMap.solve(layout.markers); } catch (e) { console.warn('! marker map: ' + e.message); return; }
  if (!got.length) return;
  const ids = new Set(got.map(k => k.id)), was = layout.markers, fresh = got.filter(k => !was.some(o => +o.id === k.id));
  const next = was.filter(k => !ids.has(+k.id)).concat(got).slice(0, 30);
  if (!markersChanged(was, got)) return;
  layout.markers = next; saveLayout(); sendLayouts();
  for (const k of fresh) {
    console.log(`  marker ${k.id} placed itself at (${k.x.toFixed(2)}, ${k.y.toFixed(2)}, ${k.z.toFixed(2)}) ±${(k.sig * 100).toFixed(0)} cm`);
    diag.write('marker-placed', k);
  }
}, 500);
// Accuracy check: everyone aims at the same spots (lib/aim_test.js).
const aimTest = new AimTest();
function aimStatus() {
  const r = aimTest.results();
  broadcastViewers({ type: 'aim-status', ...r });
  for (const c of clients.values()) if (c.role === 'camera' && !c.sim) send(c, aimInvite(c, r));
}
function aimInvite(c, r = aimTest.results()) {
  const spot = r.spots[r.target - 1];
  return { type: 'aim-target', on: r.on, target: r.target, mine: aimTest.aims.filter(a => a.target === r.target && a.cam === c.id).length, hint: spot ? spot.hint : '' };
}
/** Markers from the dashboard editor. One that placed itself stays automatic unless you change its numbers. */
function cleanMarkers(list) {
  const out = (Array.isArray(list) ? list : []).slice(0, 30).map(k => {
    const n = { id: Math.max(0, Math.min(29, Math.round(+k.id) || 0)), x: +k.x || 0, y: +k.y || 0, z: +k.z || 0, yaw: +k.yaw || 0, mount: k.mount === 'floor' ? 'floor' : 'wall', size: Math.max(0.05, +k.size || 0.15) };
    const o = layout.markers.find(m => +m.id === n.id && m.auto);
    return o && ['x', 'y', 'z', 'yaw', 'size'].every(f => Math.abs(o[f] - n[f]) < 1e-3) && o.mount === n.mount ? o : n;
  });
  for (const o of layout.markers) if (o.auto && !out.some(k => k.id === +o.id)) markerMap.forget(+o.id);   // you removed it
  return out;
}
function broadcastViewers(obj) { for (const c of clients.values()) if (c.role === 'viewer' && !c.sim) send(c, obj); }

const fusion = new Fusion();
fusion.setFloors((layout.floors || []).map(f => f.z));
const stats = new Stats(400);
const diag = new DiagLog(path.join(DATA, 'logs'), { enabled: process.env.EYE_LOG !== '0' });
const recorder = new Recorder(path.join(DATA, 'sessions'));
if (process.env.EYE_RECORD === '1') console.log('  recording session -> ' + recorder.start({ layout }));
const autocal = { active: false, origin: null, personH: 1.7, solver: new AutoCalSolver(), last: null };
const bgAutocal = new AutoCalSolver();
const aligner = new Aligner();
let autocalGoodSince = 0;
let arOriginId = null;
function autocalSolve() {
  const ids = [...clients.values()].filter(c => c.role === 'camera').map(c => c.id);
  const origin = ids.includes(autocal.origin) ? autocal.origin : ids[0];
  autocal.last = autocal.solver.solve(origin, ids);
  autocal.last.origin = origin;
  return autocal.last;
}
setInterval(() => {
  if (autocal.active) {
    const r = autocalSolve();
    broadcast({ type: 'autocal-status', active: true, origin: r.origin, status: r.status, solved: Object.keys(r.results) });
    // apply by itself once every connected camera is solved well and has stayed that way for 3 s
    const camIds = [...clients.values()].filter(c => c.role === 'camera').map(c => c.id);
    const good = camIds.length >= 2 && camIds.every(id => r.results[id] && r.results[id].err < 0.25);
    if (!good) autocalGoodSince = 0;
    else if (!autocalGoodSince) autocalGoodSince = Date.now();
    else if (Date.now() - autocalGoodSince > 3000) { autocalGoodSince = 0; autocalApply('automatically'); }
  }
  // continuous alignment: first fix of AR devices from mutual sightings, drift correction, clock offsets
  {
    const now = Date.now(), wear = new Map();
    for (const t of fusion.tracks.values()) if (t.self) wear.set(t.id, t.self);
    aligner.setWearers(wear);
    for (const a of aligner.solve(now)) {
      const cam = clients.get(a.cam); if (!cam || cam.sim) continue;
      if (a.kind === 'init') {
        if (cam.pose || now - (cam.initSent || 0) < 4000) continue;
        cam.initSent = now;
        send(cam, { type: 'autocal-result', theta: a.theta, tx: a.tx, ty: a.ty, err: a.err, n: a.n, origin: '__world__', auto: true, via: 'sighting' });
        console.log(`  aligned ${cam.name} from mutual sightings (track T${a.track}, ±${(a.err * 100).toFixed(0)} cm)`);
      } else {
        send(cam, { type: 'align-correct', dtheta: a.dtheta, dx: a.dx, dy: a.dy, err: a.err });
        stats.add('align_fix_cm', a.move * 100);
      }
    }
  }
  const liveCams = [...clients.values()].filter(c => c.role === 'camera' && !c.sim);
  const unalignedAr = liveCams.filter(c => c.ar && !c.pose && !c.wasAligned && bgAutocal.cams.has(c.id)).map(c => c.id);
  if (unalignedAr.length && bgAutocal.cams.has('__world__')) {
    const r = bgAutocal.solve('__world__', ['__world__', ...unalignedAr]);
    for (const id of unalignedAr) {
      const res = r.results[id];
      if (!res || !(res.err < 0.45)) continue;
      const cam = clients.get(id);
      if (cam) {
        send(cam, { type: 'autocal-result', ...res, origin: '__world__', auto: true });
        bgAutocal.cams.delete(id);
        console.log(`  AR auto-aligned ${cam.name} (${id}) ±${(res.err * 100).toFixed(0)} cm`);
      }
    }
  }
}, 1000);
function autocalApply(how) {
  const r = autocalSolve();
  for (const [id, res] of Object.entries(r.results)) { const cam = clients.get(id); if (cam) send(cam, { type: 'autocal-result', ...res, origin: r.origin }); }
  console.log(`  auto-calibration applied ${how} to ${Object.keys(r.results).length} camera(s)`);
  autocal.active = false; broadcast({ type: 'autocal', action: 'stop' });
  broadcast({ type: 'autocal-status', active: false, applied: true, origin: r.origin, status: r.status, solved: Object.keys(r.results) });
}
/** Floors of the building: [{name, z}] lowest first; at least the ground floor. */
function cleanFloors(f) {
  const out = (Array.isArray(f) ? f : []).slice(0, 12).map((x, i) => ({ name: String((x && x.name) || 'Floor ' + i).slice(0, 20), z: num(+(x && x.z), -50, 300, 0) }))
    .sort((a, b) => a.z - b.z).filter((x, i, a) => i === 0 || x.z - a[i - 1].z > 1.5);
  return out.length ? out : [{ name: 'Ground', z: 0 }];
}
/** Keep what a camera sends within sane bounds before it is stored or re-broadcast. */
const num = (v, lo, hi, d) => (typeof v === 'number' && isFinite(v)) ? Math.max(lo, Math.min(hi, v)) : d;
function cleanItems(items) {
  if (!Array.isArray(items)) return [];
  const out = [];
  for (const d of items.slice(0, 24)) {
    if (!d || typeof d !== 'object' || !isFinite(d.x) || !isFinite(d.y) || Math.abs(d.x) > 500 || Math.abs(d.y) > 500) continue;
    out.push({ cls: String(d.cls || 'person').slice(0, 24), score: num(d.score, 0, 1, 0.5), x: d.x, y: d.y, h: num(d.h, 0, 6, undefined), w: num(d.w, 0, 8, undefined),
      dist: num(d.dist, 0, 200, undefined), ux: num(d.ux, -1, 1, undefined), uy: num(d.uy, -1, 1, undefined), sigR: num(d.sigR, 0, 5, undefined), sigT: num(d.sigT, 0, 5, undefined),
      depth: num(d.depth, 0.2, 20, undefined), ego: typeof d.ego === 'string' ? d.ego.slice(0, 12) : undefined, sceneStatic: d.sceneStatic ? true : undefined,
      tid: Number.isInteger(d.tid) ? d.tid : undefined,
      app: Array.isArray(d.app) && d.app.length <= 48 && d.app.every(v => typeof v === 'number' && isFinite(v)) ? d.app : undefined,
      emb: Array.isArray(d.emb) && d.emb.length === 64 && d.emb.every(v => typeof v === 'number' && isFinite(v)) ? d.emb : undefined,
      kp: Array.isArray(d.kp) && d.kp.length <= 17 ? d.kp : null, ol: Array.isArray(d.ol) && d.ol.length <= 96 ? d.ol : null,
      kpi: cleanKp(d.kpi) || undefined, z: num(d.z, -50, 300, 0) });
  }
  return out;
}
// Simulation is OFF by default: only real cameras join. Turn it on from the dashboard (or start with EYE_SIM=1).
let simEnabled = process.env.EYE_SIM === '1';
function kickSim() {
  for (const c of [...clients.values()]) if (c.sim) { send(c, { type: 'sim-off' }); try { c.ws.close(); } catch (e) {} }
}
const clients = new Map(); // id -> client
let anon = 1;

function send(c, obj) { if (c.ws.open && c.ws.buffered < 2e6) c.ws.send(JSON.stringify(obj)); }
function broadcast(obj, except) { const s = JSON.stringify(obj); for (const c of clients.values()) if (c !== except && c.ws.open && c.ws.buffered < 2e6) c.ws.send(s); }
function camList() {
  const now = Date.now();
  return [...clients.values()].filter(c => c.role === 'camera').map(c => ({
    id: c.id, name: c.name, pose: c.pose, calibrated: !!c.pose, fps: c.fps, sim: !!c.sim, dets: c.ndets || 0,
    gyro: !!c.gyro, ar: !!c.ar, res: c.res, track: c.track || '', last: now - c.lastDets,
    preview: (now - c.lastDets < 1500) ? (c.preview || []) : [] }));
}

function onConnection(ws, req) {
  const c = { ws, id: null, role: 'viewer', name: '', pose: null, fps: 0, lastDets: 0, ip: req.socket.remoteAddress };
  if (!allowed(req)) {   // tell the page why, then hang up
    console.log(`! denied ${c.ip} (${req.url || '/'}) — missing or wrong ?k= join token`);
    try { ws.send(JSON.stringify({ type: 'denied', why: 'join token missing or wrong — scan the QR code on the dashboard again' })); } catch (e) {}
    setTimeout(() => { try { ws.close('no join token'); } catch (e) {} }, 100);
    return;
  }
  let winT = Date.now(), nMsg = 0, nFrame = 0;
  ws.on('message', (raw, isBinary) => {
    const tNow = Date.now();
    if (tNow - winT >= 1000) { winT = tNow; nMsg = 0; nFrame = 0; }
    if (isBinary) { if (++nFrame > 60 || raw.length > 3 * 1024 * 1024) { stats.add('rate_limited', 1); return; } return onFrame(c, raw); }
    if (++nMsg > 300 || raw.length > 512 * 1024) { stats.add('rate_limited', 1); return; }
    let m; try { m = JSON.parse(raw); } catch (e) { return; }
    if (recorder.on && c.role === 'camera' && (m.type === 'hello' || m.type === 'pose' || m.type === 'dets')) recorder.msg(c.id, m);
    switch (m.type) {
      case 'hello': {
        let id = String(m.id || '').replace(/[^\w-]/g, '').slice(0, 40) || ('anon-' + anon++);
        const old = clients.get(id);
        if (old && old !== c) { try { old.ws.close('same id reconnected'); } catch (e) {} }
        if (m.sim && !simEnabled) { send(c, { type: 'sim-off' }); setTimeout(() => { try { ws.close(); } catch (e) {} }, 50); return; }
        c.id = id; c.role = m.role === 'camera' ? 'camera' : 'viewer'; c.name = String(m.name || id).slice(0, 32); c.sim = !!m.sim;
        clients.set(id, c); c.session = Date.now().toString(36);
        send(c, { type: 'welcome', id, layout: layoutFor(c), cams: camList(), sim: simEnabled });
        if (c.role === 'viewer') { send(c, { type: 'sim-layout', layout: simEnabled ? simLayout : null }); send(c, surveyStatus()); if (aimTest.target) send(c, { type: 'aim-status', ...aimTest.results() }); }
        else { send(c, { type: 'map-ready', ready: survey.built }); if (aimTest.on && !c.sim) send(c, aimInvite(c)); }
        console.log(`+ ${c.role} ${c.name} (${id}) from ${c.ip}`);
        diag.write('join', { role: c.role, id, name: c.name, ip: c.ip });
        broadcast({ type: 'peers', cams: camList() });
        break;
      }
      case 'pose': {
        c.pose = m.pose || null; c.fps = m.fps || 0; c.gyro = !!m.gyro; c.ar = !!m.ar; c.res = m.res;
        c.track = String(m.track || '').slice(0, 60); if (m.name) c.name = String(m.name).slice(0, 32);
        if (Array.isArray(m.e2e)) m.e2e.slice(0, 50).forEach(v => stats.add('e2e_display', +v));
        if (c.pose) c.wasAligned = true;
        c.anchor = !!m.anchor; c.worn = !!c.ar && m.worn !== false;
        if (!c.sim && c.role === 'camera' && c.pose) diag.logPose(c.id, c.name, c.pose, c.track, c.ar);
        if (!c.sim && c.role === 'camera') {
          const now = Date.now(), tp = isFinite(m.t) ? Math.min(now + 500, Math.max(now - 3000, m.t)) : now;
          const C = c.pose && Array.isArray(c.pose.C) && isFinite(c.pose.C[0]) && isFinite(c.pose.C[1]) ? c.pose.C : null;
          const loc = Array.isArray(m.loc) && isFinite(m.loc[0]) && isFinite(m.loc[1]) ? m.loc : null;
          aligner.setCam(c.id, { anchor: c.anchor, aligned: !!C }, now);
          aligner.self(c.id, tp, c.worn ? C : null, c.worn ? loc : null);
          if (C && c.worn) {   // the wearer is on the map even if nobody sees them; their floor from the device height
            const fz = floorUnder(isFinite(C[2]) ? C[2] - 0.5 : 0);
            fusion.ingestSelf(c.id, C[0], C[1], tp, 1.7, fz); scheduleWorld();
          }   // the wearer is on the map even if nobody sees them
        }
        if (c.ar && !c.pose && !c.wasAligned && !c.sim && !layout.markers.length && !survey.built && !c.arOriginSent) {
          const anyCal = [...clients.values()].some(x => x.role === 'camera' && !x.sim && (x.pose || x.wasAligned));
          const originAlive = arOriginId && clients.has(arOriginId);
          if (!anyCal && (!originAlive || arOriginId === c.id)) {
            arOriginId = c.id; c.arOriginSent = true;
            console.log(`  AR auto-origin -> ${c.name} (${c.id})`);
            diag.write('ar-auto-origin', { id: c.id, name: c.name });
            send(c, { type: 'ar-auto-origin' });
          }
        }
        break;
      }
      case 'dets':
        if (!c.id) return;
        c.lastDets = Date.now(); c.ndets = (m.items || []).length; c.fps = m.fps || c.fps;
        c.preview = Array.isArray(m.preview) ? m.preview.slice(0, 8) : [];
        if (m.lat && typeof m.lat === 'object') stats.addAll('cam_', m.lat);
        if (c.pose) {
          const now = Date.now();
          const capT = isFinite(m.t) ? Math.min(now + 2000, Math.max(now - 5000, m.t)) : now;
          stats.add('capture_to_hub', now - capT);
          const items = cleanItems(m.items);
          const capS = capT + (c.sim ? 0 : aligner.skew(c.id));     // this camera's clock offset, learnt from motion
          for (const a of fusion.ingest(c.id, items, capS, cleanCam(m.cam))) {
            const it = items[a.i];
            if (!c.sim && it && it.cls === 'person' && (it.dist || 0) < 15) aligner.observe(c.id, a.id, it.x, it.y, capS);
          }
          if (!c.sim && items.length) diag.logDets(c.id, items, fusion.snapshot(now));
          scheduleWorld();
          if (!c.sim && items.length === 1) {
            const it = items[0];
            if (it.cls === 'person' && isFinite(it.x) && isFinite(it.y) && (it.dist || 0) < 12 && (it.sigR || 0) < 1.2) {
              bgAutocal.add('__world__', 1, [{ t: capT, x: it.x, y: it.y }], false, true);
            }
          }
        }
        break;
      case 'markers-seen':
        if (c.role === 'camera' && c.ar && !c.sim && c.id) markerMap.add(c.id + ':' + (c.session || 0), m);
        break;
      case 'refind': {   // a phone just saw something it knows again: how far off had it been?
        if (c.role !== 'camera' || c.sim || !Number.isFinite(m.cm) || !Number.isFinite(m.deg)) break;
        stats.add('refind_cm', +m.cm); stats.add('refind_deg', +m.deg);
        diag.write('refind', { cam: c.id, cm: +(+m.cm).toFixed(1), deg: +(+m.deg).toFixed(2), walked: +(+m.walked || 0).toFixed(1), src: String(m.src || '').slice(0, 12) });
        break;
      }
      case 'aim':
        if (c.role === 'camera' && !c.sim && c.id && m.target === aimTest.target && aimTest.add(c.id, c.name, m)) aimStatus();
        break;
      case 'aim-test': {
        if (c.role !== 'viewer' || c.sim) break;
        if (m.action === 'start') aimTest.start(); else if (m.action === 'next') aimTest.next(); else if (m.action === 'undo') aimTest.undo(); else if (m.action === 'stop') {
          const was = aimTest.on; aimTest.stop();
          const r = aimTest.results(), s = r.between || r.same;
          if (was && s) { console.log(`  accuracy check: ${r.between ? 'between phones' : 'one phone with itself'} median ${s.median} cm, worst ${s.worst} cm (${s.n} aims, hands alone ${s.hand} cm)`); diag.write('accuracy', { between: r.between, same: r.same, rows: r.spots.flatMap(q => q.rows.map(w => ({ target: q.target, ...w }))).slice(0, 60) }); }
        }
        aimStatus();
        break;
      }
      case 'signal': { // WebRTC signalling relay
        const to = clients.get(m.to);
        if (to) send(to, { type: 'signal', from: c.id, data: m.data });
        break;
      }
      case 'layout':
        if (m.layout && Array.isArray(m.layout.points)) {
          const L = { points: m.layout.points.slice(0, 16).map(p => ({ name: String(p.name).slice(0, 4), x: +p.x || 0, y: +p.y || 0 })),
            walls: Array.isArray(m.layout.walls) ? m.layout.walls.slice(0, 64).map(w => w.slice(0, 4).map(Number)) : [],
            markers: cleanMarkers(m.layout.markers), markerSize: num(+m.layout.markerSize, 0.05, 1, layout.markerSize),
            floors: cleanFloors(m.layout.floors) };
          if (c.sim) { if (simEnabled) simLayout = L; }   // simulator walls never touch the live map
          else { layout = L; saveLayout(); fusion.setFloors(L.floors.map(f => f.z)); }
          sendLayouts();
        }
        break;
      case 'ping': send(c, { type: 'pong', t: m.t, e: m.e, server: Date.now() }); break;
      case 'autocal-samples':
        if (autocal.active && c.role === 'camera') autocal.solver.add(c.id, m.h, m.items, m.steep, m.fixedScale);
        break;
      case 'autocal-bg':
        if (c.role === 'camera' && !c.sim && c.ar && !c.pose) bgAutocal.add(c.id, 1, m.items, false, true);
        break;
      case 'autocal-start':
        if (c.role !== 'viewer') break;
        autocal.active = true; autocal.origin = m.origin || null; autocal.personH = +m.personH || 1.7; autocal.solver.reset();
        console.log(`  auto-calibration started (origin ${autocal.origin}, person height ${autocal.personH} m)`);
        broadcast({ type: 'autocal', action: 'start', personH: autocal.personH });
        break;
      case 'autocal-stop':
        if (c.role !== 'viewer') break;
        autocal.active = false; broadcast({ type: 'autocal', action: 'stop' });
        broadcast({ type: 'autocal-status', active: false, status: {}, solved: [] });
        break;
      case 'autocal-apply':
        if (c.role === 'viewer') autocalApply('by the operator');
        break;
      case 'sim':
        if (c.role !== 'viewer' || c.sim) break;
        simEnabled = !!m.enabled;
        console.log(`  simulation ${simEnabled ? 'ON' : 'OFF'}`);
        if (!simEnabled) { kickSim(); simLayout = EMPTY_LAYOUT(); for (const id of [...fusion.tracks.keys()]) fusion.tracks.delete(id); }
        broadcast({ type: 'config', sim: simEnabled });
        sendLayouts();
        break;
      case 'record':
        if (c.role !== 'viewer' || c.sim) break;
        if (m.on) recorder.start({ frames: m.frames !== false, layout }); else recorder.stop();
        console.log(`  recording ${recorder.on ? 'ON -> ' + recorder.dir : 'OFF'}`);
        broadcastViewers({ type: 'recording', ...recorder.status() });
        break;
      case 'survey':
        if (c.role === 'viewer' && !c.sim) surveyCommand(m);
        break;
      case 'stats-reset':
        if (c.role === 'viewer') stats.reset();
        break;
      case 'reset-layout':
        if (c.role !== 'viewer' || c.sim) break;
        layout = EMPTY_LAYOUT(); markerMap.clear();
        saveLayout(); sendLayouts();
        break;
    }
  });
  ws.on('close', () => {
    if (recorder.on && c.role === 'camera' && c.id) recorder.msg(c.id, { type: 'bye' });
    if (c.id && clients.get(c.id) === c) {
      clients.delete(c.id);
      latestFrames.delete(c.id);
      fusion.removeCamera(c.id);
      bgAutocal.cams.delete(c.id); aligner.forget(c.id);
      if (arOriginId === c.id) arOriginId = null;
      if (survey.collecting === c.id) { survey.collecting = null; broadcastViewers(surveyStatus()); }
      if (![...clients.values()].some(x => x.role === 'camera' && !x.sim && (x.pose || x.wasAligned))) bgAutocal.reset();
      console.log(`- ${c.role} ${c.name} (${c.id}) · ${ws.closeReason || 'closed'}`);
      diag.write('leave', { role: c.role, id: c.id, name: c.name, reason: ws.closeReason || 'closed' });
      broadcast({ type: 'peers', cams: camList() });
      broadcast({ type: 'signal-gone', id: c.id });
    }
  });
}

// ---------------------------------------------------------------- survey map + relocalisation (worker side: survey.py)
const survey = { frames: 0, points: 0, built: false, collecting: null, busy: false, lastBuild: null };
const nums = (a, n) => Array.isArray(a) && a.length === n && a.every(v => typeof v === 'number' && isFinite(v)) ? a : null;
function surveyStatus() {
  return { type: 'survey-status', frames: survey.frames, points: survey.points, built: survey.built, collecting: survey.collecting,
    collectingName: survey.collecting && clients.get(survey.collecting) ? clients.get(survey.collecting).name : null, busy: survey.busy,
    available: gpu.status !== 'off' && gpu.status !== 'missing' && gpu.status !== 'error', lastBuild: survey.lastBuild };
}
/** The same moment in the phone's own tracking: joins the pictures of one walk (worker side: seqloc.py, bundle.py). */
function ownPose(c, h) {
  const R = nums(h.aR, 9), C = nums(h.aC, 3);
  if (!R || !C || typeof h.run !== 'string' || !/^[\w-]{1,40}$/.test(h.run)) return [];
  return ['run=' + encodeURIComponent(c.id + '.' + h.run), 'aR=' + R.map(v => v.toFixed(6)).join(','), 'aC=' + C.map(v => v.toFixed(4)).join(',')];
}
function onSurveyFrame(c, h, jpeg) {
  if (gpu.status === 'off' || gpu.status === 'missing') { if (h.kind === 'reloc') send(c, { type: 'reloc-result', req: h.req, error: 'no worker' }); return; }
  const K = nums(h.K, 4), q = [];
  if (K) q.push('K=' + K.map(v => v.toFixed(3)).join(','));
  q.push(...ownPose(c, h));
  if (h.kind === 'survey') {
    const R = nums(h.R, 9), C = nums(h.C, 3);
    if (survey.collecting !== c.id || !K || !R || !C) return;
    q.push('R=' + R.map(v => v.toFixed(6)).join(','), 'C=' + C.map(v => v.toFixed(4)).join(','));
    workerCall('/survey/frame?' + q.join('&'), jpeg, 15000).then((j) => {
      if (isFinite(j.frames)) { survey.frames = j.frames; survey.points = j.points ?? survey.points; }
      send(c, { type: 'survey-ack', frames: survey.frames, added: j.points || 0, features: j.features || 0, error: j.error });
      broadcastViewers(surveyStatus());
    });
    return;
  }
  const pR = nums(h.pR, 9), pC = nums(h.pC, 3), up = nums(h.up, 3);      // where the phone thinks it is, and which way is up
  if (pR && pC) q.push('pR=' + pR.map(v => v.toFixed(5)).join(','), 'pC=' + pC.map(v => v.toFixed(3)).join(','));
  if (up) q.push('up=' + up.map(v => v.toFixed(5)).join(','));
  if (isFinite(h.fov) && h.fov > 20 && h.fov < 140) q.push('fov=' + (+h.fov).toFixed(1));
  workerCall('/reloc?' + q.join('&'), jpeg, 15000).then((j) => {
    stats.add('reloc_ms', j.ms);
    send(c, { type: 'reloc-result', req: h.req, ...j });
    if (!j.error && c.track && !/AR\/(map|marker)/.test(c.track)) console.log(`  ${c.name} placed from the survey map (${j.inliers} matches, lens ${j.fov ? j.fov.toFixed(0) + '°' : 'known'})`);
  });
}
async function surveyCommand(m) {
  if (m.action === 'start') {
    const cam = clients.get(m.cam);
    if (!cam || cam.role !== 'camera' || !cam.ar) return;
    if (survey.collecting && survey.collecting !== cam.id) { const old = clients.get(survey.collecting); if (old) send(old, { type: 'survey', on: false }); }
    survey.collecting = cam.id; send(cam, { type: 'survey', on: true });
    console.log(`  survey walk started on ${cam.name}`);
  } else if (m.action === 'stop' || m.action === 'build') {
    const cam = survey.collecting && clients.get(survey.collecting);
    if (cam) send(cam, { type: 'survey', on: false });
    survey.collecting = null;
    if (m.action === 'build') {
      survey.busy = true; broadcastViewers(surveyStatus());
      const j = await workerCall('/survey/build', Buffer.alloc(0), 600000);
      survey.busy = false;
      if (isFinite(j.points)) { survey.points = j.points; survey.frames = j.frames; survey.built = j.points > 0; survey.lastBuild = j; }
      console.log(`  survey map built: ${j.points} points from ${j.frames} key images (${j.secs} s)`);
      broadcast({ type: 'map-ready', ready: survey.built });
    }
  } else if (m.action === 'clear') {
    const cam = survey.collecting && clients.get(survey.collecting);
    if (cam) send(cam, { type: 'survey', on: false });
    survey.collecting = null;
    await workerCall('/survey/clear', Buffer.alloc(0), 10000);
    Object.assign(survey, { frames: 0, points: 0, built: false, lastBuild: null });
    broadcast({ type: 'map-ready', ready: false });
  }
  broadcastViewers(surveyStatus());
}

// ---------------------------------------------------------------- world broadcast
// Sent as soon as new detections arrive (at most 30 per second), and at least every 100 ms.
// The camera list (heavier) goes out at most 5 times per second. A track's outline/skeleton is only
// included when it changed, plus a full resend once a second for viewers that just joined.
const WORLD_MIN_MS = 33, WORLD_MAX_MS = 100, CAMS_EVERY_MS = 200, SHAPES_FULL_MS = 1000;
let lastWorld = 0, lastCams = 0, lastShapesFull = 0, worldTimer = null;
const sentShape = new Map(); // track id -> shape version last sent
function sendWorld() {
  worldTimer = null;
  if (!clients.size) return;
  const now = Date.now();
  lastWorld = now;
  const full = now - lastShapesFull >= SHAPES_FULL_MS;
  if (full) lastShapesFull = now;
  const tracks = fusion.snapshot(now).map(t => {
    if (!t.shape) return t;
    if (!full && sentShape.get(t.id) === t.shape.v) return { ...t, shape: undefined, sv: t.shape.v };
    sentShape.set(t.id, t.shape.v);
    return { ...t, sv: t.shape.v };
  });
  if (sentShape.size > 500) for (const id of [...sentShape.keys()]) if (!fusion.tracks.has(id)) sentShape.delete(id);
  const msg = { type: 'world', t: now, tracks };
  if (now - lastCams >= CAMS_EVERY_MS) { msg.cams = camList(); lastCams = now; }
  broadcast(msg);
}
function scheduleWorld() {
  if (worldTimer) return;
  worldTimer = setTimeout(sendWorld, Math.max(0, WORLD_MIN_MS - (Date.now() - lastWorld)));
}
setInterval(() => { if (Date.now() - lastWorld >= WORLD_MAX_MS) scheduleWorld(); }, 20);

// ---------------------------------------------------------------- ngrok (public https link for testing)
// Starts `ngrok http 8080` automatically if ngrok is installed (disable with EYE_NGROK=0), or picks up an
// ngrok you already started yourself. The public URL is shown on the dashboard + QR code.
const ngrok = { url: null, status: 'starting', msg: '', proc: null, printed: false };
async function pollNgrok() {
  try {
    const r = await fetch('http://127.0.0.1:4040/api/tunnels', { signal: AbortSignal.timeout(1500) });
    const j = await r.json();
    const t = (j.tunnels || []).find(t => t.public_url && t.public_url.startsWith('https') && String(t.config && t.config.addr).includes(String(HTTP_PORT)))
      || (j.tunnels || []).find(t => t.public_url && t.public_url.startsWith('https'));
    if (t) {
      ngrok.url = t.public_url; ngrok.status = 'running';
      const qk = OPEN ? '' : `?k=${TOKEN}`;
      if (!ngrok.printed) { ngrok.printed = true; console.log(`\n  ★ ngrok public link (any network, any phone):  ${ngrok.url}/c${qk}\n    dashboard: ${ngrok.url}/${qk}\n`); broadcast({ type: 'public-url', url: ngrok.url }); }
      return true;
    }
  } catch (e) {}
  return false;
}
async function startNgrok() {
  if (process.env.EYE_NGROK === '0') { ngrok.status = 'off'; return; }
  if (await pollNgrok()) return; // already running (started by you)
  let out = '';
  try {
    ngrok.proc = spawn('ngrok', ['http', String(HTTP_PORT), '--log', 'stdout', '--log-format', 'logfmt'], { stdio: ['ignore', 'pipe', 'pipe'] });
  } catch (e) { ngrok.status = 'not-installed'; return; }
  ngrok.proc.on('error', (e) => {
    ngrok.status = e.code === 'ENOENT' ? 'not-installed' : 'error'; ngrok.msg = e.message;
    if (e.code === 'ENOENT') console.log('  (ngrok not installed — Wi-Fi link only. Install: brew install ngrok, then: ngrok config add-authtoken <token>)');
  });
  const onOut = (d) => {
    out += d.toString(); if (out.length > 20000) out = out.slice(-5000);
    if (/ERR_NGROK_4018|authentication failed|authtoken/i.test(out) && ngrok.status !== 'running') {
      ngrok.status = 'needs-auth'; ngrok.msg = 'ngrok needs your free authtoken: ngrok config add-authtoken <token> (from dashboard.ngrok.com)';
    } else if (/ERR_NGROK_108|simultaneous ngrok agent/i.test(out)) {
      ngrok.status = 'busy'; ngrok.msg = 'Another ngrok is already running on your account — stop it or let EYE reuse it.';
    }
  };
  ngrok.proc.stdout.on('data', onOut); ngrok.proc.stderr.on('data', onOut);
  ngrok.proc.on('exit', (code) => { if (ngrok.status !== 'running' && ngrok.status !== 'needs-auth' && ngrok.status !== 'not-installed') { ngrok.status = 'stopped'; ngrok.msg = out.split('\n').filter(l => /err|fail/i.test(l)).slice(-1)[0] || ''; } ngrok.proc = null; ngrok.url = null; });
  for (let i = 0; i < 20 && ngrok.status === 'starting'; i++) { await new Promise(r => setTimeout(r, 750)); if (await pollNgrok()) return; }
  if (ngrok.status === 'starting') ngrok.status = 'error';
  if (ngrok.status === 'needs-auth') console.log('  ngrok: ' + ngrok.msg);
}
setInterval(() => { if (ngrok.status === 'running' || ngrok.status === 'starting' || ngrok.status === 'busy') pollNgrok().then(ok => { if (!ok && ngrok.status === 'running') { ngrok.status = 'stopped'; ngrok.url = null; } }); }, 5000);
const stopNgrok = () => { if (ngrok.proc) try { ngrok.proc.kill(); } catch (e) {} };

// ---------------------------------------------------------------- local GPU YOLO worker
const gpu = { status: 'starting', ready: false, device: '', ms: 0, proc: null, printed: false, restarts: 0, stopping: false, crashes: [] };
function findPython() {
  const venvWin = path.join(ROOT, '.venv', 'Scripts', 'python.exe');
  const venvNix = path.join(ROOT, '.venv', 'bin', 'python');
  if (fs.existsSync(venvWin)) return venvWin;
  if (fs.existsSync(venvNix)) return venvNix;
  return 'python';
}
async function pollGpu() {
  try {
    const r = await fetch(`http://127.0.0.1:${GPU_PORT}/health`, { signal: AbortSignal.timeout(1200) });
    if (!r.ok) return false;
    const j = await r.json();
    gpu.ready = !!j.ready;
    gpu.device = j.device || '';
    gpu.ms = +(j.ms_ema || 0).toFixed(1);
    gpu.status = gpu.ready ? 'ready' : (j.error ? 'error' : 'loading');
    gpu.reid = !!j.reid; gpu.models = Array.isArray(j.models) ? j.models.join(' + ') : '';
    if (j.survey && !survey.busy) {
      const was = survey.built;
      survey.frames = j.survey.frames; survey.points = j.survey.points; survey.built = !!j.survey.built && j.survey.points > 0;
      if (was !== survey.built) broadcast({ type: 'map-ready', ready: survey.built });
    }
    if (gpu.ready && !gpu.printed) {
      gpu.printed = true;
      console.log(`  ⚡ GPU YOLO worker READY on ${gpu.device} (${gpu.models || 'models loaded'})`);
    }
    return true;
  } catch (e) { return false; }
}
async function startGpu() {
  if (process.env.EYE_GPU === '0') { gpu.status = 'off'; return; }
  const worker = path.join(ROOT, 'worker', 'gpu_worker.py');
  if (!fs.existsSync(worker)) { gpu.status = 'missing'; return; }
  if (await pollGpu()) return; // already running externally
  const py = findPython();
  try {
    gpu.proc = spawn(py, ['-u', worker], { stdio: ['ignore', 'pipe', 'pipe'], env: { ...process.env, EYE_GPU_PORT: String(GPU_PORT) } });
  } catch (e) { gpu.status = 'error'; return; }
  gpu.proc.stdout.on('data', d => d.toString().trim().split('\n').forEach(l => l && console.log('  [gpu]', l)));
  gpu.proc.stderr.on('data', d => { const s = d.toString().trim(); if (s && /error|traceback|exception/i.test(s)) console.log('  [gpu!]', s.slice(0, 220)); });
  gpu.proc.on('exit', (code) => {
    gpu.proc = null; gpu.ready = false; gpu.printed = false;
    if (gpu.status === 'off' || gpu.stopping) return;
    gpu.status = 'stopped';
    const now = Date.now();
    gpu.crashes = gpu.crashes.filter(t => now - t < 120000); gpu.crashes.push(now);
    if (gpu.crashes.length > 4) { gpu.status = 'error'; console.log('  [gpu!] detection worker keeps stopping — not restarting again. Run .venv/bin/python worker/gpu_worker.py to see why.'); return; }
    console.log(`  [gpu!] detection worker stopped (code ${code}) — restarting in 2 s`);
    gpu.restarts++; setTimeout(startGpu, 2000);
  });
}
setInterval(() => { if (gpu.status !== 'off' && gpu.status !== 'missing') pollGpu(); }, 2500);
const stopGpu = () => { gpu.stopping = true; if (gpu.proc) try { gpu.proc.kill(); } catch (e) {} };
process.on('exit', () => { stopNgrok(); stopGpu(); });
['SIGINT', 'SIGTERM', 'SIGHUP'].forEach(sig => process.on(sig, () => { stopNgrok(); stopGpu(); process.exit(0); }));

// ---------------------------------------------------------------- start
const httpServer = http.createServer(handler);
WS.attach(httpServer, '/ws', onConnection);
httpServer.on('error', (e) => {
  if (e.code === 'EADDRINUSE') { console.error(`\n  Port ${HTTP_PORT} is busy — an older EYE server is probably still running. Close its Terminal window (or press Ctrl+C there) and start again.\n`); process.exit(1); }
  throw e;
});
httpServer.listen(HTTP_PORT, '0.0.0.0');

const tls = ensureCert();
if (tls) {
  const httpsServer = https.createServer(tls, handler);
  httpsServer.on('error', (e) => { if (e.code === 'EADDRINUSE') { console.error(`  Port ${HTTPS_PORT} is busy — close the older EYE server.`); process.exit(1); } throw e; });
  WS.attach(httpsServer, '/ws', onConnection);
  httpsServer.listen(HTTPS_PORT, '0.0.0.0');
}

setTimeout(() => {
  const ips = lanIPs();
  const line = '─'.repeat(64);
  console.log('\n' + line + `\n  EYE v${VERSION} — multi-camera x-ray prototype\n` + line);
  console.log(`  Dashboard (this computer):  http://localhost:${HTTP_PORT}`);
  if (tls && ips.length) {
    console.log(`\n  Share this link with phones (same Wi-Fi):`);
    ips.forEach(x => console.log(`      https://${x.ip}:${HTTPS_PORT}/c${OPEN ? '' : '?k=' + TOKEN}      (${x.name})`));
    console.log(`  Phones will warn about the self-signed certificate → "Advanced" → "Proceed".`);
    if (!OPEN) console.log(`  Join token (already inside the dashboard's QR code): ${TOKEN}`);
  }
  console.log(`\n  Simulator: OFF (only real phones). Turn it on from the dashboard to try http://localhost:${HTTP_PORT}/sim`);
  console.log(`  Public link: starting ngrok… (shown below and on the dashboard)`);
  console.log(`  GPU YOLO compute: starting local RTX/CUDA worker on :${GPU_PORT}…`);
  console.log(line + '\n');
  startGpu();
  startNgrok();
}, 300);
