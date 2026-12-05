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
const VERSION = '0.5';
const WS = require('./lib/ws');
const { Fusion } = require('./lib/fusion');
const { AutoCalSolver } = require('./lib/autocal');

const HTTP_PORT = +process.env.HTTP_PORT || 8080;
const HTTPS_PORT = +process.env.HTTPS_PORT || 8443;
const GPU_PORT = +process.env.EYE_GPU_PORT || 8765;
const ROOT = __dirname;
const PUB = path.join(ROOT, 'public');
const DATA = path.join(ROOT, 'data');
const CERTS = path.join(ROOT, 'certs');
fs.mkdirSync(DATA, { recursive: true });

// ---------------------------------------------------------------- network
function lanIPs() {
  const out = [];
  for (const [name, list] of Object.entries(os.networkInterfaces())) {
    for (const a of list || []) {
      if (a.family === 'IPv4' && !a.internal && !/^169\.254\./.test(a.address)) out.push({ name, ip: a.address });
    }
  }
  // prefer typical Wi-Fi / ethernet interfaces first
  out.sort((a, b) => (/^(en|wl|eth)/.test(b.name) ? 1 : 0) - (/^(en|wl|eth)/.test(a.name) ? 1 : 0));
  return out;
}

// ---------------------------------------------------------------- TLS (self-signed)
function ensureCert() {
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
      catch (e2) { console.warn('! openssl not available — HTTPS disabled. Use a tunnel (see README).'); return null; }
    }
    fs.writeFileSync(meta, ips);
  }
  return { key: fs.readFileSync(key), cert: fs.readFileSync(cert) };
}

// ---------------------------------------------------------------- static files
const MIME = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8',
  '.json': 'application/json', '.png': 'image/png', '.svg': 'image/svg+xml', '.ico': 'image/x-icon', '.md': 'text/plain; charset=utf-8' };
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
      layout, version: VERSION,
    };
    res.writeHead(200, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' });
    return res.end(JSON.stringify(body));
  }
  if (url === '/api/detect' && req.method === 'POST') {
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
      const buf = Buffer.concat(chunks);
      const pr = http.request({
        hostname: '127.0.0.1', port: GPU_PORT, path: '/detect' + rawQuery, method: 'POST',
        headers: { 'Content-Type': 'application/octet-stream', 'Content-Length': buf.length },
        timeout: 8000,
      }, (pRes) => {
        res.writeHead(pRes.statusCode || 200, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' });
        pRes.pipe(res);
      });
      pr.on('error', () => {
        if (!res.headersSent) {
          res.writeHead(200, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' });
          res.end(JSON.stringify({ ready: false, dets: [] }));
        }
      });
      pr.on('timeout', () => { pr.destroy(); });
      pr.end(buf);
    });
    return;
  }
  url = ROUTES[url] || url;
  const file = path.normalize(path.join(PUB, url));
  if (!file.startsWith(PUB)) { res.writeHead(403); return res.end(); }
  fs.readFile(file, (err, buf) => {
    if (err) { res.writeHead(404, { 'Content-Type': 'text/plain' }); return res.end('not found'); }
    res.writeHead(200, { 'Content-Type': MIME[path.extname(file)] || 'application/octet-stream', 'Cache-Control': 'no-store, max-age=0',
      'Permissions-Policy': 'camera=(self), accelerometer=(self), gyroscope=(self)' });
    res.end(buf);
  });
}

// ---------------------------------------------------------------- shared state
// LIVE layout = only what you entered for the real world (saved). SIM layout = simulator walls/markers (memory only,
// never saved, never sent to real cameras or shown on the live map).
const LAYOUT_FILE = path.join(DATA, 'layout-live.json');
const EMPTY_LAYOUT = () => ({ points: [], walls: [], markers: [] });
let layout = EMPTY_LAYOUT();
try { layout = Object.assign(EMPTY_LAYOUT(), JSON.parse(fs.readFileSync(LAYOUT_FILE, 'utf8'))); } catch (e) {}
let simLayout = EMPTY_LAYOUT();
const saveLayout = () => fs.writeFile(LAYOUT_FILE, JSON.stringify(layout, null, 2), () => {});
const layoutFor = (c) => c.sim ? simLayout : layout;
function sendLayouts() {
  for (const c of clients.values()) send(c, { type: 'layout', layout: layoutFor(c) });
  broadcastViewers({ type: 'sim-layout', layout: simEnabled ? simLayout : null });
}
function broadcastViewers(obj) { for (const c of clients.values()) if (c.role === 'viewer' && !c.sim) send(c, obj); }

const fusion = new Fusion();
const autocal = { active: false, origin: null, personH: 1.7, solver: new AutoCalSolver(), last: null };
const bgAutocal = new AutoCalSolver();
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
  ws.on('message', (raw) => {
    let m; try { m = JSON.parse(raw); } catch (e) { return; }
    switch (m.type) {
      case 'hello': {
        let id = String(m.id || '').replace(/[^\w-]/g, '').slice(0, 40) || ('anon-' + anon++);
        const old = clients.get(id);
        if (old && old !== c) { try { old.ws.close(); } catch (e) {} }
        if (m.sim && !simEnabled) { send(c, { type: 'sim-off' }); setTimeout(() => { try { ws.close(); } catch (e) {} }, 50); return; }
        c.id = id; c.role = m.role === 'camera' ? 'camera' : 'viewer'; c.name = String(m.name || id).slice(0, 32); c.sim = !!m.sim;
        clients.set(id, c);
        send(c, { type: 'welcome', id, layout: layoutFor(c), cams: camList(), sim: simEnabled });
        if (c.role === 'viewer') send(c, { type: 'sim-layout', layout: simEnabled ? simLayout : null });
        console.log(`+ ${c.role} ${c.name} (${id}) from ${c.ip}`);
        broadcast({ type: 'peers', cams: camList() });
        break;
      }
      case 'pose': {
        c.pose = m.pose || null; c.fps = m.fps || 0; c.gyro = !!m.gyro; c.ar = !!m.ar; c.res = m.res;
        c.track = String(m.track || '').slice(0, 60); if (m.name) c.name = String(m.name).slice(0, 32);
        if (c.pose) c.wasAligned = true;
        if (c.ar && !c.pose && !c.wasAligned && !c.sim && !layout.markers.length && !layout.points.length && !c.arOriginSent) {
          const anyCal = [...clients.values()].some(x => x.role === 'camera' && !x.sim && (x.pose || x.wasAligned));
          const originAlive = arOriginId && clients.has(arOriginId);
          if (!anyCal && (!originAlive || arOriginId === c.id)) {
            arOriginId = c.id; c.arOriginSent = true;
            console.log(`  AR auto-origin -> ${c.name} (${c.id})`);
            send(c, { type: 'ar-auto-origin' });
          }
        }
        break;
      }
      case 'dets':
        if (!c.id) return;
        c.lastDets = Date.now(); c.ndets = (m.items || []).length; c.fps = m.fps || c.fps;
        c.preview = Array.isArray(m.preview) ? m.preview.slice(0, 8) : [];
        if (c.pose) {
          const now = Date.now();
          const capT = isFinite(m.t) ? Math.min(now + 2000, Math.max(now - 5000, m.t)) : now;
          fusion.ingest(c.id, m.items, capT);
          if (!c.sim && (m.items || []).length === 1) {
            const it = m.items[0];
            if (it.cls === 'person' && isFinite(it.x) && isFinite(it.y) && (it.dist || 0) < 12 && (it.sigR || 0) < 1.2) {
              bgAutocal.add('__world__', 1, [{ t: capT, x: it.x, y: it.y }], false, true);
            }
          }
        }
        break;
      case 'signal': { // WebRTC signalling relay
        const to = clients.get(m.to);
        if (to) send(to, { type: 'signal', from: c.id, data: m.data });
        break;
      }
      case 'layout':
        if (m.layout && Array.isArray(m.layout.points)) {
          const L = { points: m.layout.points.slice(0, 16).map(p => ({ name: String(p.name).slice(0, 4), x: +p.x || 0, y: +p.y || 0 })),
            walls: Array.isArray(m.layout.walls) ? m.layout.walls.slice(0, 64).map(w => w.slice(0, 4).map(Number)) : [],
            markers: Array.isArray(m.layout.markers) ? m.layout.markers.slice(0, 30).map(k => ({ id: Math.max(0, Math.min(29, Math.round(+k.id) || 0)),
              x: +k.x || 0, y: +k.y || 0, z: +k.z || 0, yaw: +k.yaw || 0, mount: k.mount === 'floor' ? 'floor' : 'wall', size: Math.max(0.05, +k.size || 0.15) })) : [] };
          if (c.sim) { if (simEnabled) simLayout = L; }   // simulator walls never touch the live map
          else { layout = L; saveLayout(); }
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
      case 'autocal-apply': {
        if (c.role !== 'viewer') break;
        const r = autocalSolve();
        for (const [id, res] of Object.entries(r.results)) { const cam = clients.get(id); if (cam) send(cam, { type: 'autocal-result', ...res, origin: r.origin }); }
        console.log(`  auto-calibration applied to ${Object.keys(r.results).length} camera(s)`);
        autocal.active = false; broadcast({ type: 'autocal', action: 'stop' });
        broadcast({ type: 'autocal-status', active: false, applied: true, origin: r.origin, status: r.status, solved: Object.keys(r.results) });
        break;
      }
      case 'sim':
        if (c.role !== 'viewer' || c.sim) break;
        simEnabled = !!m.enabled;
        console.log(`  simulation ${simEnabled ? 'ON' : 'OFF'}`);
        if (!simEnabled) { kickSim(); simLayout = EMPTY_LAYOUT(); for (const id of [...fusion.tracks.keys()]) fusion.tracks.delete(id); }
        broadcast({ type: 'config', sim: simEnabled });
        sendLayouts();
        break;
      case 'reset-layout':
        if (c.role !== 'viewer' || c.sim) break;
        layout = EMPTY_LAYOUT();
        saveLayout(); sendLayouts();
        break;
    }
  });
  ws.on('close', () => {
    if (c.id && clients.get(c.id) === c) {
      clients.delete(c.id);
      fusion.removeCamera(c.id);
      bgAutocal.cams.delete(c.id);
      if (arOriginId === c.id) arOriginId = null;
      if (![...clients.values()].some(x => x.role === 'camera' && !x.sim && (x.pose || x.wasAligned))) bgAutocal.reset();
      console.log(`- ${c.role} ${c.name} (${c.id})`);
      broadcast({ type: 'peers', cams: camList() });
      broadcast({ type: 'signal-gone', id: c.id });
    }
  });
}

// world broadcast @ 15 Hz
setInterval(() => {
  if (!clients.size) return;
  broadcast({ type: 'world', t: Date.now(), tracks: fusion.snapshot(), cams: camList() });
}, 66);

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
      if (!ngrok.printed) { ngrok.printed = true; console.log(`\n  ★ ngrok public link (any network, any phone):  ${ngrok.url}/c\n    dashboard: ${ngrok.url}\n`); broadcast({ type: 'public-url', url: ngrok.url }); }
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
const gpu = { status: 'starting', ready: false, device: '', ms: 0, proc: null, printed: false };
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
    if (gpu.ready && !gpu.printed) {
      gpu.printed = true;
      console.log(`  ⚡ GPU YOLO worker READY on ${gpu.device} (YOLO11-seg + YOLO11-pose)`);
    }
    return true;
  } catch (e) { return false; }
}
async function startGpu() {
  if (process.env.EYE_GPU === '0') { gpu.status = 'off'; return; }
  const worker = path.join(ROOT, 'gpu_worker.py');
  if (!fs.existsSync(worker)) { gpu.status = 'missing'; return; }
  if (await pollGpu()) return; // already running externally
  const py = findPython();
  try {
    gpu.proc = spawn(py, ['-u', worker], { stdio: ['ignore', 'pipe', 'pipe'], env: { ...process.env, EYE_GPU_PORT: String(GPU_PORT) } });
  } catch (e) { gpu.status = 'error'; return; }
  gpu.proc.stdout.on('data', d => d.toString().trim().split('\n').forEach(l => l && console.log('  [gpu]', l)));
  gpu.proc.stderr.on('data', d => { const s = d.toString().trim(); if (s && /error|traceback|exception/i.test(s)) console.log('  [gpu!]', s.slice(0, 220)); });
  gpu.proc.on('exit', () => { gpu.proc = null; gpu.ready = false; if (gpu.status !== 'off') gpu.status = 'stopped'; });
}
setInterval(() => { if (gpu.status !== 'off' && gpu.status !== 'missing') pollGpu(); }, 2500);
const stopGpu = () => { if (gpu.proc) try { gpu.proc.kill(); } catch (e) {} };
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
    ips.forEach(x => console.log(`      https://${x.ip}:${HTTPS_PORT}/c      (${x.name})`));
    console.log(`  Phones will warn about the self-signed certificate → "Advanced" → "Proceed".`);
  }
  console.log(`\n  Simulator: OFF (only real phones). Turn it on from the dashboard to try http://localhost:${HTTP_PORT}/sim`);
  console.log(`  Public link: starting ngrok… (shown below and on the dashboard)`);
  console.log(`  GPU YOLO compute: starting local RTX/CUDA worker on :${GPU_PORT}…`);
  console.log(line + '\n');
  startGpu();
  startNgrok();
}, 300);
