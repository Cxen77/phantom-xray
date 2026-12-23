// The whole system on real recordings, without a phone:  node scripts/e2e.js data/bench/tum   (Node 22+, GPU worker, Edge or Chrome)
//
// Real: the phone page (camera.html, xr.js), the hub, the GPU worker, the room scan, every correction, the pictures and the true
// positions (motion capture, TUM RGB-D fr1_desk and fr1_desk2). Simulated: ARCore, i.e. the true motion plus drift (scripts/fake_arcore.js).
// 1. phone A scans the office   2. the hub builds the map   3. phone B, with its own unknown start, walks through another recording
// and has to find itself; it is compared with the truth on every frame. Errors are measured inside the map: the places of the scan
// pictures in the map are first laid over their true places (a turn about the vertical axis and a shift), because all phones share
// the map and where the whole of it lies in the motion-capture lab does not matter to them.
'use strict';
const fs = require('fs'), os = require('os'), path = require('path'), http = require('http');
const { spawn, execFileSync } = require('child_process');
const root = path.join(__dirname, '..'), tum = path.resolve(process.argv[2] || path.join(root, 'data', 'bench', 'tum'));
const sleep = (ms) => new Promise(r => setTimeout(r, ms));
const until = async (f, ms, what) => { const t = Date.now(); for (;;) { const v = await f(); if (v) return v; if (Date.now() - t > ms) throw new Error('timeout: ' + what); await sleep(200); } };
const py = path.join(root, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
const browser = [process.env.EYE_BROWSER, 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', 'C:/Program Files/Microsoft/Edge/Application/msedge.exe', 'C:/Program Files/Google/Chrome/Application/chrome.exe', '/usr/bin/google-chrome', '/usr/bin/chromium'].find(p => p && fs.existsSync(p));
const DEG = Math.PI / 180, DRIFT = { driftPos: 0.012, driftYaw: 0.12 * DEG };      // ARCore: about 1.2 % and 0.12 degrees per metre
const started = [];
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'eye-e2e-'));

/** Stop only what this script started (with children: the hub's worker, the browser's helpers). */
function cleanup() {
  for (const p of started) if (p.exitCode === null) { try { if (process.platform === 'win32') execFileSync('taskkill', ['/T', '/F', '/PID', String(p.pid)], { stdio: 'ignore' }); else p.kill(); } catch (e) {} }
  try { fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 5, retryDelay: 300 }); } catch (e) { console.log('left behind: ' + tmp); }
}

class Cdp {   // just enough of the browser's debugging protocol
  constructor(ws) { this.ws = ws; this.id = 0; this.wait = new Map(); ws.onmessage = (e) => { const m = JSON.parse(e.data), w = this.wait.get(m.id); if (w) { this.wait.delete(m.id); m.error ? w[1](new Error(m.error.message)) : w[0](m.result); } }; }
  static open(url) { return new Promise((res, rej) => { const ws = new WebSocket(url); ws.onopen = () => res(new Cdp(ws)); ws.onerror = rej; }); }
  send(method, params = {}, sessionId) { return new Promise((res, rej) => { const id = ++this.id; this.wait.set(id, [res, rej]); this.ws.send(JSON.stringify({ id, method, params, sessionId })); }); }
}
async function phone(cdp, base, name, fake) {
  const { targetId } = await cdp.send('Target.createTarget', { url: 'about:blank', newWindow: true, width: 640, height: 480 });
  const { sessionId } = await cdp.send('Target.attachToTarget', { targetId, flatten: true });
  const js = async (expression) => { const r = await cdp.send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true, userGesture: true }, sessionId); if (r.exceptionDetails) throw new Error(name + ': ' + (r.exceptionDetails.exception?.description || r.exceptionDetails.text)); return r.result.value; };
  await cdp.send('Page.enable', {}, sessionId);
  // every phone is another device: its own id
  await cdp.send('Page.addScriptToEvaluateOnNewDocument', { source: `try { localStorage.clear(); sessionStorage.clear(); } catch (e) {}\nwindow.FAKE = ${JSON.stringify(fake)};\n` + fs.readFileSync(path.join(__dirname, 'fake_arcore.js'), 'utf8') }, sessionId);
  await cdp.send('Page.navigate', { url: base + '/c?name=' + name }, sessionId);
  await until(() => js('typeof S !== "undefined" && window.fakeState && fakeState.ready').catch(() => false), 20000, name + ' page');
  await js('$("arBtn").click(); 1');
  return { js, id: await js('id'), close: () => cdp.send('Target.closeTarget', { targetId }) };
}
/** Turn about the vertical axis + shift that lays the scan pictures in the map over the true ones, from places (1.5 cm) and directions (0.5 degrees). */
function fit(M, T) {
  const P = M.map(f => f.C), Q = T.map(f => f.C);
  const mean = (v) => [0, 1, 2].map(k => v.reduce((s, p) => s + p[k], 0) / v.length), a = mean(P), b = mean(Q); let sn = 0, cs = 0;
  P.forEach((p, i) => { const x = p[0] - a[0], y = p[1] - a[1], u = Q[i][0] - b[0], v = Q[i][1] - b[1]; sn += (x * v - y * u) / 0.015 ** 2; cs += (x * u + y * v) / 0.015 ** 2;
    const W = (r, c) => [0, 1, 2].reduce((s, k) => s + T[i].R[k][r] * M[i].R[k][c], 0), w = 0.5 / (0.5 * DEG) ** 2;      // lab <- map, as this picture sees it
    sn += w * (W(1, 0) - W(0, 1)); cs += w * (W(0, 0) + W(1, 1)); });
  const th = Math.atan2(sn, cs), c = Math.cos(th), s = Math.sin(th), turn = (p) => [c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]], m = turn(a);
  return { turn, at: (p) => turn(p).map((v, k) => v - m[k] + b[k]) };
}
const gap = (a, b) => 100 * Math.hypot(...a.map((v, k) => v - b[k]));
const q = (v, p) => { const s = v.slice().sort((a, b) => a - b); return s.length ? s[Math.min(s.length - 1, Math.floor(p * s.length))] : NaN; };

async function main() {
  if (!browser) throw new Error('no Edge or Chrome found (set EYE_BROWSER)');
  try {   // this run plays in real time: answers that come late make the phone look worse than it is
    const [use, mem] = execFileSync('nvidia-smi', ['--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader,nounits'], { encoding: 'utf8' }).split(',').map(Number);
    if (use > 40 || mem > 4000) console.log(`NOTE: another program is using the graphics card (${use}%, ${mem} MB). The numbers below are not reliable.`);
  } catch (e) {}
  const pics = path.join(tmp, 'pics'), data = path.join(tmp, 'data'); fs.mkdirSync(pics); fs.mkdirSync(data);
  const GPU = 19000 + Math.floor(Math.random() * 500), HTTP = GPU + 1000, base = `http://localhost:${HTTP}`;
  const log = [];
  const run = (exe, args, env) => { const p = spawn(exe, args, { env: { ...process.env, ...env }, cwd: root }); started.push(p); p.stdout.on('data', d => log.push(...String(d).split('\n'))); p.stderr.on('data', d => log.push(...String(d).split('\n'))); return p; };
  // the pictures, the hub with its models and the browser get ready side by side
  const dump = new Promise((res, rej) => run(py, ['-I', path.join(__dirname, 'bench_reloc.py'), tum, 'dump', pics]).on('exit', c => c ? rej(new Error('preparing the recording failed: ' + log.slice(-3).join(' '))) : res()));
  run(process.execPath, ['server.js'], { HTTP_PORT: String(HTTP), HTTPS_PORT: String(HTTP + 1000), EYE_GPU_PORT: String(GPU), EYE_NGROK: '0', EYE_DATA: data });
  const files = http.createServer((req, res) => fs.readFile(path.join(pics, path.basename(req.url)), (e, b) => { res.writeHead(e ? 404 : 200, { 'Access-Control-Allow-Origin': '*' }); res.end(b); }));
  await new Promise(r => files.listen(0, '127.0.0.1', r));
  run(browser, ['--headless=new', '--remote-debugging-port=0', '--user-data-dir=' + path.join(tmp, 'profile'), '--no-first-run', '--no-default-browser-check', '--disable-extensions', '--disable-sync', '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows', '--window-size=640,480', 'about:blank']);
  const portFile = path.join(tmp, 'profile', 'DevToolsActivePort');
  const [port, wsPath] = (await until(() => { try { const t = fs.readFileSync(portFile, 'utf8').split('\n'); return t.length > 1 && t; } catch (e) { return null; } }, 30000, 'browser'));
  const cdp = await Cdp.open(`ws://127.0.0.1:${port.trim()}${wsPath.trim()}`);
  await dump;
  await until(() => fetch(base + '/api/info').then(r => r.json()).then(i => i.gpu && i.gpu.ready).catch(() => false), 120000, 'GPU worker');
  const viewer = new WebSocket(`ws://127.0.0.1:${HTTP}/ws`), seen = {};
  viewer.onmessage = (e) => { if (typeof e.data === 'string') { const m = JSON.parse(e.data); seen[m.type] = m; } };
  await new Promise(r => { viewer.onopen = r; }); viewer.send(JSON.stringify({ type: 'hello', role: 'viewer', id: 'e2e', name: 'e2e' }));

  const url = `http://127.0.0.1:${files.address().port}/`;
  const a = await phone(cdp, base, 'A', { url, seq: 'fr1_desk', yaw: 0, shift: [0, 0, 0], dir: [0.6, 0.2, -0.77], passes: 1, ...DRIFT });
  await until(() => a.js('!!(xr && xr.align)'), 15000, 'phone A on the map');
  viewer.send(JSON.stringify({ type: 'survey', action: 'start', cam: a.id }));
  await until(() => a.js('fakeState.done'), 90000, 'scan');
  const A = await a.js('({ walked: fakeState.walked, log: fakeState.log.slice(-1)[0], keys: fakeState.keys, errors: fakeState.errors })');
  const t0 = Date.now(); viewer.send(JSON.stringify({ type: 'survey', action: 'build' }));
  await until(() => seen['survey-status'] && seen['survey-status'].built, 120000, 'map');
  const s = seen['survey-status'];
  console.log(`scan: phone A walked ${A.walked.toFixed(1)} m and had drifted ${A.log.cm.toFixed(0)} cm at the end; ${s.frames} key images, ${s.points} points, built in ${((Date.now() - t0) / 1000).toFixed(0)} s`);
  await a.close();
  const scan = JSON.parse(execFileSync(py, ['-I', '-c', 'import sys, json, numpy; print(json.dumps([{"C": f["C"], "R": f["R"]} for f in json.loads(str(numpy.load(sys.argv[1], allow_pickle=False)["meta"]))["frames"]]))', path.join(data, 'survey', 'room.npz')], { encoding: 'utf8' }));
  if (scan.length !== A.keys.length) throw new Error(`${A.keys.length} scan pictures taken, ${scan.length} in the map`);
  const lab = fit(scan, A.keys);
  console.log(`the map is off by, cm (inside the map):    median ${q(scan.map((p, i) => gap(lab.at(p.C), A.keys[i].C)), 0.5).toFixed(1)}, worst ${q(scan.map((p, i) => gap(lab.at(p.C), A.keys[i].C)), 1).toFixed(1)}`);

  const b = await phone(cdp, base, 'B', { url, seq: 'fr1_desk2', yaw: 1.2, shift: [3, 0.35, -2], dir: [-0.5, 0.1, 0.86], passes: 2, ...DRIFT });
  await until(() => b.js('fakeState.done'), 120000, 'walk');
  const B = await b.js('({ walked: fakeState.walked, frames: fakeState.frames, log: fakeState.log, errors: fakeState.errors, moves: xr.vioFixes })');
  for (const r of B.log) {
    r.lab = r.cm; r.cm = gap(lab.at(r.C), r.TC); r.once = r.once && gap(lab.at(r.once), r.TC);
    const rows = r.R.map(lab.turn);                                     // the camera's axes, from the map into the lab
    const tr = rows.reduce((s, v, i) => s + v[0] * r.TR[i][0] + v[1] * r.TR[i][1] + v[2] * r.TR[i][2], 0);
    r.deg = Math.acos(Math.max(-1, Math.min(1, (tr - 1) / 2))) / DEG;
    const ahead = (C, z) => C.map((v, k) => v + 4 * z[k]);
    r.far = gap(ahead(lab.at(r.C), rows[2]), ahead(r.TC, r.TR[2]));
  }
  const L = B.log, last = L.filter(r => r.w > B.walked / 2), fmt = (v) => `median ${q(v, 0.5).toFixed(1)}, 95% ${q(v, 0.95).toFixed(1)}, worst ${q(v, 1).toFixed(0)}`;
  const st = (await fetch(base + '/api/stats').then(r => r.json())).stats;
  console.log(`phone B walked ${B.walked.toFixed(1)} m; on the map for ${(100 * L.length / B.frames).toFixed(0)}% of the frames (first after ${(L.length ? L[0].w : NaN).toFixed(1)} m)`);
  console.log(`  position error, cm:                      ${fmt(L.map(r => r.cm))}`);
  console.log(`  direction error, degrees:                ${fmt(L.map(r => r.deg))}`);
  console.log(`  a point 4 m ahead is drawn off by, cm:   ${fmt(L.map(r => r.far))}`);
  console.log(`  position in the lab's own axes, cm:      ${fmt(L.map(r => r.lab))}`);
  console.log(`  second half of the walk, cm:             ${fmt(last.map(r => r.cm))}`);
  console.log(`  same, had it been placed only once, cm:  ${fmt(last.filter(r => r.once != null).map(r => r.once))}`);
  console.log(`  what the phone itself claims, cm:        ${fmt(L.filter(r => r.q != null).map(r => r.q))}`);
  console.log(`  drift the hub recorded, cm:              ${st.refind_cm ? `median ${st.refind_cm.p50}, 95% ${st.refind_cm.p95} (${st.refind_cm.n} times)` : 'none'}; false moves removed: ${B.moves}`);
  const errs = [...(A.errors || []), ...(B.errors || [])], bad = log.filter(l => /gpu!|Traceback|marker map:/.test(l));
  if (errs.length) console.log('errors in the page:\n' + [...new Set(errs)].slice(0, 5).join('\n'));
  if (bad.length) console.log('errors in the hub:\n' + bad.slice(0, 8).join('\n'));
  const ok = L.length > 0.8 * B.frames && q(L.map(r => r.cm), 0.5) < 10 && !errs.length && !bad.length;
  console.log(ok ? '\nend-to-end run passed' : '\nend-to-end run FAILED');
  if (process.argv.includes('log')) fs.writeFileSync(path.join(os.tmpdir(), 'eye-e2e-log.json'), JSON.stringify(L));
  return ok ? 0 : 1;
}
main().then((c) => { cleanup(); process.exit(c); }, (e) => { console.error(String(e.stack || e)); cleanup(); process.exit(1); });
