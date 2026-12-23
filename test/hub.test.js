// Run: node test/hub.test.js   (Node 22+ for the WebSocket client part; older Node runs the unit part only)
// Starts the real hub (server.js) against a fake detection worker and checks the camera -> detector ->
// fusion -> world path, latency stats, shape versioning and the coasting track life cycle.
'use strict';
const fs = require('fs');
const http = require('http');
const path = require('path');
const { spawn } = require('child_process');
const { Fusion } = require('../lib/fusion');
const { Rolling } = require('../lib/stats');

let fails = 0;
const ok = (cond, msg) => { console.log((cond ? 'PASS ' : 'FAIL ') + msg); if (!cond) fails++; };
const sleep = (ms) => new Promise(r => setTimeout(r, ms));

// ---------------------------------------------------------------- unit: stats
const r = new Rolling(100);
for (let i = 1; i <= 100; i++) r.add(i);
const s = r.summary();
ok(s.p50 === 51 && s.p95 === 95 && s.max === 100, `rolling stats p50/p95/max (${s.p50}/${s.p95}/${s.max})`);

// ---------------------------------------------------------------- unit: the QR code must lead to an address phones can reach
{
  const v4 = (address, mac) => [{ family: 'IPv4', internal: false, address, mac }];
  const ips = require('../lib/lan').lanIPs({ 'Ethernet 2': v4('192.168.56.1', '0a:00:27:00:00:0c'), 'vEthernet (WSL)': v4('172.20.0.1', '00:15:5d:01:02:03'), Bluetooth: v4('169.254.0.2', 'a0:00:00:00:00:01'),
    'Wi-Fi': v4('192.168.1.31', 'a0:00:00:00:00:02'), Ethernet: v4('10.0.0.5', 'a0:00:00:00:00:03') });
  ok(ips.map(x => x.ip).join() === '192.168.1.31,10.0.0.5,192.168.56.1,172.20.0.1', `Wi-Fi first, virtual network cards last (${ips.map(x => x.ip).join(', ')})`);
}

// ---------------------------------------------------------------- unit: coasting life cycle
{
  const f = new Fusion();
  const det = (x) => [{ cls: 'person', x, y: 2, h: 1.7, w: 0.5 }];
  for (let k = 0; k < 4; k++) f.ingest('camA', det(1 + k * 0.05), 1000 + k * 100);
  let snap = f.snapshot(1400);
  ok(snap.length === 1 && !snap[0].coast && snap[0].seenBy[0] === 'camA', 'confirmed track is live while seen');
  snap = f.snapshot(1300 + 3000);
  ok(snap.length === 1 && snap[0].coast && snap[0].lastBy === 'camA' && snap[0].seenBy.length === 0,
    `unseen confirmed track is kept as coasting "last seen" (stale ${snap[0] && snap[0].stale} ms)`);
  ok(snap[0] && snap[0].unc > 0.5, `coasting uncertainty grows (${snap[0] && snap[0].unc} m)`);
  // the person re-appears in another camera 1.3 m away -> same id, not a new track
  const id0 = snap[0].id;
  for (let k = 0; k < 3; k++) f.ingest('camB', [{ cls: 'person', x: 2.5, y: 2.3, h: 1.7, w: 0.5 }], 4400 + k * 100);
  snap = f.snapshot(4700);
  ok(snap.length === 1 && snap[0].id === id0 && !snap[0].coast, `re-appearing person keeps id T${id0} (got ${snap.map(t => 'T' + t.id).join(',')})`);
  ok(f.snapshot(4600 + 9000).length === 0, 'coasting track is dropped after 8 s');
  const g = new Fusion();
  g.ingest('camA', det(1), 1000);
  ok(g.snapshot(1000).length === 0 && g.snapshot(3000).length === 0 && g.tracks.size === 0, 'a single false detection never shows and is dropped fast');
}

// ---------------------------------------------------------------- WebSocket library: binary messages of every size class
async function wsStress() {
  const WS = require('../lib/ws');
  const srv = http.createServer();
  let got = 0, bad = 0, serverClosed = 0;
  WS.attach(srv, '/ws', (ws) => {
    ws.on('message', (d, bin) => { if (!bin) return; got++; if (d.readUInt32LE(0) !== d.length || d[d.length - 1] !== (d.length & 255)) bad++; ws.send(JSON.stringify({ n: d.length })); });
    ws.on('close', () => serverClosed++);
  });
  await new Promise(r => srv.listen(0, '127.0.0.1', r));
  const ws = new WebSocket(`ws://127.0.0.1:${srv.address().port}/ws`);
  await new Promise(r => { ws.onopen = r; });
  let replies = 0; ws.onmessage = () => replies++;
  const sizes = [8, 125, 126, 127, 65535, 65536, 70000, 137419, 300000];
  for (let i = 0; i < 300; i++) { const n = sizes[i % sizes.length] + (i % 5); const b = Buffer.alloc(n, i & 255); b.writeUInt32LE(n, 0); b[n - 1] = n & 255; ws.send(b); }
  for (let i = 0; i < 100 && replies < 300; i++) await sleep(30);
  ok(got === 300 && bad === 0 && replies === 300 && serverClosed === 0, `300 binary messages (8 B – 300 KB) arrive intact (${got} got, ${bad} corrupt)`);
  let code = null; ws.onclose = (e) => { code = e.code; }; ws.close(1000);
  for (let i = 0; i < 50 && code === null; i++) await sleep(10);
  ok(code === 1000, `close handshake echoes the code (${code})`);
  srv.close();
}

// ---------------------------------------------------------------- integration: real hub + fake worker
async function integration() {
  if (typeof WebSocket === 'undefined') { console.log('SKIP hub integration (needs Node 22+ WebSocket)'); return; }
  await wsStress();
  const GPU_PORT = 18765 + Math.floor(Math.random() * 500), HTTP_PORT = GPU_PORT + 1000, HTTPS_PORT = GPU_PORT + 2000;
  let detectCalls = 0;
  const surveyCalls = [];
  const fakeSurvey = { frames: 0, points: 0, built: false };
  const fake = http.createServer((req, res) => {
    if (req.url === '/health') { res.end(JSON.stringify({ ready: true, device: 'fake', ms_ema: 1, survey: fakeSurvey })); return; }
    const parts = []; req.on('data', d => parts.push(d));
    req.on('end', () => {
      const u = new URL(req.url, 'http://x');
      if (u.pathname !== '/detect') {
        surveyCalls.push({ path: u.pathname, q: Object.fromEntries(u.searchParams), len: Buffer.concat(parts).length });
        if (u.pathname === '/survey/frame') { fakeSurvey.frames++; res.end(JSON.stringify({ features: 900, points: 300, ...fakeSurvey })); }
        else if (u.pathname === '/survey/build') { fakeSurvey.points = 4000; fakeSurvey.built = true; res.end(JSON.stringify({ frames: fakeSurvey.frames, pairs: 3, points: 4000, secs: 0.1 })); }
        else if (u.pathname === '/reloc') res.end(JSON.stringify({ R: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], C: [1, 2, 1.5], fov: 70, K: [400, 400, 320, 240], inliers: 120, rms: 0.8, matches: 130, ms: 40, w: 640, h: 480 }));
        else res.end('{}');
        return;
      }
      detectCalls++;
      const body = Buffer.concat(parts);
      res.end(JSON.stringify({ ready: true, device: 'fake', w: 640, h: 360, ms: 2, batch: 1, seg: true, timing: { queue: 0.1, decode: 0.5, infer: 2, post: 0.3 },
        dets: [{ cls: 'person', score: 0.9, bbox: [100, 50, 80, 250], kp: null, outline: null, foot: [140, 300], echo: body.length }] }));
    });
  });
  await new Promise(r => fake.listen(GPU_PORT, '127.0.0.1', r));
  const dataDir = fs.mkdtempSync(path.join(require('os').tmpdir(), 'eye-hub-test-'));   // never your real layout
  const hub = spawn(process.execPath, [path.join(__dirname, '..', 'server.js')], {
    env: { ...process.env, HTTP_PORT: String(HTTP_PORT), HTTPS_PORT: String(HTTPS_PORT), EYE_GPU_PORT: String(GPU_PORT), EYE_NGROK: '0', EYE_LOG: '0', EYE_DATA: dataDir }, stdio: 'ignore' });
  try {
    let up = false;
    for (let i = 0; i < 50 && !up; i++) { await sleep(100); up = await fetch(`http://127.0.0.1:${HTTP_PORT}/api/info`).then(r => r.ok).catch(() => false); }
    ok(up, 'hub starts');
    await sleep(400); // let the hub see the fake worker's health
    const open = (id, role) => new Promise((res, rej) => {
      const ws = new WebSocket(`ws://127.0.0.1:${HTTP_PORT}/ws`); ws.binaryType = 'arraybuffer';
      ws.msgs = []; ws.onmessage = (e) => { if (typeof e.data === 'string') ws.msgs.push(JSON.parse(e.data)); };
      ws.onopen = () => { ws.send(JSON.stringify({ type: 'hello', role, id, name: id })); res(ws); }; ws.onerror = rej;
    });
    const cam = await open('camT', 'camera'), viewer = await open('viewT', 'viewer');
    await sleep(150);

    // binary frame -> det-result
    const jpeg = Buffer.alloc(5000, 7);
    const head = Buffer.from(JSON.stringify({ seq: 42, ts: Date.now(), conf: 0.4, outline: true }));
    const buf = Buffer.alloc(4 + head.length + jpeg.length); buf.writeUInt32LE(head.length, 0); head.copy(buf, 4); jpeg.copy(buf, 4 + head.length);
    cam.send(buf);
    let res = null;
    for (let i = 0; i < 40 && !res; i++) { await sleep(25); res = cam.msgs.find(m => m.type === 'det-result'); }
    ok(res && res.seq === 42 && res.dets.length === 1 && res.dets[0].echo === 5000, `binary frame reaches the worker intact and the result comes back (seq ${res && res.seq})`);
    ok(res && res.hub && isFinite(res.hub.total) && res.timing && res.timing.infer === 2, 'result carries hub and worker timings');
    // malformed frame is ignored, hub keeps running
    cam.send(Buffer.from([255, 255, 255, 255, 1, 2, 3, 4]));

    // pose + dets -> world track for the viewer, sent quickly
    cam.send(JSON.stringify({ type: 'pose', pose: { C: [0, 0, 1.5], yaw: 1.57, pitch: -0.1, fov: 68, hfov: 1.2, err: 0, foot: [] } }));
    await sleep(50);
    viewer.msgs.length = 0;
    const ol = [[0.2, 0], [0.8, 0], [0.5, 1], [0.3, 0.5], [0.7, 0.5], [0.5, 0.2], [0.4, 0.9]];
    for (let k = 0; k < 3; k++) {
      cam.send(JSON.stringify({ type: 'dets', t: Date.now(), lat: { rtt: 30, encode: 4 }, items: [{ cls: 'person', score: 0.9, x: 1, y: 3 + k * 0.02, h: 1.7, w: 0.5, dist: 3, ol }] }));
      await sleep(40);
    }
    const tSent = Date.now();
    let w = null;
    for (let i = 0; i < 40 && !w; i++) { await sleep(10); w = viewer.msgs.filter(m => m.type === 'world' && m.tracks.length).pop(); }
    ok(w && w.tracks[0].seenBy.includes('camT') && isFinite(w.tracks[0].tm), 'viewer receives the fused track with its capture time');
    ok(w && Date.now() - tSent < 150, `world update arrives soon after detections (${w ? Date.now() - tSent : '—'} ms)`);
    await sleep(300);
    const worlds = viewer.msgs.filter(m => m.type === 'world' && m.tracks.length);
    const withShape = worlds.filter(m => m.tracks[0].shape).length, withSv = worlds.filter(m => m.tracks[0].sv != null).length;
    ok(withShape >= 1 && withShape < worlds.length && withSv === worlds.length, `unchanged outline is not resent every update (${withShape} of ${worlds.length} carry it)`);
    ok(worlds.some(m => !m.cams), 'camera list is not sent with every update');

    const st = await fetch(`http://127.0.0.1:${HTTP_PORT}/api/stats`).then(r => r.json());
    ok(st.stats.infer && st.stats.cam_rtt && st.stats.capture_to_hub, `latency stats collected (${Object.keys(st.stats).join(', ')})`);
    // a carried AR device reports its own position: its wearer is on the map with no camera seeing them
    const ar = await open('arT', 'camera');
    for (let k = 0; k < 4; k++) { ar.send(JSON.stringify({ type: 'pose', ar: true, worn: true, anchor: false, t: Date.now(), loc: [k * 0.1, 0, 1.4], pose: { C: [6 + k * 0.1, 6, 1.4], yaw: 0, pitch: 0, fov: 68 } })); await sleep(60); }
    const wSelf = viewer.msgs.filter(m => m.type === 'world').pop();
    const me = wSelf && wSelf.tracks.find(t => t.self === 'arT');
    ok(me && Math.abs(me.x - 6.3) < 0.2 && me.seenBy.length === 0, 'a carried device puts its wearer on the shared map (seen by no camera)');

    // access control: requests that come through a tunnel or from another machine need the join token
    const info = await fetch(`http://127.0.0.1:${HTTP_PORT}/api/info`).then(r => r.json());
    const far = { headers: { 'x-forwarded-for': '203.0.113.9' } };
    const noTok = await fetch(`http://127.0.0.1:${HTTP_PORT}/api/stats`, far).then(r => r.status);
    const withTok = await fetch(`http://127.0.0.1:${HTTP_PORT}/api/stats?k=${info.token}`, far).then(r => r.status);
    const badTok = await fetch(`http://127.0.0.1:${HTTP_PORT}/api/stats?k=wrongtoken123`, far).then(r => r.status);
    const farInfo = await fetch(`http://127.0.0.1:${HTTP_PORT}/api/info`, far).then(r => r.json());
    ok(info.token && noTok === 403 && badTok === 403 && withTok === 200 && !farInfo.token, `join token is required from outside (${noTok}/${badTok}/${withTok}) and never handed out`);
    // latest camera JPEG relay (/api/frame): gated by join token and returns the uploaded JPEG frame
    const frDeny = await fetch(`http://127.0.0.1:${HTTP_PORT}/api/frame?id=camT`, far).then(r => r.status);
    const frOk = await fetch(`http://127.0.0.1:${HTTP_PORT}/api/frame?id=camT&k=${info.token}`, far);
    const frBytes = Buffer.from(await frOk.arrayBuffer());
    ok(frDeny === 403 && frOk.status === 200 && frBytes.length === 5000, `live frame relay enforces token and returns latest frame (${frDeny}/${frOk.status}, ${frBytes.length} B)`);
    const logDeny = await fetch(`http://127.0.0.1:${HTTP_PORT}/api/logs`, far).then(r => r.status);
    const logOk = await fetch(`http://127.0.0.1:${HTTP_PORT}/api/logs?k=${info.token}&n=50`, far).then(r => r.json());
    ok(logDeny === 403 && Array.isArray(logOk.entries) && logOk.entries.length >= 2, `diagnostic log API enforces token and captures events (${logOk.entries && logOk.entries.length} entries)`);
    const health = await fetch(`http://127.0.0.1:${HTTP_PORT}/health`).then(r => r.json());
    ok(health.ok && health.cameras === 2 && health.tracks >= 1, `health page reports the hub state (${health.cameras} cameras, ${health.tracks} tracks)`);
    // junk and oversized input does not break the hub
    cam.send(JSON.stringify({ type: 'dets', t: 'x', items: [{ x: 'a' }, null, { cls: 'person', x: 1e9, y: 0 }, { cls: 'person', x: 1, y: 3, kp: new Array(500).fill([0, 0, 0]) }] }));
    cam.send('{not json'); await sleep(80);
    ok(await fetch(`http://127.0.0.1:${HTTP_PORT}/health`).then(r => r.ok), 'junk input is ignored');
    // survey walk: the dashboard picks the AR phone, its key images reach the worker with their pose, the map is built,
    // and then another camera asks where it is and gets the answer back
    const frameOf = (h, n) => { const hd = Buffer.from(JSON.stringify(h)); const b = Buffer.alloc(4 + hd.length + n, 1); b.writeUInt32LE(hd.length, 0); hd.copy(b, 4); return b; };
    const K = [400, 400, 320, 240], R = [1, 0, 0, 0, 1, 0, 0, 0, 1];
    ar.msgs.length = 0;
    ar.send(frameOf({ kind: 'survey', K, R, C: [0, 0, 1.4] }, 3000)); await sleep(80);
    ok(!surveyCalls.length, 'key images are ignored unless a survey walk was started');
    viewer.send(JSON.stringify({ type: 'survey', action: 'start', cam: 'arT' })); await sleep(80);
    ok(ar.msgs.some(m => m.type === 'survey' && m.on), 'the chosen AR phone is told to start the survey walk');
    for (let k = 0; k < 3; k++) { ar.send(frameOf({ kind: 'survey', K, R, C: [k * 0.4, 0, 1.4] }, 3000)); await sleep(60); }
    const fr = surveyCalls.filter(c => c.path === '/survey/frame');
    ok(fr.length === 3 && fr[2].len === 3000 && fr[2].q.C.startsWith('0.8000,') && fr[2].q.K === '400.000,400.000,320.000,240.000',
      `key images reach the worker with their pose (${fr.length})`);
    ok(ar.msgs.filter(m => m.type === 'survey-ack').length === 3, 'the survey phone gets a reply for each key image');
    viewer.msgs.length = 0; cam.msgs.length = 0;
    viewer.send(JSON.stringify({ type: 'survey', action: 'build' }));
    let st2 = null;
    for (let i = 0; i < 30; i++) { await sleep(30); st2 = viewer.msgs.filter(m => m.type === 'survey-status').pop(); if (st2 && st2.built) break; }
    ok(st2 && st2.built && st2.points === 4000 && !st2.collecting, 'finishing the walk builds the map and the dashboard shows it');
    ok(cam.msgs.some(m => m.type === 'map-ready' && m.ready), 'cameras are told a survey map exists');
    cam.send(frameOf({ kind: 'reloc', req: 7, fov: 68 }, 4000));
    let rr = null;
    for (let i = 0; i < 30 && !rr; i++) { await sleep(25); rr = cam.msgs.find(m => m.type === 'reloc-result'); }
    ok(rr && rr.req === 7 && rr.C[1] === 2 && rr.inliers === 120 && surveyCalls.find(c => c.path === '/reloc').q.fov === '68.0',
      'a camera asks the map where it is and gets its pose back');
    viewer.send(JSON.stringify({ type: 'survey', action: 'start', cam: 'camT' })); await sleep(60);
    ok(!cam.msgs.some(m => m.type === 'survey' && m.on), 'a phone that is not in AR mode cannot be the survey phone');
    cam.send(JSON.stringify({ type: 'survey', action: 'clear' })); await sleep(60);
    ok(!surveyCalls.some(c => c.path === '/survey/clear'), 'cameras cannot clear the survey map (dashboard only)');
    ar.close();
    cam.close();
    // clear survey map as dashboard, then verify first AR phone still receives ar-auto-origin even with floor points present
    viewer.msgs.length = 0;
    viewer.send(JSON.stringify({ type: 'survey', action: 'clear' }));
    let cleared = false;
    for (let i = 0; i < 30 && !cleared; i++) {
      await sleep(20);
      cleared = viewer.msgs.some(m => m.type === 'survey-status' && !m.built);
    }
    viewer.send(JSON.stringify({ type: 'layout', layout: { points: [{ name: 'A', x: 0, y: 0 }, { name: 'B', x: 2, y: 0 }], walls: [], markers: [], floors: [{ name: 'Ground', z: 0 }] } }));
    await sleep(50);
    const arFirst = await open('arFirst', 'camera');
    arFirst.send(JSON.stringify({ type: 'pose', ar: true, worn: true, anchor: false, pose: null }));
    let autoMsg = null;
    for (let i = 0; i < 30 && !autoMsg; i++) { await sleep(20); autoMsg = arFirst.msgs.find(m => m.type === 'ar-auto-origin'); }
    ok(!!autoMsg, 'first AR phone receives ar-auto-origin even when default floor points exist');

    // markers place themselves: the origin phone stands at (1, 2) turned by 90 degrees and looks at marker 5 on the wall
    const see = (n) => { for (let k = 0; k < n; k++) arFirst.send(JSON.stringify({ type: 'markers-seen', epoch: 1, odo: 0.01 * k, q: [0.01 * k, 0, 1.4], floor: 0,
      align: { theta: Math.PI / 2, b: [1, 2, 0] }, items: [{ id: 5, d: [2 - 0.01 * k, 0.5, 0.1], yaw: 180, mount: 'wall', size: 0.15, sp: 0.02, st: 0.01 }] })); };
    viewer.msgs.length = 0; arFirst.msgs.length = 0; see(8);
    const placed = (c) => c.msgs.filter(m => m.type === 'layout').map(m => m.layout.markers.find(k => k.id === 5)).filter(Boolean).pop();
    let mk = null;
    for (let i = 0; i < 80 && !mk; i++) { await sleep(40); mk = placed(viewer); }
    ok(mk && mk.auto && Math.hypot(mk.x - 0.5, mk.y - 4, mk.z - 1.5) < 0.02 && Math.abs(mk.yaw + 90) < 1, `a marker nobody measured is put on the map (${mk && [mk.x, mk.y, mk.z, mk.yaw].join(', ')}, true 0.5, 4, 1.5, -90)`);
    ok(placed(arFirst), 'the phones get it too');
    const lay = (markers) => viewer.send(JSON.stringify({ type: 'layout', layout: { points: [], walls: [], markers, floors: [{ name: 'Ground', z: 0 }], markerSize: 0.2 } }));
    viewer.msgs.length = 0; lay([{ ...mk, x: +mk.x.toFixed(4) }]); await sleep(80);
    ok(placed(viewer) && placed(viewer).auto && viewer.msgs.find(m => m.type === 'layout').layout.markerSize === 0.2, 'saving the dashboard tables keeps it automatic, and stores the sheet size');
    viewer.msgs.length = 0; lay([{ ...mk, x: 3 }]); await sleep(80);
    ok(placed(viewer) && placed(viewer).x === 3 && !placed(viewer).auto, 'a position you type yourself wins');
    arFirst.send(JSON.stringify({ type: 'markers-seen', odo: 'x', q: null, items: [null, { id: 1e9 }] }));   // junk

    // drift found on seeing something again
    arFirst.send(JSON.stringify({ type: 'refind', cm: 7.5, deg: 0.4, walked: 12, src: 'marker' })); arFirst.send(JSON.stringify({ type: 'refind', cm: null, deg: 1 })); await sleep(60);
    const rf = (await fetch(`http://127.0.0.1:${HTTP_PORT}/api/stats`).then(r => r.json())).stats.refind_cm;
    ok(rf && rf.n === 1 && rf.p50 === 7.5, 'measured drift is collected');

    // accuracy check: two phones aim at one spot, the second one's map is 10 cm too high
    const arB = await open('arB', 'camera'); await sleep(40);
    const spot = [2, 3, 1.5], aimFrom = (ws, C, up = 0) => ws.send(JSON.stringify({ type: 'aim', target: 1, C: [C[0], C[1], C[2] + up], d: spot.map((v, i) => v - C[i]) }));
    aimFrom(arB, [0, 0, 1.5]); await sleep(40);
    arB.msgs.length = 0; viewer.msgs.length = 0; viewer.send(JSON.stringify({ type: 'aim-test', action: 'start' })); await sleep(60);
    ok(arB.msgs.some(m => m.type === 'aim-target' && m.on && m.target === 1 && m.mine === 0), 'phones are asked to aim, and aims from before do not count');
    aimFrom(arFirst, [0, 0, 1.5]); aimFrom(arFirst, [3, 0, 1.5]); aimFrom(arB, [4, 1, 1.5], 0.1); aimFrom(arB, [0, 1, 1.5], 0.1); await sleep(80);
    const am = viewer.msgs.filter(m => m.type === 'aim-status').pop();
    ok(am && am.between && am.between.n === 4 && Math.abs(am.between.median - 10) < 0.5 && Math.abs(am.spots[0].rows[0].height - 10) < 0.5, `the accuracy check reports the 10 cm (${am && am.between && am.between.median} cm)`);
    arB.send(JSON.stringify({ type: 'aim-test', action: 'stop' })); await sleep(40);
    ok(!viewer.msgs.some(m => m.type === 'aim-status' && !m.on), 'only the dashboard can end it');
    arB.close();
    arFirst.close();
    viewer.close();
  } finally {
    hub.kill(); fake.close();
    await new Promise(r => { if (hub.exitCode !== null || hub.signalCode) r(); else hub.once('exit', r); });
    try { fs.rmSync(dataDir, { recursive: true, force: true }); } catch (e) {}
  }
}

integration().then(() => {
  console.log(fails ? `\n${fails} FAILED` : '\nall hub tests passed');
  process.exit(fails ? 1 : 0);
}).catch((e) => { console.error(e); process.exit(1); });
