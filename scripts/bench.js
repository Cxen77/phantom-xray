#!/usr/bin/env node
// Detection latency benchmark: N virtual cameras send frames through the hub to the detection worker,
// exactly like phones do (binary frames on the WebSocket, one frame in flight per camera).
//
//   node scripts/bench.js                          4 cameras, 20 s, sample photos from Ultralytics
//   node scripts/bench.js --cams 8 --secs 30
//   node scripts/bench.js --session data/sessions/20261205-153000   use recorded camera frames
//   node scripts/bench.js --images a.jpg,b.jpg  --url ws://192.168.1.40:8080/ws
//
// Needs Node 22+ (built-in WebSocket) and a running hub (node server.js).
'use strict';
const fs = require('fs');
const path = require('path');

const args = Object.fromEntries(process.argv.slice(2).reduce((a, v, i, all) => {
  if (v.startsWith('--')) a.push([v.slice(2), all[i + 1] && !all[i + 1].startsWith('--') ? all[i + 1] : true]);
  return a;
}, []));
const CAMS = +(args.cams || 4), SECS = +(args.secs || 20), URL_ = args.url || 'ws://127.0.0.1:8080/ws';
const CONF = +(args.conf || 0.35);

if (typeof WebSocket === 'undefined') { console.error('Node 22 or newer is needed (built-in WebSocket). You have ' + process.version); process.exit(1); }

function findSamples() {
  if (args.images) return String(args.images).split(',').map(f => fs.readFileSync(f));
  if (args.session) {
    const dir = path.join(args.session, 'frames');
    const files = [];
    for (const cam of fs.readdirSync(dir)) for (const f of fs.readdirSync(path.join(dir, cam)).sort()) files.push(path.join(dir, cam, f));
    if (!files.length) throw new Error('no frames in ' + dir);
    return files.slice(0, 400).map(f => fs.readFileSync(f));
  }
  const roots = [path.join(__dirname, '..', '.venv')];
  for (const r of roots) {
    const hits = [];
    const walk = (d, depth) => { if (depth > 6 || hits.length) return; let es; try { es = fs.readdirSync(d, { withFileTypes: true }); } catch (e) { return; }
      for (const e of es) { const p = path.join(d, e.name); if (e.isDirectory()) { if (e.name === 'assets' && fs.existsSync(path.join(p, 'bus.jpg'))) { hits.push(p); return; } walk(p, depth + 1); } } };
    walk(r, 0);
    if (hits.length) return ['bus.jpg', 'zidane.jpg'].map(f => fs.readFileSync(path.join(hits[0], f)));
  }
  throw new Error('No sample images found. Pass --images a.jpg,b.jpg or --session <dir>.');
}

const pct = (a, p) => { if (!a.length) return NaN; const s = a.slice().sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(p * (s.length - 1) + 0.5))]; };
const fmt = (v) => (isFinite(v) ? v.toFixed(1) : '—').padStart(7);

async function camera(i, samples, until, out) {
  const ws = new WebSocket(URL_);
  ws.binaryType = 'arraybuffer';
  const id = `bench-${i}`;
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = () => rej(new Error('cannot connect to ' + URL_)); });
  ws.send(JSON.stringify({ type: 'hello', role: 'camera', id, name: 'BENCH-' + i }));
  let seq = 0, pending = null;
  ws.onclose = (e) => { if (Date.now() < until) console.error(`camera ${i}: connection closed early (${e.code})`); };
  ws.onmessage = (ev) => {
    if (typeof ev.data !== 'string') return;
    const m = JSON.parse(ev.data);
    if (m.type === 'det-result' && pending && m.seq === pending.seq) { const p = pending; pending = null; p.resolve(m); }
  };
  let k = i;
  const dbg = { i, seq: 0, stage: 'start', since: Date.now() };
  if (process.env.BENCH_DEBUG) (global.__dbg = global.__dbg || []).push(dbg);
  while (Date.now() < until) {
    const jpeg = samples[k++ % samples.length];
    const head = Buffer.from(JSON.stringify({ seq: ++seq, ts: Date.now(), conf: CONF, objects: false, outline: true }));
    const buf = Buffer.alloc(4 + head.length + jpeg.length);
    buf.writeUInt32LE(head.length, 0); head.copy(buf, 4); jpeg.copy(buf, 4 + head.length);
    const t0 = performance.now();
    dbg.seq = seq; dbg.stage = 'wait'; dbg.since = Date.now();
    const m = await new Promise((resolve) => {
      pending = { seq, resolve };
      const mySeq = seq;
      setTimeout(() => {
        if (pending && pending.seq === mySeq) { pending = null; resolve({ timeout: true }); }
      }, 10000);
      try { ws.send(buf); } catch (e) { if (process.env.BENCH_DEBUG) console.error(`cam ${i} send failed: ${e.message}`); }
    });
    dbg.stage = 'got'; dbg.since = Date.now();
    const rtt = performance.now() - t0;
    if (m.timeout) { out.timeouts++; continue; }
    if (!m.ready) { out.notReady++; await new Promise(r => setTimeout(r, 500)); continue; }
    if (m.dropped) { out.dropped++; continue; }
    out.frames++; out.rtt.push(rtt); out.people.push((m.dets || []).filter(d => d.cls === 'person').length);
    const t = m.timing || {};
    out.queue.push(t.queue); out.infer.push(t.infer); out.post.push(t.post); out.decode.push(t.decode); out.batch.push(m.batch || 1);
    if (m.seg) out.seg++;
    out.perCam[i] = (out.perCam[i] || 0) + 1;
  }
  if (process.env.BENCH_DEBUG) console.error(`camera ${i} done`);
  ws.close();
}

(async () => {
  const samples = findSamples();
  const info = await fetch(URL_.replace(/^ws/, 'http').replace(/\/ws$/, '/api/info')).then(r => r.json()).catch(() => null);
  if (info && info.gpu) console.log(`detector: ${info.gpu.device || '?'} · status ${info.gpu.status}`);
  console.log(`${CAMS} cameras · ${SECS} s · ${samples.length} distinct frames (${(samples.reduce((a, b) => a + b.length, 0) / samples.length / 1024).toFixed(0)} KB avg)`);
  const out = { frames: 0, dropped: 0, timeouts: 0, notReady: 0, seg: 0, rtt: [], queue: [], infer: [], post: [], decode: [], batch: [], people: [], perCam: {} };
  const start = Date.now(), until = start + SECS * 1000;
  if (process.env.BENCH_DEBUG) setInterval(() => console.error(JSON.stringify((global.__dbg || []).map(d => [d.i, d.seq, d.stage, Date.now() - d.since]))), 2000).unref();
  await Promise.all(Array.from({ length: CAMS }, (_, i) => camera(i, samples, until, out)));
  const secs = (Date.now() - start) / 1000;
  console.log('\n                      p50     p95     max');
  for (const k of ['rtt', 'queue', 'decode', 'infer', 'post', 'batch']) {
    const a = out[k].filter(isFinite);
    console.log(`${(k === 'rtt' ? 'send → result (ms)' : k === 'batch' ? 'frames per batch' : k + ' (ms)').padEnd(20)}${fmt(pct(a, 0.5))} ${fmt(pct(a, 0.95))} ${fmt(Math.max(...a))}`);
  }
  const per = Object.values(out.perCam).map(n => n / secs);
  console.log(`\nframes: ${out.frames} (${(out.frames / secs).toFixed(1)}/s total, ${per.length ? Math.min(...per).toFixed(1) : 0}–${per.length ? Math.max(...per).toFixed(1) : 0}/s per camera)`);
  console.log(`with segmentation: ${out.frames ? (100 * out.seg / out.frames).toFixed(0) : 0}% · people per frame (p50): ${pct(out.people, 0.5)}`);
  if (out.dropped || out.timeouts || out.notReady) console.log(`dropped ${out.dropped} · timeouts ${out.timeouts} · detector not ready ${out.notReady}`);
  const perP50 = per.length ? pct(per, 0.5) : 0;
  if (CAMS >= 4) console.log(`\ntarget (PLAN.md): ≥ 20 detections/s per camera with 4 cameras → ${perP50 >= 20 ? 'MET' : 'not met'} (${perP50.toFixed(1)}/s)`);
  else console.log(`\n(the PLAN.md target is measured with --cams 4)`);
  process.exit(0);
})().catch((e) => { console.error(e.message); process.exit(1); });
