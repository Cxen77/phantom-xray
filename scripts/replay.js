#!/usr/bin/env node
// Replay a recorded session through a running hub, with no phones: every recorded camera reconnects
// and re-sends its pose and detection messages with the original timing. Use it to test fusion,
// the dashboard and the x-ray drawing (open a phone page or the dashboard while it runs).
//
//   node scripts/replay.js data/sessions/20261205-153000
//   node scripts/replay.js <dir> --speed 2 --loop --url ws://127.0.0.1:8080/ws
//
// Needs Node 22+ (built-in WebSocket).
'use strict';
const fs = require('fs');
const path = require('path');

const argv = process.argv.slice(2);
const dir = argv.find(a => !a.startsWith('--'));
const opt = (k, d) => { const i = argv.indexOf('--' + k); return i < 0 ? d : (argv[i + 1] && !argv[i + 1].startsWith('--') ? argv[i + 1] : true); };
const SPEED = +opt('speed', 1), LOOP = !!opt('loop', false), URL_ = opt('url', 'ws://127.0.0.1:8080/ws');
if (!dir) { console.error('usage: node scripts/replay.js <session dir> [--speed 1] [--loop] [--url ws://host:8080/ws]'); process.exit(1); }
if (typeof WebSocket === 'undefined') { console.error('Node 22 or newer is needed (built-in WebSocket).'); process.exit(1); }

const lines = fs.readFileSync(path.join(dir, 'messages.jsonl'), 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l));
const events = lines.filter(e => e.m && ['hello', 'pose', 'dets', 'bye'].includes(e.m.type));
if (!events.length) { console.error('no camera messages in this session'); process.exit(1); }
const t0 = events[0].at;
console.log(`${events.length} messages from ${new Set(events.map(e => e.cam)).size} camera(s), ${((events[events.length - 1].at - t0) / 1000).toFixed(1)} s`);

const sockets = new Map();
async function sock(cam, hello) {
  let s = sockets.get(cam);
  if (s && s.readyState === 1) return s;
  s = new WebSocket(URL_);
  sockets.set(cam, s);
  await new Promise((res, rej) => { s.onopen = res; s.onerror = () => rej(new Error('cannot connect to ' + URL_)); });
  s.send(JSON.stringify({ ...(hello || { type: 'hello', role: 'camera', name: cam }), type: 'hello', role: 'camera', id: 'replay-' + cam }));
  return s;
}

async function playOnce() {
  const start = Date.now();
  const hellos = new Map(events.filter(e => e.m.type === 'hello').map(e => [e.cam, e.m]));
  for (const e of events) {
    const due = start + (e.at - t0) / SPEED;
    const wait = due - Date.now();
    if (wait > 0) await new Promise(r => setTimeout(r, wait));
    if (e.m.type === 'bye') { const s = sockets.get(e.cam); if (s) { s.close(); sockets.delete(e.cam); } continue; }
    const s = await sock(e.cam, hellos.get(e.cam));
    if (e.m.type === 'hello') continue;
    const m = { ...e.m };
    // capture times were in the old hub clock: move them to now, keeping their offset from arrival
    if (m.type === 'dets' && isFinite(m.t)) m.t = Date.now() - (e.at - m.t) / SPEED;
    if (m.type === 'dets') delete m.lat;
    if (m.type === 'pose') delete m.e2e;
    s.send(JSON.stringify(m));
  }
}

(async () => {
  do { await playOnce(); console.log('replay finished'); } while (LOOP);
  for (const s of sockets.values()) s.close();
  setTimeout(() => process.exit(0), 300);
})().catch((e) => { console.error(e.message); process.exit(1); });
