// Session recorder: saves what the cameras send so a session can be replayed later with no phones
// (scripts/replay.js) or used to benchmark detection on another machine (scripts/bench.js --session).
//
// data/sessions/<YYYYMMDD-HHMMSS>/
//   session.json        start time, layout, EYE version
//   messages.jsonl      one line per camera message: { at (hub ms), cam, m (the message) }
//   frames/<cam>/<seq>.jpg   camera frames sent for detection (when frames are recorded)
'use strict';
const fs = require('fs');
const path = require('path');

class Recorder {
  constructor(root) { this.root = root; this.on = false; this.dir = null; this.out = null; this.n = 0; this.frames = 0; this.bytes = 0; }

  start(opts = {}) {
    if (this.on) this.stop();
    const d = new Date(), z = (v) => String(v).padStart(2, '0');
    const name = `${d.getFullYear()}${z(d.getMonth() + 1)}${z(d.getDate())}-${z(d.getHours())}${z(d.getMinutes())}${z(d.getSeconds())}`;
    this.dir = path.join(this.root, name);
    fs.mkdirSync(path.join(this.dir, 'frames'), { recursive: true });
    fs.writeFileSync(path.join(this.dir, 'session.json'), JSON.stringify({ started: Date.now(), layout: opts.layout || null,
      version: require('../package.json').version }, null, 2));
    this.out = fs.createWriteStream(path.join(this.dir, 'messages.jsonl'), { flags: 'a' });
    this.withFrames = opts.frames !== false;
    this.on = true; this.n = 0; this.frames = 0; this.bytes = 0; this.startedAt = Date.now();
    this.camDirs = new Set();
    return this.dir;
  }

  stop() {
    if (!this.on) return;
    this.on = false;
    try { this.out.end(); } catch (e) {}
    this.out = null;
  }

  msg(cam, m) {
    if (!this.on || !this.out) return;
    const line = JSON.stringify({ at: Date.now(), cam, m }) + '\n';
    this.bytes += line.length; this.n++;
    this.out.write(line);
  }

  frame(cam, seq, jpeg, header) {
    if (!this.on || !this.withFrames) return;
    const safe = String(cam).replace(/[^\w-]/g, '');
    const dir = path.join(this.dir, 'frames', safe);
    if (!this.camDirs.has(safe)) { fs.mkdirSync(dir, { recursive: true }); this.camDirs.add(safe); }
    const file = `${String(seq).padStart(7, '0')}.jpg`;
    fs.writeFile(path.join(dir, file), jpeg, () => {});
    this.frames++; this.bytes += jpeg.length;
    this.msg(cam, { type: 'frame', seq, ts: header && header.ts, file: `frames/${safe}/${file}` });
  }

  status() {
    return { on: this.on, dir: this.dir ? path.basename(this.dir) : null, messages: this.n, frames: this.frames,
      mb: +(this.bytes / 1e6).toFixed(1), secs: this.on ? Math.round((Date.now() - this.startedAt) / 1000) : 0 };
  }
}

module.exports = { Recorder };
