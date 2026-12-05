// Lightweight rolling JSONL diagnostic logger for poses, detections, fusion events and alignment.
// Keeps recent entries in memory for GET /api/logs and appends to data/logs/eye.log.jsonl.
'use strict';
const fs = require('fs');
const path = require('path');

class DiagLog {
  constructor(dir, opts = {}) {
    this.dir = dir;
    this.file = path.join(dir, 'eye.log.jsonl');
    this.prevFile = path.join(dir, 'eye.log.1.jsonl');
    this.maxBytes = opts.maxBytes || 4 * 1024 * 1024;
    this.keepMem = opts.keepMem || 400;
    this.mem = [];
    this.lastPoseT = new Map();
    this.lastDetsT = new Map();
    this.lastDetsPos = new Map();
    this.bytes = 0;
    this.enabled = opts.enabled !== false;
    if (this.enabled) {
      try {
        fs.mkdirSync(dir, { recursive: true });
        if (fs.existsSync(this.file)) this.bytes = fs.statSync(this.file).size;
      } catch (e) { this.enabled = false; }
    }
  }

  _rotateIfNeeded(addBytes) {
    if (this.bytes + addBytes <= this.maxBytes) return;
    try {
      if (fs.existsSync(this.prevFile)) fs.unlinkSync(this.prevFile);
      if (fs.existsSync(this.file)) fs.renameSync(this.file, this.prevFile);
      this.bytes = 0;
    } catch (e) {}
  }

  write(kind, data = {}) {
    const entry = { t: Date.now(), iso: new Date().toISOString(), kind, ...data };
    this.mem.push(entry);
    if (this.mem.length > this.keepMem) this.mem.shift();
    if (!this.enabled) return;
    const line = JSON.stringify(entry) + '\n';
    const len = Buffer.byteLength(line);
    this._rotateIfNeeded(len);
    try {
      fs.appendFile(this.file, line, () => {});
      this.bytes += len;
    } catch (e) {}
  }

  logPose(camId, name, pose, track, ar) {
    const now = Date.now();
    const prevT = this.lastPoseT.get(camId) || 0;
    if (now - prevT < 1000) return;
    this.lastPoseT.set(camId, now);
    this.write('pose', {
      cam: camId, name, ar: !!ar, track: track || '',
      C: pose && pose.C ? pose.C.map(v => +v.toFixed(3)) : null,
      yaw: pose && isFinite(pose.yaw) ? +(pose.yaw * 180 / Math.PI).toFixed(1) : null,
      pitch: pose && isFinite(pose.pitch) ? +(pose.pitch * 180 / Math.PI).toFixed(1) : null,
    });
  }

  logDets(camId, items, tracksOut) {
    const now = Date.now();
    const prevT = this.lastDetsT.get(camId) || 0;
    const first = items && items[0];
    const prev = this.lastDetsPos.get(camId);
    const jump = first && prev ? Math.hypot(first.x - prev[0], first.y - prev[1]) : 0;
    if (now - prevT < 500 && jump < 0.35 && (!items || items.length <= 1)) return;
    this.lastDetsT.set(camId, now);
    if (first) this.lastDetsPos.set(camId, [first.x, first.y]);
    this.write('dets', {
      cam: camId, n: (items || []).length, jump: +jump.toFixed(2),
      items: (items || []).slice(0, 6).map(d => ({
        cls: d.cls, tid: d.tid, x: +d.x.toFixed(2), y: +d.y.toFixed(2),
        dist: d.dist != null ? +d.dist.toFixed(2) : null, sigR: d.sigR != null ? +d.sigR.toFixed(2) : null,
        depth: d.depth != null ? +d.depth.toFixed(2) : undefined, ego: d.ego || undefined, score: d.score,
      })),
      tracks: (tracksOut || []).map(t => ({ id: t.id, x: t.x, y: t.y, vx: t.vx, vy: t.vy, coast: !!t.coast })),
    });
  }

  recent(n = 150) {
    const k = Math.max(1, Math.min(this.keepMem, +n || 150));
    return this.mem.slice(-k);
  }
}

module.exports = { DiagLog };
