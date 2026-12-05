// Rolling latency statistics: keeps the last N samples per key (e.g. "upload", "infer") and reports
// median / 95th percentile / max / count. Used for the dashboard latency panel and /api/stats.
'use strict';

class Rolling {
  constructor(size = 400) { this.size = size; this.buf = []; this.i = 0; this.n = 0; }
  add(v) {
    if (!isFinite(v)) return;
    if (this.buf.length < this.size) this.buf.push(v); else this.buf[this.i] = v;
    this.i = (this.i + 1) % this.size; this.n++;
  }
  summary() {
    if (!this.buf.length) return null;
    const s = this.buf.slice().sort((a, b) => a - b);
    const q = (p) => s[Math.min(s.length - 1, Math.floor(p * (s.length - 1) + 0.5))];
    return { p50: +q(0.5).toFixed(1), p95: +q(0.95).toFixed(1), max: +s[s.length - 1].toFixed(1), n: this.n };
  }
}

class Stats {
  constructor(size) { this.size = size; this.keys = new Map(); this.since = Date.now(); }
  add(key, v) { let r = this.keys.get(key); if (!r) this.keys.set(key, r = new Rolling(this.size)); r.add(v); }
  addAll(prefix, obj) { for (const [k, v] of Object.entries(obj || {})) if (typeof v === 'number') this.add(prefix + k, v); }
  summary() { const o = {}; for (const [k, r] of this.keys) { const s = r.summary(); if (s) o[k] = s; } return o; }
  reset() { this.keys.clear(); this.since = Date.now(); }
}

module.exports = { Rolling, Stats };
