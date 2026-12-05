// Minimal dependency-free WebSocket server (RFC 6455). Text frames are emitted as strings,
// binary frames as Buffers: socket.on('message', (data, isBinary) => ...).
'use strict';
const crypto = require('crypto');
const { EventEmitter } = require('events');

const GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11';

class Socket extends EventEmitter {
  constructor(sock) {
    super();
    this.sock = sock;
    this.buf = Buffer.alloc(0);
    this.frag = null;
    this.open = true;
    sock.setNoDelay(true);
    sock.on('data', d => this._onData(d));
    sock.on('close', () => this._closed('connection lost'));
    sock.on('error', (e) => this._closed('socket error: ' + e.code));
  }
  _closed(why) { if (this.open) { this.open = false; this.closeReason = this.closeReason || why || 'connection lost'; this.emit('close'); } }
  _onData(d) {
    this.buf = this.buf.length ? Buffer.concat([this.buf, d]) : d;
    for (;;) {
      if (this.buf.length < 2) return;
      const b0 = this.buf[0], b1 = this.buf[1];
      const fin = (b0 & 0x80) !== 0, op = b0 & 0x0f, masked = (b1 & 0x80) !== 0;
      let len = b1 & 0x7f, off = 2;
      if (len === 126) { if (this.buf.length < 4) return; len = this.buf.readUInt16BE(2); off = 4; }
      else if (len === 127) { if (this.buf.length < 10) return; len = Number(this.buf.readBigUInt64BE(2)); off = 10; }
      if (len > 16 * 1024 * 1024) { this.close('frame too large'); return; }
      const need = off + (masked ? 4 : 0) + len;
      if (this.buf.length < need) return;
      let payload = this.buf.subarray(off + (masked ? 4 : 0), need);
      if (masked) {
        const mask = this.buf.subarray(off, off + 4);
        payload = Buffer.from(payload);
        for (let i = 0; i < payload.length; i++) payload[i] ^= mask[i & 3];
      }
      this.buf = this.buf.subarray(need);
      if (op === 0x8) { this.close('closed by peer', payload.subarray(0, 2)); return; }
      if (op === 0x9) { this._send(0xA, payload); continue; }
      if (op === 0xA) continue;
      if (op === 0x1 || op === 0x2) {
        if (fin) this._emitMsg(op, payload);
        else { this.frag = [payload]; this.fragOp = op; this.fragLen = payload.length; }
      } else if (op === 0x0 && this.frag) {
        this.frag.push(payload); this.fragLen += payload.length;
        if (this.fragLen > 16 * 1024 * 1024) { this.close('message too large'); return; }
        if (fin) { const m = Buffer.concat(this.frag); this.frag = null; this._emitMsg(this.fragOp, m); }
      }
    }
  }
  _emitMsg(op, payload) {
    if (op === 0x2) this.emit('message', Buffer.from(payload), true);
    else this.emit('message', payload.toString('utf8'), false);
  }
  _send(op, data) {
    if (!this.open) return;
    const len = data.length;
    let head;
    if (len < 126) { head = Buffer.alloc(2); head[1] = len; }
    else if (len < 65536) { head = Buffer.alloc(4); head[1] = 126; head.writeUInt16BE(len, 2); }
    else { head = Buffer.alloc(10); head[1] = 127; head.writeBigUInt64BE(BigInt(len), 2); }
    head[0] = 0x80 | op;
    try { this.sock.write(Buffer.concat([head, data])); } catch (e) { this._closed('write failed'); }
  }
  send(data) { if (Buffer.isBuffer(data)) this._send(0x2, data); else this._send(0x1, Buffer.from(String(data), 'utf8')); }
  get buffered() { return this.sock.writableLength || 0; }
  close(why, code) {
    if (!this.open) return;
    this.closeReason = why || 'closed by hub';
    // echo the peer's close code; otherwise 1000 (normal) or 1009 (too big)
    let body = code && code.length === 2 ? Buffer.from(code) : Buffer.alloc(2);
    if (!(code && code.length === 2)) body.writeUInt16BE(/too large/.test(this.closeReason) ? 1009 : 1000, 0);
    this._send(0x8, body);
    this.open = false;
    try { this.sock.end(); } catch (e) {}
    this.emit('close');
  }
}

/** Attach to an http(s) server; calls onConnection(socket, req) for each upgrade on `path`. */
function attach(server, path, onConnection) {
  server.on('upgrade', (req, sock) => {
    const url = (req.url || '').split('?')[0];
    const key = req.headers['sec-websocket-key'];
    if (url !== path || !key) { sock.destroy(); return; }
    const accept = crypto.createHash('sha1').update(key + GUID).digest('base64');
    sock.write('HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n' +
      'Sec-WebSocket-Accept: ' + accept + '\r\n\r\n');
    onConnection(new Socket(sock), req);
  });
}

module.exports = { attach };
