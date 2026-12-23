/* EYE HUD — everything tracked is drawn in YELLOW.
 *   seen by this camera  -> solid yellow outline + skeleton + label
 *   hidden from it       -> glowing translucent yellow x-ray silhouette (real outline/pose shared by the
 *                           camera that sees it), mapped into this view at the person's 3D position
 *   outside the frame    -> yellow edge arrow with bearing + distance
 *   nobody sees it now   -> dashed "last seen" figure with a growing uncertainty ring (track is coasting)
 * All drawing happens in the camera's pixel space (cam.K.W x cam.K.H). */
(function () {
  'use strict';
  const G = window.Geom;
  const YEL = '#FFD400', CYAN = '#e4e4e7', RED = '#FF4D5E';
  const EDGES = [[5, 6], [5, 7], [7, 9], [6, 8], [8, 10], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [0, 5], [0, 6]];

  // generic silhouette when no real outline is available (s: 0..1 left->right, t: 0..1 bottom->top)
  const BODY = [[0.30, 0], [0.44, 0], [0.5, 0.40], [0.56, 0], [0.70, 0], [0.66, 0.50], [0.86, 0.56], [0.84, 0.70],
    [0.66, 0.78], [0.56, 0.80], [0.44, 0.80], [0.34, 0.78], [0.16, 0.70], [0.14, 0.56], [0.34, 0.50]];

  function bil(q, s, t) {
    const [bl, br, tr, tl] = q;
    const bx = bl[0] + (br[0] - bl[0]) * s, by = bl[1] + (br[1] - bl[1]) * s;
    const tx = tl[0] + (tr[0] - tl[0]) * s, ty = tl[1] + (tr[1] - tl[1]) * s;
    return [bx + (tx - bx) * t, by + (ty - by) * t];
  }

  const FONT = '"Segoe UI Variable Text", -apple-system, Roboto, "Segoe UI", sans-serif';
  function pill(ctx, x, y, w, h, r) { ctx.beginPath(); if (ctx.roundRect) ctx.roundRect(x, y, w, h, r); else ctx.rect(x, y, w, h); }
  /** Label whose bottom centre is at (x, y), pushed inwards so it never runs out of the picture.
   *  Dark plate, white words; `mark` (a colour) shows as a small dot: yellow for a person. */
  function label(ctx, x, y, text, color, lw, mark) {
    ctx.font = `600 ${Math.round(lw * 9.5)}px ${FONT}`;
    const dot = mark ? lw * 8 : 0, w = ctx.measureText(text).width + lw * 11 + dot, h = lw * 16, t = ctx.getTransform();
    if (Math.abs(t.b) < 1e-6 && t.a > 0) {   // not turned: the edges of the picture are known
      const x0 = -t.e / t.a + lw * 2, x1 = (ctx.canvas.width - t.e) / t.a - lw * 2, y0 = -t.f / t.d + lw * 2;
      if (w < x1 - x0) x = Math.max(x0 + w / 2, Math.min(x1 - w / 2, x));
      y = Math.max(y0 + h, y);
    }
    ctx.fillStyle = 'rgba(12,12,13,0.86)';
    pill(ctx, x - w / 2, y - h, w, h, lw * 4); ctx.fill();
    if (mark) { ctx.fillStyle = mark; ctx.beginPath(); ctx.arc(x - w / 2 + lw * 7.5, y - h / 2, lw * 2.4, 0, Math.PI * 2); ctx.fill(); }
    ctx.fillStyle = '#fff'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText(text, x + dot / 2, y - h / 2);
    return { x: x - w / 2, y: y - h, w, h };
  }

  function brackets(ctx, x, y, w, h, color, lw) {
    const k = Math.min(w, h) * 0.22;
    ctx.strokeStyle = color; ctx.lineWidth = lw * 1.3;
    ctx.beginPath();
    ctx.moveTo(x, y + k); ctx.lineTo(x, y); ctx.lineTo(x + k, y);
    ctx.moveTo(x + w - k, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + k);
    ctx.moveTo(x + w, y + h - k); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w - k, y + h);
    ctx.moveTo(x + k, y + h); ctx.lineTo(x, y + h); ctx.lineTo(x, y + h - k);
    ctx.stroke();
  }

  function poly(ctx, pts) { ctx.beginPath(); pts.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.closePath(); }

  function skeleton(ctx, kp, lw, color, minScore = 0.3) {
    ctx.strokeStyle = color; ctx.lineWidth = lw * 1.4; ctx.lineCap = 'round';
    ctx.beginPath();
    for (const [a, b] of EDGES) {
      const p = kp[a], q = kp[b];
      if (!p || !q || p[2] < minScore || q[2] < minScore) continue;
      ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]);
    }
    ctx.stroke();
    ctx.fillStyle = '#fff';
    for (let i = 0; i < kp.length; i++) {
      const p = kp[i]; if (!p || p[2] < minScore) continue;
      ctx.beginPath(); ctx.arc(p[0], p[1], lw * (i < 5 ? 1.2 : 1.8), 0, Math.PI * 2); ctx.fill();
    }
  }

  /** People/objects this camera sees itself. dets: [{bbox, cls, score, kp, outline, world, trackId}] */
  function drawLocal(ctx, dets, lw, now = 0) {
    for (const d of dets) {
      const [x, y, w, h] = d.bbox;
      ctx.save();
      if (d.outline && d.outline.length > 6) {
        ctx.shadowColor = YEL; ctx.shadowBlur = lw * 6;
        poly(ctx, d.outline);
        ctx.fillStyle = 'rgba(255,212,0,0.18)'; ctx.fill();
        ctx.strokeStyle = YEL; ctx.lineWidth = lw * 1.6; ctx.stroke();
      } else if (d.cls === 'person') {
        ctx.shadowColor = YEL; ctx.shadowBlur = lw * 6;
        ctx.fillStyle = 'rgba(255,212,0,0.18)'; ctx.strokeStyle = YEL; ctx.lineWidth = lw * 1.6;
        poly(ctx, BODY.map(([s, t]) => [x + s * w, y + (1 - t) * h]));
        ctx.fill(); ctx.stroke();
        ctx.beginPath(); ctx.arc(x + w * 0.5, y + h * 0.105, Math.max(2, Math.min(w, h) * 0.105), 0, Math.PI * 2);
        ctx.fill(); ctx.stroke();
      } else {
        brackets(ctx, x, y, w, h, YEL, lw);
      }
      ctx.restore();
      if (d.kp) skeleton(ctx, d.kp, lw, 'rgba(255,212,0,0.95)');
      const what = d.cls === 'person' ? (d.trackId ? 'Person ' + d.trackId : 'Person') : d.cls[0].toUpperCase() + d.cls.slice(1);
      label(ctx, x + w / 2, y - lw * 2, what + (d.world ? ` · ${d.world.dist.toFixed(1)} m` : ''), '#111', lw, YEL);
    }
  }

  function camOf(world, id) { return (world.cams || []).find(c => c.id === id); }

  /** X-ray ghosts for everything tracked by other cameras but not seen by this one. Returns tap regions. */
  /** Does one of my own detections cover this projected figure? Then I can see the person myself: no x-ray. */
  function seenInImage(P, localDets) {
    if (!localDets || !localDets.length) return false;
    const xs = P.map(p => p[0]), ys = P.map(p => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const area = Math.max(1, (x1 - x0) * (y1 - y0)), cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    for (const d of localDets) {
      if (d.cls !== 'person') continue;
      const [bx, by, bw, bh] = d.bbox;
      const iw = Math.min(x1, bx + bw) - Math.max(x0, bx), ih = Math.min(y1, by + bh) - Math.max(y0, by);
      if (iw <= 0 || ih <= 0) continue;
      const inter = iw * ih, iou = inter / (area + bw * bh - inter);
      // strong overlap, or the figure's middle sits inside a detection of similar size
      if (iou > 0.3 || (cx > bx && cx < bx + bw && cy > by && cy < by + bh && bh > 0.5 * (y1 - y0) && bh < 2 * (y1 - y0))) return true;
    }
    return false;
  }

  // ---- 3D body (two or more cameras saw the person: real joints in world metres)
  const LIMBS = [[5, 7, 0.11], [7, 9, 0.09], [6, 8, 0.11], [8, 10, 0.09], [11, 13, 0.16], [13, 15, 0.12], [12, 14, 0.16], [14, 16, 0.12]];
  let bodyCv = null;
  /** Draws the body from this camera's own angle. Returns the projected joints' box, or null if it cannot. */
  function drawBody3D(ctx, cam, sk, lw, alpha) {
    const pts = sk.map(p => p ? G.project(cam, p) : null);
    const ok = pts.filter(p => p && p[2] > 0.2);
    if (ok.length < 8 || ok.length < sk.filter(Boolean).length) return null;      // part of the body behind me: use the flat figure
    const W = ctx.canvas.width, H = ctx.canvas.height;
    if (!bodyCv) bodyCv = document.createElement('canvas');
    if (bodyCv.width !== W || bodyCv.height !== H) { bodyCv.width = W; bodyCv.height = H; }
    const b = bodyCv.getContext('2d');
    b.setTransform(ctx.getTransform()); b.clearRect(-W, -H, 3 * W, 3 * H);
    const px = (m, p) => cam.K.f * m / p[2];                                       // metres at that depth -> pixels
    const mid = (ids) => { const q = ids.map(i => pts[i]).filter(Boolean); return q.length ? [q.reduce((a, v) => a + v[0], 0) / q.length, q.reduce((a, v) => a + v[1], 0) / q.length, q.reduce((a, v) => a + v[2], 0) / q.length] : null; };
    const shape = (grow, colour) => {
      b.strokeStyle = colour; b.fillStyle = colour; b.lineCap = 'round'; b.lineJoin = 'round';
      const torso = [5, 6, 12, 11].map(i => pts[i]);
      if (torso.every(Boolean)) {
        b.beginPath(); torso.forEach((p, i) => i ? b.lineTo(p[0], p[1]) : b.moveTo(p[0], p[1])); b.closePath();
        b.lineWidth = px(0.1, torso[0]) + grow; b.fill(); b.stroke();
      }
      for (const [i, j, th] of LIMBS) {
        const p = pts[i], q = pts[j]; if (!p || !q) continue;
        b.lineWidth = px(th, [0, 0, (p[2] + q[2]) / 2]) + grow;
        b.beginPath(); b.moveTo(p[0], p[1]); b.lineTo(q[0], q[1]); b.stroke();
      }
      const head = mid([0, 1, 2, 3, 4]), neck = mid([5, 6]);
      if (head) {
        if (neck) { b.lineWidth = px(0.09, head) + grow; b.beginPath(); b.moveTo(neck[0], neck[1]); b.lineTo(head[0], head[1]); b.stroke(); }
        b.beginPath(); b.arc(head[0], head[1], px(0.11, head) + grow / 2, 0, Math.PI * 2); b.fill();
      }
    };
    shape(lw * 2.8, YEL);                         // outline
    shape(0, '#fff3a6');                          // body
    ctx.save(); ctx.globalAlpha = alpha; ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.drawImage(bodyCv, 0, 0); ctx.restore();
    skeleton(ctx, pts.map(p => p ? [p[0], p[1], p[2] > 0.2 ? 1 : 0] : [0, 0, 0]), lw * 0.9, 'rgba(255,255,255,0.85)');
    const xs = ok.map(p => p[0]), ys = ok.map(p => p[1]);
    return { x0: Math.min(...xs), x1: Math.max(...xs), y0: Math.min(...ys), y1: Math.max(...ys) };
  }

  /** "1 floor up" / "2 floors down" relative to the viewer's own floor. */
  function floorText(dz) {
    if (Math.abs(dz) < 1.2) return '';
    const n = Math.max(1, Math.round(Math.abs(dz) / 3));
    return ` · ${dz > 0 ? '↑' : '↓'} ${n} floor${n > 1 ? 's' : ''} ${dz > 0 ? 'up' : 'down'}`;
  }

  function drawGhosts(ctx, cam, world, selfId, lw, now, localDets, opts = {}) {
    const myFloor = opts.floorZ || 0;
    const hits = [];
    if (!cam || !world || !world.tracks) return hits;
    const W = cam.K.W, H = cam.K.H;
    const pulse = 0.5 + 0.5 * Math.sin(now / 180);
    for (const tr of world.tracks) {
      if (tr.self === selfId) continue;          // that is me
      const others = tr.seenBy.filter(id => id !== selfId);
      if (tr.seenBy.includes(selfId)) continue;
      const coast = !!tr.coast, team = !!tr.self;   // team: a device reports its own wearer's position
      if (!others.length && !coast && !team) continue;   // brief gap: wait until it is really coasting
      const hgt = Math.max(0.3, tr.h), wid = Math.max(0.35, tr.w);
      const z0 = tr.z || 0, fl = floorText(z0 - myFloor);
      const q = G.objectQuad(cam, tr.x, tr.y, wid, hgt, z0);
      if (q.visible && q.inFrame && !coast && seenInImage(q.pts, localDets)) continue;   // I see this person directly
      const src = coast ? (tr.lastBy || (tr.shape && tr.shape.from)) : (tr.shape && tr.shape.from && others.includes(tr.shape.from)) ? tr.shape.from : (others[0] || tr.self);
      const sc = camOf(world, src);
      const fade = coast ? Math.max(0.25, 1 - (tr.stale || 0) / 9000) : 1;
      if (q.visible && q.inFrame) {
        const P = q.pts;
        // mirror the shared silhouette if we look at the person from the opposite side to the source camera
        let mirror = false;
        if (sc && sc.pose) {
          const a = [tr.x - sc.pose.C[0], tr.y - sc.pose.C[1]], b = [tr.x - cam.C[0], tr.y - cam.C[1]];
          mirror = a[0] * b[0] + a[1] * b[1] < 0;
        }
        const map = (s, t) => bil(P, mirror ? 1 - s : s, t);
        // ground ring (radius = position uncertainty when coasting)
        ctx.save();
        ctx.globalAlpha = fade;
        if (coast) ctx.setLineDash([lw * 3, lw * 3]);
        ctx.beginPath();
        let pen = false;
        for (let i = 0; i <= 32; i++) {
          const a = i / 32 * Math.PI * 2, r = coast ? Math.max(wid * 0.75, tr.unc || 0) : wid * 0.75;
          const p = G.project(cam, [tr.x + Math.cos(a) * r, tr.y + Math.sin(a) * r, z0]);
          if (p[2] <= 0) { pen = false; continue; }
          pen ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]); pen = true;
        }
        ctx.strokeStyle = `rgba(255,212,0,${0.5 + 0.4 * pulse})`; ctx.lineWidth = lw * 1.4; ctx.stroke();
        // silhouette
        ctx.shadowColor = YEL; ctx.shadowBlur = lw * (coast ? 4 : 10);
        ctx.fillStyle = `rgba(255,212,0,${coast ? 0.12 : 0.30 + 0.14 * pulse})`;
        ctx.strokeStyle = YEL; ctx.lineWidth = lw * 1.4;
        const shape = tr.shape;
        const box3 = tr.sk3 && !coast ? drawBody3D(ctx, cam, tr.sk3, lw, 0.42 + 0.18 * pulse) : null;
        if (box3) {
          ctx.restore();
          const top = box3.y0 - lw * 4, cx = (box3.x0 + box3.x1) / 2;
          const txt = `${team ? (camOf(world, tr.self) || {}).name || 'Person ' + tr.id : 'Person ' + tr.id} · hidden · ${q.dist.toFixed(1)} m${fl}`;
          const l = label(ctx, cx, top - lw * 2, txt, '#111', lw, YEL);
          hits.push({ track: tr, src, x: Math.min(box3.x0, l.x), y: Math.min(top, l.y), w: Math.max(box3.x1 - box3.x0, l.w), h: box3.y1 - Math.min(top, l.y) });
          continue;
        }
        if (shape && shape.ol && shape.ol.length > 6) {
          poly(ctx, shape.ol.map(([s, t]) => map(s, t))); ctx.fill(); ctx.stroke();
        } else if (tr.cls === 'person') {
          poly(ctx, BODY.map(([s, t]) => map(s, t))); ctx.fill(); ctx.stroke();
          const hc = map(0.5, 0.895), ht = map(0.5, 1.0);
          const r = Math.max(2, Math.hypot(ht[0] - hc[0], ht[1] - hc[1]));
          ctx.beginPath(); ctx.arc(hc[0], hc[1], r, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        } else {
          poly(ctx, P); ctx.fill(); ctx.stroke();
        }
        ctx.restore();
        if (shape && shape.kp && !coast) skeleton(ctx, shape.kp.map(([s, t, c]) => [...map(s, t), c]), lw * 0.9, 'rgba(255,255,255,0.85)');
        if (tr.cls !== 'person') {
          ctx.setLineDash([lw * 3, lw * 2]); ctx.strokeStyle = 'rgba(255,212,0,0.7)'; ctx.lineWidth = lw * 0.8;
          poly(ctx, P); ctx.stroke(); ctx.setLineDash([]);
        }
        const xs = P.map(p => p[0]), ys = P.map(p => p[1]);
        const top = Math.min(...ys), cx = (Math.min(...xs) + Math.max(...xs)) / 2;
        const who = team ? (camOf(world, tr.self) || {}).name || 'Person ' + tr.id : tr.cls === 'person' ? 'Person ' + tr.id : tr.cls[0].toUpperCase() + tr.cls.slice(1);
        const txt = (coast ? `${who} · last seen ${((tr.stale || 0) / 1000).toFixed(0)} s ago` : `${who} · hidden · ${q.dist.toFixed(1)} m`) + fl;
        const l = label(ctx, cx, top - lw * 2, txt, '#111', lw, coast ? 'rgba(255,212,0,0.55)' : YEL);
        hits.push({ track: tr, src, x: Math.min(Math.min(...xs), l.x), y: Math.min(top, l.y), w: Math.max(Math.max(...xs) - Math.min(...xs), l.w), h: Math.max(...ys) - Math.min(top, l.y) });
      } else {
        const ang = q.angle, right = ang > 0, behind = Math.abs(ang) > Math.PI / 2;
        let y = H * 0.5;
        if (q.visible && !behind) y = Math.max(H * 0.15, Math.min(H * 0.55, q.foot[1]));
        const x = right ? W - lw * 14 : lw * 14;
        ctx.save(); ctx.translate(x, y);
        ctx.fillStyle = `rgba(255,212,0,${0.6 + 0.4 * pulse})`;
        const s = lw * 9 * (right ? 1 : -1);
        ctx.beginPath(); ctx.moveTo(s, 0); ctx.lineTo(-s * 0.4, -Math.abs(s) * 0.8); ctx.lineTo(-s * 0.4, Math.abs(s) * 0.8); ctx.closePath(); ctx.fill();
        ctx.restore();
        const deg = Math.round(ang * 180 / Math.PI);
        const lx = right ? W : 0;       // the label keeps itself inside the picture
        const l = label(ctx, lx, y + lw * 22, `Person ${tr.id} · ${q.dist.toFixed(1)} m · ${behind ? 'behind you' : `${Math.abs(deg)}° ${right ? 'right' : 'left'}`}${fl}`, '#111', lw, coast ? 'rgba(255,212,0,0.55)' : YEL);
        hits.push({ track: tr, src, x: l.x, y: y - lw * 12, w: l.w, h: lw * 30 });
      }
    }
    return hits;
  }

  /** Shown when this camera has no pose yet: say so, instead of silently drawing nothing. */
  function notLocalized(ctx, world, selfId, W, H, lw) {
    const n = ((world && world.tracks) || []).filter(t => !t.seenBy.includes(selfId)).length;
    const lines = ['This camera is not on the map yet',
      n ? `Other cameras see ${n} ${n === 1 ? 'person' : 'people'}. Show this one a marker.` : 'Show it a marker, or use Auto-calibrate on the dashboard.'];
    ctx.save();
    ctx.font = `700 ${Math.round(lw * 8.5)}px ${FONT}`;
    const w = Math.min(W - lw * 8, Math.max(...lines.map(t => ctx.measureText(t).width)) + lw * 20), h = lw * 32;
    const x = (W - w) / 2, y = H * 0.42;
    ctx.fillStyle = 'rgba(11,14,21,0.86)'; pill(ctx, x, y, w, h, lw * 8); ctx.fill();
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillStyle = '#fff'; ctx.fillText(lines[0], W / 2, y + h * 0.32);
    ctx.font = `500 ${Math.round(lw * 6.2)}px ${FONT}`;
    ctx.fillStyle = '#c5ccd8'; ctx.fillText(lines[1], W / 2, y + h * 0.7, w - lw * 10);
    ctx.restore();
  }

  /** Heading-up minimap around this camera. */
  function drawMinimap(ctx, cam, world, layout, selfId, x0, y0, size, lw) {
    ctx.save();
    ctx.fillStyle = 'rgba(0,0,0,0.55)'; ctx.strokeStyle = 'rgba(255,255,255,0.35)'; ctx.lineWidth = lw * 0.6;
    ctx.beginPath(); ctx.arc(x0 + size / 2, y0 + size / 2, size / 2, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.clip();
    const cx = x0 + size / 2, cy = y0 + size / 2;
    const me = cam ? cam.C : [0, 0, 0];
    const yaw = cam ? cam.yaw : Math.PI / 2;
    let R = 3;
    const all = [].concat((layout && layout.points) || [], (layout && layout.markers) || [], (world.tracks || []),
      (world.cams || []).filter(c => c.pose).map(c => ({ x: c.pose.C[0], y: c.pose.C[1] })));
    all.forEach(p => { R = Math.max(R, Math.hypot(p.x - me[0], p.y - me[1]) * 1.15); });
    R = Math.min(R, 40);
    const k = (size / 2) / R;
    const rot = Math.PI / 2 - yaw, cs = Math.cos(rot), sn = Math.sin(rot);
    const tf = (X, Y) => { const dx = X - me[0], dy = Y - me[1]; return [cx + (dx * cs - dy * sn) * k, cy - (dx * sn + dy * cs) * k]; };
    ctx.strokeStyle = 'rgba(255,255,255,0.12)';
    for (let r = 1; r < R; r += (R > 12 ? 5 : 1)) { ctx.beginPath(); ctx.arc(cx, cy, r * k, 0, Math.PI * 2); ctx.stroke(); }
    ((layout && layout.walls) || []).forEach(w => {
      const a = tf(w[0], w[1]), b = tf(w[2], w[3]);
      ctx.strokeStyle = 'rgba(255,255,255,0.7)'; ctx.lineWidth = lw * 1.5;
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    });
    ((layout && layout.points) || []).forEach(p => { const [u, v] = tf(p.x, p.y); ctx.fillStyle = 'rgba(255,255,255,0.6)'; ctx.fillRect(u - lw, v - lw, lw * 2, lw * 2); });
    ((layout && layout.markers) || []).forEach(m => { const [u, v] = tf(m.x, m.y); ctx.fillStyle = '#fff'; ctx.fillRect(u - lw * 2, v - lw * 2, lw * 4, lw * 4); });
    (world.cams || []).forEach(c => {
      if (!c.pose || c.id === selfId) return;
      const [u, v] = tf(c.pose.C[0], c.pose.C[1]);
      if (c.pose.foot && c.pose.foot.length > 2) { ctx.fillStyle = 'rgba(228,228,231,0.14)'; poly(ctx, c.pose.foot.map(p => tf(p[0], p[1]))); ctx.fill(); }
      ctx.fillStyle = CYAN; ctx.beginPath(); ctx.arc(u, v, lw * 2, 0, Math.PI * 2); ctx.fill();
    });
    (world.tracks || []).forEach(t => {
      const [u, v] = tf(t.x, t.y);
      const mine = t.seenBy.includes(selfId);
      ctx.fillStyle = YEL; ctx.strokeStyle = YEL; ctx.lineWidth = lw;
      ctx.beginPath(); ctx.arc(u, v, lw * 2.6, 0, Math.PI * 2); mine ? ctx.fill() : ctx.stroke();
    });
    if (cam) {
      const hf = 2 * Math.atan((cam.K.W / 2) / cam.K.f);
      ctx.fillStyle = 'rgba(255,255,255,0.15)';
      ctx.beginPath(); ctx.moveTo(cx, cy); ctx.arc(cx, cy, size / 2, -Math.PI / 2 - hf / 2, -Math.PI / 2 + hf / 2); ctx.closePath(); ctx.fill();
    }
    ctx.fillStyle = '#fff';
    ctx.beginPath(); ctx.moveTo(cx, cy - lw * 4); ctx.lineTo(cx - lw * 3, cy + lw * 3); ctx.lineTo(cx + lw * 3, cy + lw * 3); ctx.closePath(); ctx.fill();
    ctx.restore();
  }

  /** Associate local detections with world tracks (for the T# label). */
  function tagLocal(dets, world) {
    for (const d of dets) {
      if (!d.world) continue;
      let best = null, bd = 1.2;
      for (const t of (world.tracks || [])) { const dd = Math.hypot(t.x - d.world.x, t.y - d.world.y); if (dd < bd) { bd = dd; best = t; } }
      d.trackId = best ? best.id : null;
    }
  }

  /** Detected markers (for feedback while tracking). */
  function drawMarkers(ctx, dets, lw, scale = 1) {
    for (const m of dets) {
      const c = m.corners.map(p => [p[0] * scale, p[1] * scale]);
      ctx.strokeStyle = CYAN; ctx.lineWidth = lw * 1.2; poly(ctx, c); ctx.stroke();
      ctx.fillStyle = RED; ctx.beginPath(); ctx.arc(c[0][0], c[0][1], lw * 2, 0, Math.PI * 2); ctx.fill();
      label(ctx, (c[0][0] + c[2][0]) / 2, Math.min(c[0][1], c[1][1]) - lw * 2, '#' + m.id, '#111', lw, CYAN);
    }
  }

  window.HUD = { drawLocal, drawGhosts, drawMinimap, tagLocal, drawMarkers, notLocalized, label, skeleton, YEL, CYAN, RED };
})();
