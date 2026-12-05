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
  const YEL = '#FFD400', CYAN = '#3CF0FF', RED = '#FF4D5E';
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

  function label(ctx, x, y, text, color, lw, bg) {
    ctx.font = `700 ${Math.round(lw * 6.5)}px ui-monospace, Menlo, monospace`;
    const w = ctx.measureText(text).width + lw * 5, h = lw * 9;
    ctx.fillStyle = bg || 'rgba(0,0,0,0.65)';
    ctx.fillRect(x - w / 2, y - h, w, h);
    ctx.fillStyle = color; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText(text, x, y - h / 2);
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
      const dist = d.world ? ` ${d.world.dist.toFixed(1)}m` : '';
      label(ctx, x + w / 2, y - lw * 2, `${d.trackId ? 'T' + d.trackId + ' ' : ''}${d.cls.toUpperCase()}${dist}`, '#111', lw, YEL);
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

  function drawGhosts(ctx, cam, world, selfId, lw, now, localDets) {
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
      const q = G.objectQuad(cam, tr.x, tr.y, wid, hgt);
      if (q.visible && q.inFrame && !coast && seenInImage(q.pts, localDets)) continue;   // I see this person directly
      const src = coast ? (tr.lastBy || (tr.shape && tr.shape.from)) : (tr.shape && tr.shape.from && others.includes(tr.shape.from)) ? tr.shape.from : (others[0] || tr.self);
      const sc = camOf(world, src);
      const name = sc ? sc.name : src;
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
          const p = G.project(cam, [tr.x + Math.cos(a) * r, tr.y + Math.sin(a) * r, 0]);
          if (p[2] <= 0) { pen = false; continue; }
          pen ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]); pen = true;
        }
        ctx.strokeStyle = `rgba(255,212,0,${0.5 + 0.4 * pulse})`; ctx.lineWidth = lw * 1.4; ctx.stroke();
        // silhouette
        ctx.shadowColor = YEL; ctx.shadowBlur = lw * (coast ? 4 : 10);
        ctx.fillStyle = `rgba(255,212,0,${coast ? 0.12 : 0.30 + 0.14 * pulse})`;
        ctx.strokeStyle = YEL; ctx.lineWidth = lw * 1.4;
        const shape = tr.shape;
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
        const txt = coast ? `◇ LAST SEEN ${((tr.stale || 0) / 1000).toFixed(0)}s · T${tr.id} ${q.dist.toFixed(1)}m · ${name}`
          : team ? `◆ TEAM ${(camOf(world, tr.self) || {}).name || 'T' + tr.id} ${q.dist.toFixed(1)}m`
          : `◆ X-RAY T${tr.id} ${tr.cls.toUpperCase()} ${q.dist.toFixed(1)}m · via ${name}`;
        const l = label(ctx, cx, top - lw * 2, txt, '#111', lw, coast ? 'rgba(255,212,0,0.55)' : YEL);
        hits.push({ track: tr, src, x: Math.min(Math.min(...xs), l.x), y: Math.min(top, l.y), w: Math.max(Math.max(...xs) - Math.min(...xs), l.w), h: Math.max(...ys) - Math.min(top, l.y) });
      } else {
        const ang = q.angle, right = ang > 0, behind = Math.abs(ang) > Math.PI / 2;
        let y = H * 0.5;
        if (q.visible && !behind) y = Math.max(H * 0.15, Math.min(H * 0.85, q.foot[1]));
        const x = right ? W - lw * 14 : lw * 14;
        ctx.save(); ctx.translate(x, y);
        ctx.fillStyle = `rgba(255,212,0,${0.6 + 0.4 * pulse})`;
        const s = lw * 9 * (right ? 1 : -1);
        ctx.beginPath(); ctx.moveTo(s, 0); ctx.lineTo(-s * 0.4, -Math.abs(s) * 0.8); ctx.lineTo(-s * 0.4, Math.abs(s) * 0.8); ctx.closePath(); ctx.fill();
        ctx.restore();
        const deg = Math.round(ang * 180 / Math.PI);
        const lx = right ? W - lw * 42 : lw * 42;
        const l = label(ctx, lx, y + lw * 18, `${coast ? 'last ' : ''}T${tr.id} ${tr.cls} ${q.dist.toFixed(1)}m ${deg > 0 ? '→' : '←'}${Math.abs(deg)}°${behind ? ' BEHIND' : ''}`, '#111', lw, coast ? 'rgba(255,212,0,0.55)' : YEL);
        hits.push({ track: tr, src, x: l.x, y: y - lw * 12, w: l.w, h: lw * 30 });
      }
    }
    return hits;
  }

  /** Shown when this camera has no pose yet: say so, instead of silently drawing nothing. */
  function notLocalized(ctx, world, selfId, W, H, lw) {
    const n = ((world && world.tracks) || []).filter(t => !t.seenBy.includes(selfId)).length;
    const lines = ['THIS CAMERA IS NOT ON THE MAP YET',
      n ? `${n} ${n === 1 ? 'person is' : 'people are'} tracked by other cameras — calibrate to see them here` : 'Calibrate it to see people that other cameras track'];
    ctx.save();
    ctx.font = `700 ${Math.round(lw * 7)}px ui-monospace, Menlo, monospace`;
    const w = Math.max(...lines.map(t => ctx.measureText(t).width)) + lw * 12, h = lw * 26;
    const x = (W - w) / 2, y = H * 0.42;
    ctx.fillStyle = 'rgba(0,0,0,0.7)'; ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = YEL; ctx.lineWidth = lw; ctx.strokeRect(x, y, w, h);
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillStyle = YEL; ctx.fillText(lines[0], W / 2, y + h * 0.32);
    ctx.font = `600 ${Math.round(lw * 5.5)}px ui-monospace, Menlo, monospace`;
    ctx.fillStyle = '#ddd'; ctx.fillText(lines[1], W / 2, y + h * 0.7);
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
      if (c.pose.foot && c.pose.foot.length > 2) { ctx.fillStyle = 'rgba(60,240,255,0.14)'; poly(ctx, c.pose.foot.map(p => tf(p[0], p[1]))); ctx.fill(); }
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
