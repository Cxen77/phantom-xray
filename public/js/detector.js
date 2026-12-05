/*
 * EYE detector: people with body keypoints (skeleton) + body outline, and optional other objects.
 *
 *  - MoveNet MultiPose Lightning (TF.js)   -> up to 6 people, box + 17 COCO keypoints (YOLO-pose equivalent)
 *  - BodyPix person segmentation (TF.js)   -> person mask -> per-person outline polygon
 *  - COCO-SSD (optional)                   -> other object classes (cars, dogs, ...)
 *
 * detect(source) -> [{ bbox:[x,y,w,h], cls, score, kp:[[x,y,score] x17] | null, outline:[[x,y]...] | null, foot:[u,v] | null }]
 * All coordinates in source pixels.
 */
(function (root) {
  'use strict';
  const KP = ['nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist', 'left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle'];
  const EDGES = [[5, 6], [5, 7], [7, 9], [6, 8], [8, 10], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [0, 1], [0, 2], [1, 3], [2, 4], [0, 5], [0, 6]];

  class Detector {
    constructor(opts = {}) {
      this.opts = Object.assign({ outline: true, objects: false, minScore: 0.22, segEvery: 2 }, opts);
      this.pose = null; this.seg = null; this.coco = null;
      this.frame = 0; this.segMs = 0; this.status = 'idle';
    }

    async load(onStatus = () => {}) {
      if (!window.tf) throw new Error('TensorFlow.js did not load (no internet on this device?)');
      try { await tf.setBackend('webgl'); } catch (e) {}
      await tf.ready();
      onStatus('loading pose model…');
      if (window.poseDetection) {
        this.pose = await poseDetection.createDetector(poseDetection.SupportedModels.MoveNet, {
          modelType: poseDetection.movenet.modelType.MULTIPOSE_LIGHTNING, enableTracking: true,
          ...(this.opts.models ? { modelUrl: this.opts.models.movenet } : {}),
          trackerType: poseDetection.TrackerType.BoundingBox, minPoseScore: 0.18 });
      }
      const bodyPix = window.bodyPix || window['body-pix'];   // body-pix 2.2.1 names its global 'body-pix'
      if (this.opts.outline && bodyPix) {
        onStatus('loading outline model…');
        try { this.seg = await bodyPix.load({ architecture: 'MobileNetV1', outputStride: 16, multiplier: 0.5, quantBytes: 2, ...(this.opts.models ? { modelUrl: this.opts.models.bodypix } : {}) }); }
        catch (e) { console.warn('BodyPix failed', e); }
      }
      if (this.opts.objects || !this.pose) await this.loadObjects(onStatus);
      else this.loadObjects(() => {}).catch(() => {}); // load COCO-SSD in background as fallback for missed poses
      onStatus('ready');
      this.status = 'ready';
    }
    async loadObjects(onStatus = () => {}) {
      if (this.coco || !window.cocoSsd) return;
      onStatus('loading object model…');
      this.coco = await cocoSsd.load({ base: 'lite_mobilenet_v2', ...(this.opts.models ? { modelUrl: this.opts.models.cocossd } : {}) });
    }
    setOptions(o) { Object.assign(this.opts, o); if (o.objects) this.loadObjects(); }

    async detect(src) {
      const W = src.videoWidth || src.width, H = src.videoHeight || src.height;
      if (!W || !H) return [];
      this.frame++;
      const out = [];
      // --- people with keypoints
      if (this.pose) {
        const poses = await this.pose.estimatePoses(src, { maxPoses: 6, flipHorizontal: false });
        for (const p of poses) {
          if ((p.score || 0) < this.opts.minScore) continue;
          const kp = p.keypoints.map(k => [k.x, k.y, k.score || 0]);
          const hasBody = kp.slice(5).some(k => k[2] > 0.18);
          const facePts = kp.slice(0, 5).filter(k => k[2] > 0.22);
          if (!hasBody && facePts.length < 3) continue; // drop random single-keypoint noise
          let bx, by, bw, bh;
          if (p.box) {
            const nb = p.box.xMax <= 1.5;
            bx = p.box.xMin * (nb ? W : 1); by = p.box.yMin * (nb ? H : 1);
            bw = p.box.width * (nb ? W : 1); bh = p.box.height * (nb ? H : 1);
          } else {
            const v = kp.filter(k => k[2] > 0.2);
            if (v.length < 3) continue;
            const xs = v.map(k => k[0]), ys = v.map(k => k[1]);
            bx = Math.min(...xs); by = Math.min(...ys); bw = Math.max(...xs) - bx; bh = Math.max(...ys) - by;
          }
          // Ensure bbox extends cleanly above visible head keypoints and below feet
          const ext = bh * 0.06;
          by -= ext; bh += ext * 2;
          const headY = facePts.length ? Math.min(...facePts.map(k => k[1])) : NaN;
          if (isFinite(headY)) {
            const topPad = Math.max(bw * 0.24, bh * 0.08);
            const wantTop = Math.max(0, headY - topPad);
            if (wantTop < by) { bh += (by - wantTop); by = wantTop; }
          }
          const d = { bbox: [bx, by, bw, bh], cls: 'person', score: p.score || 0.5, kp, outline: null, foot: null, trackId: p.id };
          d.foot = footPoint(kp, d.bbox) || estimateFoot(kp, d.bbox, H);
          out.push(d);
        }
      }
      // --- COCO-SSD: only run every frame for objects, or as occasional fallback when MoveNet sees no one
      const runCoco = this.coco && (this.opts.objects || !this.pose || (out.length === 0 && this.frame % 4 === 0));
      if (runCoco) {
        const preds = await this.coco.detect(src, 20, this.opts.minScore);
        for (const p of preds) {
          if (p.class === 'person' || this.opts.objects || !this.pose) {
            out.push({ bbox: p.bbox, cls: p.class, score: p.score, kp: null, outline: null, foot: null });
          }
        }
      }
      const merged = dedupePeople(out);
      // --- BodyPix segmentation when fast enough on this device (auto-throttles on slow phones)
      const segStep = this.segMs > 180 ? 6 : this.segMs > 110 ? 4 : this.opts.segEvery;
      if (this.seg && this.opts.outline && merged.some(d => d.cls === 'person') && (this.frame % segStep === 0)) {
        try {
          const t0 = performance.now();
          const res = this.segMs > 120 ? 'low' : 'medium';
          const mask = await this.seg.segmentPerson(src, { internalResolution: res, segmentationThreshold: 0.45, maxDetections: 6 });
          this.segMs = performance.now() - t0;
          if (mask) {
            for (const d of merged) if (d.cls === 'person') d.outline = outlineFromMask(mask, d, W, H);
          }
        } catch (e) {}
      }
      // --- Articulated skeleton capsule silhouette (instant, live every frame, never falls back to a box for people)
      for (const d of merged) {
        if (d.cls !== 'person') continue;
        if (!d.outline && d.kp) d.outline = bodyOutlineFromKp(d.kp, d.bbox);
        if (!d.outline) d.outline = fallbackPersonOutline(d.bbox);
      }
      return merged;
    }
  }

  function boxMetrics(a, b) {
    const x0 = Math.max(a[0], b[0]), y0 = Math.max(a[1], b[1]);
    const x1 = Math.min(a[0] + a[2], b[0] + b[2]), y1 = Math.min(a[1] + a[3], b[1] + b[3]);
    const inter = Math.max(0, x1 - x0) * Math.max(0, y1 - y0);
    const aa = Math.max(1, a[2] * a[3]), ab = Math.max(1, b[2] * b[3]);
    const xo = Math.max(0, x1 - x0) / Math.max(1, Math.min(a[2], b[2]));
    return { iou: inter / Math.max(1, aa + ab - inter), ioMin: inter / Math.min(aa, ab), xo, aa, ab };
  }

  /** Merge duplicate person detections (e.g. a head/torso box inside or sitting atop a full-body box). */
  function dedupePeople(list) {
    const people = list.filter(d => d.cls === 'person').sort((a, b) => (b.bbox[2] * b.bbox[3]) - (a.bbox[2] * a.bbox[3]));
    const others = list.filter(d => d.cls !== 'person');
    const kpScore = (d) => d.kp ? d.kp.reduce((s, k) => s + (k[2] > 0.2 ? 1 : 0), 0) : 0;
    const kept = [];
    for (const d of people) {
      const match = kept.find(k => {
        const m = boxMetrics(k.bbox, d.bbox);
        if (m.iou > 0.2 || m.ioMin > 0.35) return true;
        // Catch a head/shoulder partial box inside or just above the upper half of a full body box
        const [kx, ky, kw, kh] = k.bbox, [dx, dy, dw, dh] = d.bbox;
        const smallHead = m.ab < m.aa * 0.55 && dw < kw * 0.9;
        const xMid = dx + dw / 2;
        const insideX = (xMid >= kx - kw * 0.1 && xMid <= kx + kw * 1.1) || m.xo > 0.5;
        const upperY = dy + dh >= ky - dh * 0.35 && dy <= ky + kh * 0.55;
        return smallHead && insideX && upperY;
      });
      if (!match) { kept.push(d); continue; }
      match.score = Math.max(match.score, d.score);
      // Expand top slightly if duplicate reached the head higher up
      if (d.bbox[1] < match.bbox[1] && d.bbox[1] + d.bbox[3] > match.bbox[1]) {
        const bottom = match.bbox[1] + match.bbox[3];
        match.bbox[1] = d.bbox[1];
        match.bbox[3] = bottom - match.bbox[1];
      }
      if (kpScore(d) > kpScore(match)) { match.kp = d.kp; match.foot = match.foot || d.foot; match.trackId = match.trackId || d.trackId; }
    }
    return kept.concat(others);
  }

  /** Ground-contact point: between the ankles when visible. */
  function footPoint(kp, bbox) {
    const la = kp[15], ra = kp[16];
    const good = [la, ra].filter(k => k && k[2] > 0.3);
    if (!good.length) return null;
    const x = good.reduce((a, k) => a + k[0], 0) / good.length;
    const y = good.reduce((a, k) => a + k[1], 0) / good.length + bbox[3] * 0.03;
    return [x, y];
  }

  /** Estimate foot point below frame when feet are cropped off at the bottom (desk/table cameras). */
  function estimateFoot(kp, bbox, H) {
    const [bx, by, bw, bh] = bbox;
    if (by + bh < H * 0.92) return null; // bottom not cropped -> don't extrapolate
    const ok = (i) => kp[i] && kp[i][2] > 0.25 ? kp[i] : null;
    const avg = (pts) => pts.length ? [pts.reduce((s, p) => s + p[0], 0) / pts.length, pts.reduce((s, p) => s + p[1], 0) / pts.length] : null;
    const sh = avg([5, 6].map(ok).filter(Boolean));
    const hip = avg([11, 12].map(ok).filter(Boolean));
    const knee = avg([13, 14].map(ok).filter(Boolean));
    const nose = ok(0);
    const headTop = nose ? nose[1] - (sh ? Math.max(10, (sh[1] - nose[1]) * 0.65) : bh * 0.12) : by;
    let estH = 0, footX = bx + bw / 2;
    if (hip) {
      footX = hip[0];
      if (knee && knee[1] > hip[1] + 5) estH = (knee[1] - headTop) / 0.72;
      else estH = (hip[1] - headTop) / 0.47;
    } else if (sh && nose && sh[1] > nose[1] + 4) {
      footX = sh[0];
      estH = (sh[1] - headTop) / 0.19;
    }
    if (!estH || estH < bh || estH > H * 4.5) return null;
    const pt = [footX, headTop + estH];
    pt.estimated = true;
    pt.estTop = headTop;
    pt.estH = estH;
    return pt;
  }

  // ------------------------------------------------------------------ Marching Squares contour extractor
  function smoothPoly(pts, passes = 2) {
    let cur = pts;
    for (let p = 0; p < passes; p++) {
      const n = cur.length;
      if (n < 6) break;
      cur = cur.map((pt, i) => {
        const a = cur[(i + n - 1) % n], b = cur[(i + 1) % n];
        return [(a[0] + 2 * pt[0] + b[0]) / 4, (a[1] + 2 * pt[1] + b[1]) / 4];
      });
    }
    return cur;
  }

  function resamplePoly(pts, target = 44) {
    if (pts.length <= target) return pts;
    const step = pts.length / target, out = [];
    for (let i = 0; i < target; i++) out.push(pts[Math.floor(i * step)]);
    return out;
  }

  /** Extract closed iso-contour of scalar field f[y*gw + x] > 0 on a padded grid (edges must be <= 0). */
  function marchingContour(field, gw, gh, toPx) {
    const pos = (x, y) => field[y * gw + x] > 0;
    const val = (x, y) => field[y * gw + x];
    const adj = new Map();
    const ptMap = new Map();

    const edgePt = (kind, ex, ey, v1, v2) => {
      const key = `${kind}:${ex}:${ey}`;
      if (!ptMap.has(key)) {
        let t = v1 / (v1 - v2);
        t = Math.max(0.02, Math.min(0.98, t));
        ptMap.set(key, kind === 'H' ? [ex + t, ey] : [ex, ey + t]);
      }
      return key;
    };

    const link = (from, to) => { adj.set(from, to); };

    for (let y = 0; y < gh - 1; y++) {
      for (let x = 0; x < gw - 1; x++) {
        const vTL = val(x, y), vTR = val(x + 1, y), vBR = val(x + 1, y + 1), vBL = val(x, y + 1);
        const iTL = vTL > 0, iTR = vTR > 0, iBR = vBR > 0, iBL = vBL > 0;
        if (iTL === iTR && iTR === iBR && iBR === iBL) continue;
        // CW edges around cell: top(TL->TR), right(TR->BR), bottom(BR->BL), left(BL->TL)
        const io = [], oi = [];
        const chk = (a, b, va, vb, kind, ex, ey, flip) => {
          if (a === b) return;
          const k = edgePt(kind, ex, ey, flip ? vb : va, flip ? va : vb);
          if (a && !b) io.push({ k, dir: kind });
          else oi.push({ k, dir: kind });
        };
        chk(iTL, iTR, vTL, vTR, 'H', x, y, false);
        chk(iTR, iBR, vTR, vBR, 'V', x + 1, y, false);
        chk(iBR, iBL, vBR, vBL, 'H', x, y + 1, true);
        chk(iBL, iTL, vBL, vTL, 'V', x, y, true);
        if (io.length === 1 && oi.length === 1) {
          link(io[0].k, oi[0].k);
        } else if (io.length === 2 && oi.length === 2) {
          const vc = (vTL + vTR + vBR + vBL) * 0.25;
          const nextCW = (vc > 0) === iTL;
          if (nextCW) {
            link(io[0].k, oi[0].k); link(io[1].k, oi[1].k);
          } else {
            link(io[0].k, oi[1].k); link(io[1].k, oi[0].k);
          }
        }
      }
    }

    if (adj.size < 6) return null;
    const visited = new Set();
    let best = null;
    for (const start of adj.keys()) {
      if (visited.has(start)) continue;
      const loop = [];
      let cur = start;
      while (cur && !visited.has(cur)) {
        visited.add(cur);
        loop.push(ptMap.get(cur));
        cur = adj.get(cur);
        if (cur === start) break;
      }
      if (cur === start && loop.length >= 6 && (!best || loop.length > best.length)) best = loop;
    }
    if (!best) return null;
    return smoothPoly(resamplePoly(best, 44).map(p => toPx(p[0], p[1])), 2);
  }

  /** Extract true body contour from BodyPix binary mask inside bbox (supports concavities & limbs). */
  function outlineFromMask(mask, d, W, H) {
    const mw = mask.width, mh = mask.height, data = mask.data;
    const [bx, by, bw, bh] = d.bbox;
    if (!bw || !bh) return null;
    const padX = bw * 0.12, padY = bh * 0.08;
    const rx0 = bx - padX, ry0 = by - padY, rw = bw + padX * 2, rh = bh + padY * 2;
    const gw = 36, gh = 48;
    const raw = new Uint8Array(gw * gh);
    let count = 0;
    for (let gy = 1; gy < gh - 1; gy++) {
      const py = ry0 + ((gy - 0.5) / (gh - 2)) * rh;
      const my = Math.round((py / H) * mh);
      if (my < 0 || my >= mh) continue;
      for (let gx = 1; gx < gw - 1; gx++) {
        const px = rx0 + ((gx - 0.5) / (gw - 2)) * rw;
        const mx = Math.round((px / W) * mw);
        if (mx < 0 || mx >= mw) continue;
        if (data[my * mw + mx]) { raw[gy * gw + gx] = 1; count++; }
      }
    }
    if (count < 28) return null;
    const field = new Float32Array(gw * gh).fill(-1);
    for (let gy = 1; gy < gh - 1; gy++) {
      for (let gx = 1; gx < gw - 1; gx++) {
        let s = 0;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) s += raw[(gy + dy) * gw + (gx + dx)];
        field[gy * gw + gx] = (s / 9) - 0.38;
      }
    }
    return marchingContour(field, gw, gh, (gx, gy) => [
      rx0 + ((gx - 0.5) / (gw - 2)) * rw,
      ry0 + ((gy - 0.5) / (gh - 2)) * rh
    ]);
  }

  function distToSeg(px, py, ax, ay, bx, by) {
    const dx = bx - ax, dy = by - ay;
    const l2 = dx * dx + dy * dy;
    const t = l2 > 1e-6 ? Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / l2)) : 0;
    return Math.hypot(px - (ax + dx * t), py - (ay + dy * t));
  }

  /**
   * Build an articulated person silhouette polygon from MoveNet's 17 keypoints
   * by evaluating head/torso/limb capsules onto a compact grid and extracting the
   * concave boundary contour via Marching Squares.
   */
  function bodyOutlineFromKp(kp, bbox) {
    const [bx, by, bw, bh] = bbox;
    if (!bw || !bh) return null;
    const ok = (i, thr = 0.16) => kp[i] && kp[i][2] > thr ? [kp[i][0], kp[i][1]] : null;

    const nose = ok(0), le = ok(1), re = ok(2), lear = ok(3), rear = ok(4);
    let lsh = ok(5), rsh = ok(6), lel = ok(7), rel = ok(8), lwr = ok(9), rwr = ok(10);
    let lhip = ok(11), rhip = ok(12), lkn = ok(13), rkn = ok(14), lank = ok(15), rank = ok(16);

    const anyBody = lsh || rsh || lhip || rhip || lel || rel;
    const face = [nose, le, re, lear, rear].filter(Boolean);
    if (!anyBody && face.length < 3) return null;

    // Infer missing paired torso anchors so side/cropped poses still form a solid body
    const shDist = (lsh && rsh) ? Math.hypot(lsh[0] - rsh[0], lsh[1] - rsh[1]) : 0;
    const hipDist = (lhip && rhip) ? Math.hypot(lhip[0] - rhip[0], lhip[1] - rhip[1]) : 0;
    const unit = Math.max(shDist || hipDist * 1.15 || bw * 0.42, bh * 0.14, 12);

    if (lsh && !rsh) rsh = [Math.min(bx + bw * 0.85, lsh[0] + unit * 0.55), lsh[1]];
    if (rsh && !lsh) lsh = [Math.max(bx + bw * 0.15, rsh[0] - unit * 0.55), rsh[1]];
    if (!lsh && !rsh) {
      const shY = face.length ? Math.min(by + bh * 0.35, Math.max(...face.map(p => p[1])) + unit * 0.55) : by + bh * 0.25;
      const cx = face.length ? face.reduce((s, p) => s + p[0], 0) / face.length : bx + bw / 2;
      lsh = [cx - unit * 0.48, shY];
      rsh = [cx + unit * 0.48, shY];
    }

    const shMid = [(lsh[0] + rsh[0]) / 2, (lsh[1] + rsh[1]) / 2];
    const shHalf = Math.max(Math.hypot(rsh[0] - lsh[0], rsh[1] - lsh[1]) / 2, unit * 0.35);

    if (lhip && !rhip) rhip = [lhip[0] + shHalf * 1.1, lhip[1]];
    if (rhip && !lhip) lhip = [rhip[0] - shHalf * 1.1, rhip[1]];
    if (!lhip && !rhip) {
      const hipY = Math.min(by + bh * 0.94, shMid[1] + Math.max(bh * 0.45, unit * 1.45));
      lhip = [shMid[0] - shHalf * 0.72, hipY];
      rhip = [shMid[0] + shHalf * 0.72, hipY];
    }
    const hipMid = [(lhip[0] + rhip[0]) / 2, (lhip[1] + rhip[1]) / 2];
    const waistMid = [shMid[0] * 0.45 + hipMid[0] * 0.55, shMid[1] * 0.45 + hipMid[1] * 0.55];

    // Head centre and radius
    const headR = Math.max(shHalf * 0.52, unit * 0.27);
    const headC = face.length
      ? [face.reduce((s, p) => s + p[0], 0) / face.length, face.reduce((s, p) => s + p[1], 0) / face.length - headR * 0.15]
      : [shMid[0], Math.max(by + headR, shMid[1] - headR * 1.45)];

    const caps = []; // [ax, ay, bx, by, r]
    const addCap = (a, b, r) => { if (a && b) caps.push([a[0], a[1], b[0], b[1], r]); };

    // Head + neck
    addCap(headC, [headC[0], headC[1] - headR * 0.15], headR);
    addCap(headC, shMid, headR * 0.55);

    // Tapered torso (shoulders -> waist -> hips, plus angled side contours)
    const shR = shHalf * 0.38;
    const torsoR = Math.max(shHalf * 0.76, Math.hypot(rhip[0] - lhip[0], rhip[1] - lhip[1]) * 0.48);
    addCap(lsh, rsh, shR);
    addCap(shMid, waistMid, torsoR);
    addCap(waistMid, hipMid, torsoR * 0.92);
    addCap(lsh, lhip, shR * 0.72);
    addCap(rsh, rhip, shR * 0.72);
    addCap(lhip, rhip, shR * 0.68);

    // Arms
    const armR = Math.max(shHalf * 0.25, 4);
    if (lel) { addCap(lsh, lel, armR); if (lwr) addCap(lel, lwr, armR * 0.85); }
    if (rel) { addCap(rsh, rel, armR); if (rwr) addCap(rel, rwr, armR * 0.85); }

    // Legs
    const legR = Math.max(shHalf * 0.30, 5);
    if (lkn) {
      addCap(lhip, lkn, legR);
      if (lank) addCap(lkn, lank, legR * 0.8);
    } else if (by + bh > hipMid[1] + legR * 1.4) {
      addCap(lhip, [lhip[0], by + bh * 0.96], legR * 0.9);
    }
    if (rkn) {
      addCap(rhip, rkn, legR);
      if (rank) addCap(rkn, rank, legR * 0.8);
    } else if (by + bh > hipMid[1] + legR * 1.4) {
      addCap(rhip, [rhip[0], by + bh * 0.96], legR * 0.9);
    }

    // Bounding region around all capsules + margin
    let minX = bx, minY = by, maxX = bx + bw, maxY = by + bh;
    for (const c of caps) {
      minX = Math.min(minX, c[0] - c[4], c[2] - c[4]);
      maxX = Math.max(maxX, c[0] + c[4], c[2] + c[4]);
      minY = Math.min(minY, c[1] - c[4], c[3] - c[4]);
      maxY = Math.max(maxY, c[1] + c[4], c[3] + c[4]);
    }
    const padX = (maxX - minX) * 0.1 + 4, padY = (maxY - minY) * 0.08 + 4;
    const rx0 = minX - padX, ry0 = minY - padY, rw = (maxX - minX) + padX * 2, rh = (maxY - minY) + padY * 2;
    const gw = 44, gh = 56;
    const field = new Float32Array(gw * gh).fill(-1);
    for (let gy = 1; gy < gh - 1; gy++) {
      const py = ry0 + ((gy - 0.5) / (gh - 2)) * rh;
      for (let gx = 1; gx < gw - 1; gx++) {
        const px = rx0 + ((gx - 0.5) / (gw - 2)) * rw;
        let best = -1e9;
        for (let i = 0; i < caps.length; i++) {
          const c = caps[i];
          const v = c[4] - distToSeg(px, py, c[0], c[1], c[2], c[3]);
          if (v > best) best = v;
        }
        field[gy * gw + gx] = best;
      }
    }
    return marchingContour(field, gw, gh, (gx, gy) => [
      rx0 + ((gx - 0.5) / (gw - 2)) * rw,
      ry0 + ((gy - 0.5) / (gh - 2)) * rh
    ]);
  }

  /** Clean silhouette contour for person boxes when no keypoints/mask were recovered (never a square box). */
  function fallbackPersonOutline(bbox) {
    const [bx, by, bw, bh] = bbox;
    if (!bw || !bh) return null;
    const norm = [
      [0.50, 0.01], [0.60, 0.03], [0.64, 0.11], [0.59, 0.19], [0.76, 0.23],
      [0.89, 0.30], [0.92, 0.52], [0.81, 0.56], [0.74, 0.42], [0.73, 0.62],
      [0.74, 0.98], [0.57, 0.98], [0.50, 0.62], [0.43, 0.98], [0.26, 0.98],
      [0.27, 0.62], [0.26, 0.42], [0.19, 0.56], [0.08, 0.52], [0.11, 0.30],
      [0.24, 0.23], [0.41, 0.19], [0.36, 0.11], [0.40, 0.03]
    ];
    return smoothPoly(norm.map(([sx, sy]) => [bx + sx * bw, by + sy * bh]), 1);
  }

  /** Normalise a detection's shape relative to a reference bbox: s = 0..1 left->right, t = 0..1 bottom->top. */
  function normShape(d, box) {
    const [bx, by, bw, bh] = box || d.bbox;
    const n = (x, y) => [+((x - bx) / (bw || 1)).toFixed(3), +((by + bh - y) / (bh || 1)).toFixed(3)];
    return {
      kp: d.kp ? d.kp.map(k => [...n(k[0], k[1]), +k[2].toFixed(2)]) : null,
      ol: d.outline ? d.outline.map(p => n(p[0], p[1])) : null,
    };
  }

  const api = { Detector, KP, EDGES, normShape, footPoint, estimateFoot, bodyOutlineFromKp, outlineFromMask, fallbackPersonOutline, dedupePeople };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.EyeDetector = api;
})(typeof window !== 'undefined' ? window : globalThis);
