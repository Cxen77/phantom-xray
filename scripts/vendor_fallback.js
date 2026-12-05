#!/usr/bin/env node
// Downloads the phone's backup detector (TensorFlow.js + MoveNet, BodyPix, COCO-SSD) into public/vendor/tfjs so phones
// load it from the hub instead of the internet. Run once on the hub computer while it has internet:
//   node scripts/vendor_fallback.js
// The phone page uses these files when they are present and falls back to the public CDN otherwise.
'use strict';
const fs = require('fs');
const path = require('path');

const OUT = path.join(__dirname, '..', 'public', 'vendor', 'tfjs');
const LIBS = {
  'tf.min.js': 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js',
  'pose-detection.min.js': 'https://cdn.jsdelivr.net/npm/@tensorflow-models/pose-detection@2.1.3/dist/pose-detection.min.js',
  'body-pix.min.js': 'https://cdn.jsdelivr.net/npm/@tensorflow-models/body-pix@2.2.1/dist/body-pix.min.umd.js',
  'coco-ssd.min.js': 'https://cdn.jsdelivr.net/npm/@tensorflow-models/coco-ssd@2.2.3/dist/coco-ssd.min.js',
};
// model.json URL (+ query that must be kept for the weight files) per model
const MODELS = {
  movenet: { url: 'https://tfhub.dev/google/tfjs-model/movenet/multipose/lightning/1/model.json?tfjs-format=file', keepQuery: true },
  bodypix: { url: 'https://storage.googleapis.com/tfjs-models/savedmodel/bodypix/mobilenet/quant2/050/model-stride16.json' },
  cocossd: { url: 'https://storage.googleapis.com/tfjs-models/savedmodel/ssdlite_mobilenet_v2/model.json' },
};

async function get(url, binary) {
  const r = await fetch(url, { redirect: 'follow', headers: { 'User-Agent': 'eye-setup' } });
  if (!r.ok) throw new Error(`${r.status} ${url}`);
  return { body: binary ? Buffer.from(await r.arrayBuffer()) : await r.text(), url: r.url };
}

async function main() {
  fs.mkdirSync(OUT, { recursive: true });
  let bytes = 0;
  for (const [name, url] of Object.entries(LIBS)) {
    const { body } = await get(url, true);
    fs.writeFileSync(path.join(OUT, name), body); bytes += body.length;
    console.log(`  ${name}  ${(body.length / 1e6).toFixed(1)} MB`);
  }
  for (const [name, m] of Object.entries(MODELS)) {
    const dir = path.join(OUT, name); fs.mkdirSync(dir, { recursive: true });
    const { body, url: finalUrl } = await get(m.url);
    const json = JSON.parse(body);
    // tfhub answers with a short-lived signed link: ask tfhub again for each weight file instead of reusing that link
    const base = m.keepQuery ? m.url : finalUrl, q = m.keepQuery ? new URL(m.url).search : '';
    const files = (json.weightsManifest || []).flatMap(g => g.paths);
    for (const f of files) {
      const u = new URL(f, base); if (q) u.search = q;
      const { body: w } = await get(u.toString(), true);
      fs.writeFileSync(path.join(dir, path.basename(f)), w); bytes += w.length;
    }
    // weights are referenced relative to model.json: keep their plain file names
    for (const g of json.weightsManifest || []) g.paths = g.paths.map(p => path.basename(p));
    fs.writeFileSync(path.join(dir, 'model.json'), JSON.stringify(json));
    console.log(`  ${name}/model.json + ${files.length} weight file(s)`);
  }
  fs.writeFileSync(path.join(OUT, 'ok.txt'), new Date().toISOString());
  console.log(`Backup detector saved in public/vendor/tfjs (${(bytes / 1e6).toFixed(1)} MB). Phones now load it from the hub.`);
}

main().catch((e) => { console.error('Download failed:', e.message, '\nPhones will keep loading the backup detector from the internet.'); process.exit(1); });
