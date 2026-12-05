/* Runs marker detection off the main thread. */
importScripts('/js/geom.js', '/js/markers.js');
self.onmessage = (e) => {
  const { id, width, height, buf } = e.data;
  const t0 = performance.now();
  let dets = [];
  try { dets = Markers.detect({ data: new Uint8ClampedArray(buf), width, height }); } catch (err) { dets = []; }
  self.postMessage({ id, dets, ms: performance.now() - t0 });
};
