// Runs every node test file at the same time (they are independent) and prints each one's output when it is done.
'use strict';
const { spawn } = require('child_process');
const fs = require('fs'), path = require('path'), os = require('os');
const files = fs.readdirSync(__dirname).filter(f => f.endsWith('.test.js')).sort((a, b) => (b === 'hub.test.js') - (a === 'hub.test.js'));
const failed = []; let running = 0;
const t0 = Date.now(), limit = Math.max(2, Math.min(6, os.cpus().length - 2));
(function next() {
  while (running < limit && files.length) {
    const f = files.shift(); running++; let out = '';
    const p = spawn(process.execPath, [path.join(__dirname, f)]);
    p.stdout.on('data', d => out += d); p.stderr.on('data', d => out += d);
    p.on('close', (code) => { running--; if (code !== 0) failed.push(f); console.log('\n=== ' + f + (code ? '  FAILED (exit ' + code + ')' : '') + '\n' + out.trimEnd()); next(); });
  }
  if (!running && !files.length) { console.log(failed.length ? '\nFAILED: ' + failed.join(', ') : '\nall node tests passed (' + ((Date.now() - t0) / 1000).toFixed(0) + ' s)'); process.exit(failed.length ? 1 : 0); }
})();
