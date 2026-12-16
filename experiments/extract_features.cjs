
'use strict';
const fs = require('node:fs');
const { DIMENSIONS, WINDOW_SIZE, extractFeatures } = require('./edge/core.js');
const bytes = fs.readFileSync(process.argv[2]);
const phase = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
if (phase.length % WINDOW_SIZE !== 0) throw new Error('Invalid phase buffer');
const output = new Float32Array(phase.length / WINDOW_SIZE * DIMENSIONS);
for (let row = 0; row < phase.length / WINDOW_SIZE; row++) {
  output.set(extractFeatures(phase.subarray(row * WINDOW_SIZE, (row + 1) * WINDOW_SIZE)), row * DIMENSIONS);
}
fs.writeFileSync(process.argv[3], Buffer.from(output.buffer));

