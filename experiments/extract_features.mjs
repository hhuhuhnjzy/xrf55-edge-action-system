import { readFileSync, writeFileSync } from 'node:fs';
import { endianness } from 'node:os';
import { DIMENSIONS, WINDOW_SIZE, extractFeatures } from '../src/domain/rfid.mjs';
import { floatsFromBytes } from '../src/domain/corpus.mjs';

const phase = floatsFromBytes(readFileSync(process.argv[2]));
if (!phase.length || phase.length % WINDOW_SIZE !== 0 || !phase.every(Number.isFinite)) {
  throw new Error('Invalid phase buffer');
}
const output = new Float32Array(phase.length / WINDOW_SIZE * DIMENSIONS);
for (let row = 0; row < phase.length / WINDOW_SIZE; row++) {
  const start = row * WINDOW_SIZE;
  output.set(extractFeatures(phase.subarray(start, start + WINDOW_SIZE)), row * DIMENSIONS);
}
const bytes = Buffer.from(output.buffer);
writeFileSync(process.argv[3], endianness() === 'LE' ? bytes : bytes.swap32());
