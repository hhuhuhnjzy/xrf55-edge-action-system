import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import { readInputs } from '../scripts/load-data.mjs';
import { DIMENSIONS, sampleId } from '#rfid';

test('实验预处理脚本与演示的 48 条回放特征逐字节一致', async t => {
  const tmp = await mkdtemp(join(tmpdir(), 'xrf55-'));
  t.after(() => rm(tmp, { recursive: true, force: true }));
  const root = fileURLToPath(new URL('../', import.meta.url));
  const path = join(tmp, 'output.f32');
  execFileSync(process.execPath, ['experiments/extract_features.mjs', 'data/recordings.f32', path], { cwd: root });
  const { manifest, features } = await readInputs();
  const stride = DIMENSIONS * Float32Array.BYTES_PER_ELEMENT;
  const indices = new Map(manifest.entries.map((entry, i) => [sampleId(entry), i]));
  const rows = manifest.demo.map(clip => {
    const start = indices.get(sampleId(clip)) * stride;
    return features.subarray(start, start + stride);
  });
  assert.equal(rows.length, 48);
  assert.ok(Buffer.concat(rows).equals(await readFile(path)));
});
