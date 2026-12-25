import assert from 'node:assert/strict';
import test from 'node:test';
import { readInputs } from '../scripts/load-data.mjs';
import { describeStage } from '#lab';
import { PhasePlayer } from '#waveform';
import { WINDOW_SIZE } from '#rfid';

test('扩类说明使用所选阶段的数据，基础模型不显示旧类比较', async () => {
  const { gpu: { incremental } } = await readInputs();
  assert.match(describeStage(incremental[1]), /54\.2%/);
  assert.doesNotMatch(describeStage(incremental[1]), /旧类准确率/);
  assert.match(describeStage(incremental[2]), /40\.2%/);
  assert.match(describeStage(incremental[3]), /23\.0%/);
  const changed = structuredClone(incremental[3]);
  changed.replay.old.mean = 0.654;
  assert.match(describeStage(changed), /65\.4%/);
});

test('拖动进度、切换片段和播放结束时，按钮与当前时间同步', t => {
  const original = globalThis.ResizeObserver;
  globalThis.ResizeObserver = class { observe() {} };
  t.after(() => {
    if (original === undefined) delete globalThis.ResizeObserver;
    else globalThis.ResizeObserver = original;
  });
  const control = new EventTarget();
  const button = new EventTarget();
  const readout = {};
  const player = new PhasePlayer({ clientWidth: 0 }, control, readout, button);
  const clip = { phase: new Float32Array(WINDOW_SIZE) };
  player.setClip(clip);
  function seek(ms, label) {
    control.value = String(ms);
    control.dispatchEvent(new Event('input'));
    assert.equal(button.textContent, label);
    assert.equal(readout.value, (ms / 1000).toFixed(2) + ' s');
  }
  seek(2200, '继续回放');
  seek(5000, '播放 5 秒');
  seek(1000, '继续回放');
  player.setClip(clip);
  assert.equal(readout.value, '0.00 s');
  assert.equal(button.textContent, '播放 5 秒');
  seek(3000, '继续回放');
  seek(0, '播放 5 秒');
});
