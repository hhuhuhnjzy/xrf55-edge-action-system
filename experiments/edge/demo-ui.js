'use strict';

(() => {
  const core = rfidCore;
  const get = id => document.getElementById(id);
  const data = JSON.parse(get('rfid-data').textContent);
  const floats = encoded => new Float32Array(Uint8Array.from(atob(encoded), c => c.charCodeAt(0)).buffer);
  const features = core.rowsFromBuffer(data.index, floats(data.features), core.DIMENSIONS, 'features');
  const recordings = core.rowsFromBuffer(data.demo, floats(data.recordings), core.WINDOW_SIZE, 'phase');
  const byId = new Map(recordings.map(row => [core.sampleId(row), row]));
  const validation = features.filter(row => row.split === 'validation');
  const training = core.BATCHES.map(batch =>
    features.filter(row => row.split === 'train' && batch.includes(row.label)));
  const base = core.createBase(training[0]);
  let active = base;
  const defaultClip = '09_39_01';
  const jumpingJackClip = '10_29_01';
  const list = get('catalog');

  for (const label of core.BATCHES.flat()) {
    const group = document.createElement('optgroup');
    group.label = core.LABELS[label];
    for (const recording of recordings.filter(row => row.label === label)) {
      const id = core.sampleId(recording);
      group.append(new Option(core.LABELS[label] + '  ' + id, id));
    }
    list.append(group);
  }

  function status(title, detail, type = '') {
    const node = get('event');
    const message = document.createElement('strong');
    const body = document.createElement('p');
    message.textContent = title;
    body.textContent = detail;
    node.className = ('event ' + type).trim();
    node.replaceChildren(message, body);
  }

  function drawWaveform(row) {
    const canvas = get('waveform');
    const ratio = window.devicePixelRatio || 1;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    canvas.width = width * ratio;
    canvas.height = height * ratio;
    const ctx = canvas.getContext('2d');
    ctx.scale(ratio, ratio);
    ctx.font = '11px sans-serif';

    const traces = [4, 11, 19].map((tag, index) => {
      const values = [0];
      const start = (tag - 1) * core.POINTS;
      for (let i = 1; i < core.POINTS; i++) {
        values.push(values[i - 1] + core.wrapPhase(row.phase[start + i] - row.phase[start + i - 1]));
      }
      return { values, color: ['#007d73', '#416eb5', '#a45b31'][index] };
    });
    const extent = Math.max(0.5, Math.ceil(Math.max(...traces.flatMap(t => t.values.map(Math.abs))) * 2) / 2);
    const left = 39, top = 12, right = width - 12, bottom = height - 26;
    const x = fraction => left + fraction * (right - left);
    const y = value => top + (extent - value) / (2 * extent) * (bottom - top);
    ctx.strokeStyle = '#dce6ef';
    ctx.fillStyle = '#5a6d80';
    for (let i = 0; i <= 5; i++) {
      const point = x(i / 5);
      ctx.beginPath(); ctx.moveTo(point, top); ctx.lineTo(point, bottom); ctx.stroke();
      ctx.textAlign = i === 5 ? 'right' : 'center';
      ctx.fillText(i + 's', point, height - 8);
    }
    ctx.textAlign = 'right';
    for (const value of [-extent, 0, extent]) {
      const point = y(value);
      ctx.beginPath(); ctx.moveTo(left, point); ctx.lineTo(right, point); ctx.stroke();
      ctx.fillText(value.toFixed(1), left - 7, point + 4);
    }

    for (const { values, color } of traces) {
      ctx.beginPath();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      ctx.moveTo(left, y(values[0]));
      for (let i = 1; i < values.length; i++) ctx.lineTo(x(i / (values.length - 1)), y(values[i]));
      ctx.stroke();
    }
  }

  function selectClip(id = list.value) {
    list.value = id;
    drawWaveform(byId.get(id));
    const prompt = document.createElement('p');
    prompt.className = 'subtle';
    prompt.textContent = '使用当前版本识别这段 5 秒数据。';
    get('result').replaceChildren(prompt);
  }

  function updateVersionView() {
    const labels = active.classifier.labels;
    get('serving-version').textContent = 'V' + active.version + ' 正在识别  ·  ' + labels.length + ' 类动作';
    get('serving-actions').textContent = labels.map(label => core.LABELS[label]).join('、');
    const stages = core.BATCHES.map((batch, index) => {
      const item = document.createElement('li');
      const version = document.createElement('strong');
      const action = document.createElement('span');
      const state = document.createElement('span');
      const number = index + 1;
      version.textContent = 'V' + number;
      action.textContent = batch.map(label => core.LABELS[label]).join('、');
      state.className = 'stage-status' + (number === active.version ? ' current' : '');
      state.textContent = number === active.version ? '当前' : number < active.version ? '历史' : '待发布';
      item.append(version, action, state);
      return item;
    });
    get('stages').replaceChildren(...stages);
    get('release').disabled = active.version >= core.BATCHES.length;
    get('inject').disabled = get('release').disabled;
    get('rollback').disabled = !active.previous;
  }

  function showResult() {
    const row = byId.get(list.value);
    const t0 = performance.now();
    const features = core.extractFeatures(row.phase);
    const label = core.predict(active.classifier, features);
    const elapsed = performance.now() - t0;
    const headline = document.createElement('strong');
    headline.textContent = core.LABELS[label];
    const detail = document.createElement('p');
    detail.textContent = '数据标签为' + core.LABELS[row.label] +
      (active.classifier.labels.includes(row.label) ? '' : '（当前版本未收录此类）') + '。';
    const meta = document.createElement('p');
    meta.className = 'subtle';
    meta.textContent = '片段 ' + core.sampleId(row) + '，V' + active.version +
      '，浏览器本次计算 ' + elapsed.toFixed(2) + ' ms';
    get('result').replaceChildren(headline, detail, meta);
  }

  function release(faulty) {
    const index = active.version;
    const labels = core.BATCHES[index];
    if (!labels) return;
    const rows = faulty ? training[index].map(row => ({
      ...row, label: labels.find(label => label !== row.label),
    })) : training[index];
    const checked = core.evaluateUpdate(active, rows, validation, labels);
    const pct = value => (100 * value).toFixed(2);
    const oldChange = checked.oldDrop >= 0 ? '下降 ' + pct(checked.oldDrop) : '提升 ' + pct(-checked.oldDrop);
    const details = '验证旧类' + oldChange + ' 个百分点，新类准确率 ' + pct(checked.newAfter.rate) + '%。';
    if (checked.passed) {
      active = checked.candidate;
      updateVersionView();
      selectClip();
      status('V' + active.version + ' 已通过验证并发布', details, 'good');
    } else {
      const heading = faulty ? '错标更新被拒绝' : '候选版本未达到发布门槛';
      status(heading + '，继续使用 V' + active.version, details, 'warn');
    }
  }

  list.addEventListener('change', () => selectClip());
  get('jumping-jack').addEventListener('click', () => selectClip(jumpingJackClip));
  get('predict').addEventListener('click', showResult);
  get('release').addEventListener('click', () => release(false));
  get('inject').addEventListener('click', () => release(true));
  get('rollback').addEventListener('click', () => {
    if (!active.previous) return;
    active = active.previous;
    updateVersionView();
    selectClip();
    status('已回滚到 V' + active.version, '旧版本的参数与动作列表已恢复。');
  });
  get('reset').addEventListener('click', () => {
    active = base;
    updateVersionView();
    selectClip(defaultClip);
    status('V1 基础模型已就绪', '每个基础动作使用 120 个训练窗口。');
  });
  new ResizeObserver(() => drawWaveform(byId.get(list.value))).observe(get('waveform'));
  get('reset').click();
})();
