
'use strict';

(() => {
  const lookup = id => document.getElementById(id);
  const data = JSON.parse(lookup('gpu-evidence').textContent);
  const tabs = [...document.querySelectorAll('.lab-tabs [role=tab]')];
  const pct = amount => (100 * amount).toFixed(1) + '%';
  const meanAccuracy = entry => pct(entry.mean);
  const meanSpread = entry => pct(entry.mean) + ' ± ' + (100 * entry.sd).toFixed(1) + ' 个百分点';
  const kib = bytes => (bytes / 1024).toFixed(1) + ' KiB';
  const names = {
    rf_text: '相位特征＋文本', audio_text: '伪音频编码＋文本',
    fusion_text: '融合＋文本', fusion_shuffled: '融合＋同类错配视频',
    fusion_paired: '融合＋同步视频', random: '随机真实样本',
    herding: '代表性真实样本', trajectory: '轨迹匹配合成样本', full: '全量真实样本',
    new_only: '仅新类更新', replay: '每类 10 窗回放', replay_kd: '回放＋输出蒸馏', joint: '全量重训',
  };

  function rows(id, content) {
    const table = lookup(id);
    table.replaceChildren(...content.map(([name, ...values]) => {
      const tr = document.createElement('tr');
      const title = document.createElement('th');
      title.scope = 'row';
      title.textContent = name;
      tr.append(title);
      for (const value of values) {
        const cell = document.createElement('td');
        cell.textContent = value;
        tr.append(cell);
      }
      return tr;
    }));
  }

  function activate(tab, focus = false) {
    for (const candidate of tabs) {
      const chosen = candidate === tab;
      candidate.setAttribute('aria-selected', String(chosen));
      candidate.tabIndex = chosen ? 0 : -1;
      lookup(candidate.getAttribute('aria-controls')).hidden = !chosen;
    }
    if (focus) tab.focus();
  }
  tabs.forEach((tab, i) => {
    tab.addEventListener('click', () => activate(tab));
    tab.addEventListener('keydown', event => {
      const offsets = { ArrowLeft: -1, ArrowRight: 1 };
      if (!Object.hasOwn(offsets, event.key)) return;
      event.preventDefault();
      activate(tabs[(i + offsets[event.key] + tabs.length) % tabs.length], true);
    });
  });

  function status(id, value, explanation) {
    const headline = document.createElement('strong');
    headline.textContent = value;
    const detail = document.createElement('p');
    detail.textContent = explanation;
    lookup(id).replaceChildren(headline, detail);
  }

  const foldMenu = lookup('zero-fold');
  const clipMenu = lookup('zero-clip');
  const scopeMenu = lookup('zero-scope');
  for (const [i, fold] of data.folds.entries()) {
    foldMenu.append(new Option('第 ' + (i + 1) + ' 折　' + fold.unseen.map(label => data.labels[label]).join('、'), i));
  }

  function showZero() {
    const selected = data.folds[Number(foldMenu.value)];
    const window = selected.clips[Number(clipMenu.value)];
    const restricted = scopeMenu.value === 'restricted';
    const scores = scopeMenu.value === 'calibrated' ? window.calibrated : window.raw;
    const allowed = scores.map((score, index) => ({ score, label: data.labelOrder[index] }))
      .filter(({ label }) => !restricted || selected.unseen.includes(label))
      .sort((a,b) => b.score - a.score);
    const action = data.labels[allowed[0].label];
    status('zero-prediction', '预测为' + action, '实际标签为' + data.labels[window.actual] + '，窗口 ' + window.key + '。');
    rows('zero-scores', allowed.slice(0, 3).map(entry => [data.labels[entry.label], entry.score.toFixed(3)]));
  }

  function fillClips() {
    const selected = data.folds[Number(foldMenu.value)];
    clipMenu.replaceChildren(...selected.clips.map((clip, index) =>
      new Option(clip.key + '　' + data.labels[clip.actual], index)));
    const example = selected.clips.findIndex(clip => clip.key === '09_29_02');
    if (example !== -1) clipMenu.value = String(example);
    showZero();
  }

  foldMenu.addEventListener('change', fillClips);
  clipMenu.addEventListener('change', showZero);
  scopeMenu.addEventListener('change', showZero);
  rows('zero-aggregate', Object.entries(data.zero).map(([method, results]) =>
    [names[method], meanAccuracy(results.unseen_only)]));
  rows('zero-calibration', Object.entries(data.calibration).map(([id, result]) =>
    [id === 'calibrated' ? '校准后' : '原分数',
      meanAccuracy(result.seen), meanAccuracy(result.unseen), meanAccuracy(result.hmean)]));
  fillClips();

  function showIncrement() {
    rows('gpu-increment-results', Object.entries(data.incremental[lookup('gpu-stage').value])
      .map(([id, result]) => [names[id], meanAccuracy(result.overall), meanAccuracy(result.old),
        meanAccuracy(result.new), (100 * result.forgetting.mean).toFixed(1) + ' pp']));
  }
  lookup('gpu-stage').addEventListener('change', showIncrement);
  showIncrement();

  function showDistill() {
    const budget = lookup('budget').value;
    const isFull = budget === '120';
    const methods = isFull ? ['full'] : ['random','herding','trajectory'];
    rows('distill-aggregate', methods.map(id => {
      const result = data.distill[id][budget];
      return [names[id], meanSpread(result.accuracy), kib(result.feature_bytes)];
    }));
    const full = data.distill.full['120'];
    if (isFull) {
      status('distill-footprint', kib(full.feature_bytes), '全量真实训练特征，共 1,440 个窗口。');
    } else {
      const result = data.distill.trajectory[budget];
      status('distill-footprint', (120 / Number(budget)) + ' 倍压缩',
        '保留 ' + result.training_windows + ' 条合成特征，共 ' + kib(result.feature_bytes) + '。');
    }
    lookup('distill-reference').textContent = '全量对照为 ' + meanSpread(full.accuracy) + '，特征载荷 ' +
      kib(full.feature_bytes) + '。载荷按 136 维 Float32 计算。';
  }
  lookup('budget').addEventListener('change', showDistill);
  showDistill();
})();

