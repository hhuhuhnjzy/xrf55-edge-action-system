import { kib, node, option, percent, points, table } from '#dom';

const models = {
  rf_text: '相位特征＋文本', audio_text: '伪音频特征＋文本', fusion_text: '融合＋文本',
  fusion_shuffled: '融合＋错配视频', fusion_paired: '融合＋同步视频',
  new_only: '仅新类更新', replay: '每类 10 窗回放', replay_kd: '回放＋输出蒸馏',
  joint: '全量重训', shared_base: '基础模型',
  random: '随机真实样本', herding: '代表性真实样本', trajectory: '合成特征', full: '全量真实训练',
};

function card(title, context) {
  const content = node('article','card lab-card');
  const heading = node('div','card-heading');
  const copy = node('div');
  copy.append(node('h2','',title), node('p','',context));
  heading.append(copy);
  content.append(heading);
  return content;
}

function labSelect(title, entries) {
  const label=node('label','',title);
  const select=node('select');
  select.append(...entries.map(([id,display])=>option(id,display)));
  label.append(select);
  return {label,select};
}

function scroller(element) {
  const wrapper=node('div','table-wrap');
  wrapper.append(element);
  return wrapper;
}

function zeroShotExample(data) {
  const example=card('单窗预测复查','从实验保存的分数重算候选排名。');
  const fold=labSelect('留出的动作',data.folds.map((f,i)=>[i,f.unseen.map(label=>data.labels[label]).join('、')]));
  const clip=labSelect('测试片段',[]);
  const scope=labSelect('候选与分数',[
    ['calibrated','12 类，校准分数'],['raw','12 类，原始分数'],
    ['restricted','仅 3 个未见类'],
  ]);
  const controls=node('div','lab-controls');
  controls.append(fold.label,clip.label,scope.label);
  const result=node('div','lab-result');
  const ranking=node('div','table-wrap');
  example.append(controls,result,ranking);

  function show() {
    const selected=data.folds[Number(fold.select.value)];
    const window=selected.clips[Number(clip.select.value)];
    const scores=scope.select.value==='calibrated'?window.calibrated:window.raw;
    const candidates=scores.map((score,index)=>({score,label:data.labelOrder[index]}))
      .filter(entry=>scope.select.value!=='restricted'||selected.unseen.includes(entry.label))
      .sort((a,b)=>b.score-a.score);
    result.replaceChildren(node('strong','','预测为'+data.labels[candidates[0].label]),
      node('p','',window.key+' 的实际标签为'+data.labels[window.actual]+'。'));
    ranking.replaceChildren(table(['动作','匹配分数'],candidates.slice(0,3)
      .map(entry=>[data.labels[entry.label],entry.score.toFixed(3)])));
  }
  function setClips() {
    const chosen=data.folds[Number(fold.select.value)];
    clip.select.replaceChildren(...chosen.clips.map((entry,i)=>option(i,entry.key+' '+data.labels[entry.actual])));
    const preferred=chosen.clips.findIndex(entry=>entry.key==='09_29_02');
    if(preferred>=0) clip.select.value=String(preferred);
    show();
  }
  fold.select.addEventListener('change',setClips);
  clip.select.addEventListener('change',show);
  scope.select.addEventListener('change',show);
  setClips();
  return example;
}

function zeroShots(out, data) {
  const overview=card('四种留类设置的平均结果','每种留类设置运行 3 个随机种子。');
  const accuracy=Object.entries(data.zero).map(([name,m])=>[models[name],percent(m.unseen_only.mean)]);
  overview.append(scroller(table(['训练对照','未见类准确率'],accuracy)));
  const calib=Object.entries(data.calibration).map(([id,m])=>[
    id==='calibrated'?'校准后':'原分数',percent(m.seen.mean),percent(m.unseen.mean),percent(m.hmean.mean),
  ]);
  overview.append(node('h3','result-subheading','12 类共同候选'),scroller(table(['设置','已见','未见','调和平均'],calib)));
  const folds=data.folds.filter(fold=>fold.clips?.length);
  if(folds.length) {
    out.append(zeroShotExample({...data,folds}),overview);
    return;
  }
  const split=card('零样本实验的留类设置','每组留出三种动作作为测试候选。');
  const rows=data.folds.map((fold,index)=>[String(index+1),fold.unseen.map(id=>data.labels[id]).join('、')]);
  split.append(scroller(table(['分组','留出的动作'],rows)));
  out.append(split,overview);
}

export function describeStage(metrics) {
  if (metrics.shared_base) {
    return '基础 6 类准确率为 ' + percent(metrics.shared_base.overall.mean) +
      '。从下一阶段开始，分别评估已学动作和新增动作。';
  }
  const { new_only: only, replay, joint } = metrics;
  return '仅用新类更新时，旧类准确率为 ' + percent(only.old.mean) +
    '。每个旧类回放 10 个窗口后，旧类准确率为 ' + percent(replay.old.mean) +
    '，新类准确率为 ' + percent(replay.new.mean) +
    '。全量重训的旧类准确率为 ' + percent(joint.old.mean) + '。';
}

function incremental(out, data) {
  const panel = card('逐批扩类的 GPU 对照', '同一 MLP 的 6、9、12 类实验，留出人员测试。');
  const stage = labSelect('训练阶段', [[3, '末轮 12 类'], [2, '中间 9 类'], [1, '基础 6 类']]);
  const controls = node('div', 'lab-controls');
  controls.append(stage.label);
  const results = node('div', 'table-wrap');
  panel.append(controls, results);
  const detail = card('各阶段的识别结果', '表中数值为三个随机种子的平均值。');
  const note = node('p', 'notice');
  note.setAttribute('aria-live', 'polite');
  detail.append(note);

  function show() {
    const metrics = data.incremental[stage.select.value];
    const rows = Object.entries(metrics).map(([name, m]) => [
      models[name], percent(m.overall.mean), percent(m.old?.mean ?? null), percent(m.new?.mean ?? null),
      m.forgetting ? points(m.forgetting.mean, 1) + ' 个百分点' : '—',
    ]);
    results.replaceChildren(table(['更新方法', '总体', '旧类', '新类', '遗忘'], rows));
    note.textContent = describeStage(metrics);
  }
  stage.select.addEventListener('change', show);
  show();
  out.append(panel, detail);
}

function distillation(out,data) {
  const panel=card('同一预算下的训练结果','同一个线性分类器使用真实或合成训练特征。');
  const budget=labSelect('每类训练特征数',[[10,'10 条'],[5,'5 条'],[1,'1 条'],[120,'全量 120 条']]);
  const controls=node('div','lab-controls');
  controls.append(budget.label);
  const results=node('div','table-wrap');
  panel.append(controls,results);
  function show() {
    const amount=budget.select.value;
    const methods=amount==='120'?['full']:['random','herding','trajectory'];
    const rows=methods.map(name=>{
      const value=data.distill[name][amount];
      return [models[name],percent(value.accuracy.mean),percent(value.accuracy.sd),kib(value.feature_bytes)];
    });
    results.replaceChildren(table(['数据来源','识别准确率','标准差','特征体积'],rows));
  }
  budget.select.addEventListener('change',show);
  show();
  const detail=card('全量训练对照','训练特征体积按 136 维 Float32 数值计算。');
  const full=data.distill.full['120'];
  detail.append(node('p','notice','全量真实训练的准确率为 '+percent(full.accuracy.mean)+'，特征体积 '+kib(full.feature_bytes)+'。'));
  out.append(panel,detail);
}

export function renderLab(target,direction,evidence) {
  const layout=node('div','columns lab-grid');
  ({zero:zeroShots,incremental,distill:distillation})[direction](layout,evidence);
  target.replaceChildren(layout);
}
