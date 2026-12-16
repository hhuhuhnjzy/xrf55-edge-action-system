import { BATCHES, GATE, LABELS, sampleId } from '#rfid';
import { classifyRecording, createCorpus, floatsFromBytes } from '#corpus';
import { VersionManager, readSnapshot, storageKey } from '#versions';
import { createReport } from '#evaluation';
import { PhasePlayer } from '#waveform';
import { renderLab } from '#lab';
import { byId, downloadJson, kib, millis, node, option, percent, points, table } from '#dom';

const startingClip = '09_39_01';
const jumpClip = '10_29_01';
const versionName = version => 'V' + version;
const actionNames = ids => ids.map(id => LABELS[id]).join('、');
const auditLabels = {
  verified: '候选通过验证',
  rejected: '候选验证未通过，继续使用当前版',
  published: '已发布新版',
  rollback: '已回滚到',
};

function decode(data) {
  return floatsFromBytes(Uint8Array.from(atob(data), char => char.charCodeAt(0)));
}

function localStore() {
  try { return window.localStorage; }
  catch { return null; }
}

function metric(label, value, unit) {
  const card=node('article','metric');
  card.append(node('span','',label),node('strong','',value),node('p','',unit));
  return card;
}

function setup(payload, corpus) {
  const storage = localStore();
  const initialSnapshot = readSnapshot(storage);
  let storedSnapshot = JSON.stringify(initialSnapshot);
  let manager = new VersionManager(corpus, initialSnapshot);
  let report = payload.savedReport ?? null;
  let currentClip;
  const play = new PhasePlayer(byId('signal'),byId('seek'),byId('seek-time'),byId('play-signal'));
  const actionFilter = byId('action-filter');
  const sampleMenu = byId('clip-select');

  function persist() {
    let state='版本保存在本次会话';
    try {
      if (storage) {
        const snapshot = JSON.stringify(manager.snapshot());
        storage.setItem(storageKey, snapshot);
        storedSnapshot = snapshot;
        state='版本记录已保存到本机';
      }
    } catch {
      // File permissions or private browsing can disable storage.
    }
    byId('storage-status').textContent=state;
  }

  function updateSide() {
    const text=versionName(manager.active.version)+' · '+manager.active.classifier.labels.length+' 类';
    byId('side-version').textContent=versionName(manager.active.version);
    byId('side-classes').textContent=manager.active.classifier.labels.length+' 类动作';
    byId('recognize-version').textContent=text+'动作';
    byId('prediction-source').textContent=text+'的本地 LDA 分类器';
  }

  function recognize() {
    const value=classifyRecording(manager.active.classifier,currentClip);
    const flagged=!value.supported||value.actual!==value.predicted;
    const result=node('div',flagged?'prediction-hero warn':'prediction-hero');
    result.append(node('span','','预测动作'),node('strong','',LABELS[value.predicted]));
    const extra=!value.supported?' · 当前版本未收录此动作':' · '+(value.actual===value.predicted?'与预测一致':'与预测不同');
    result.append(node('p','','真实标签 '+LABELS[value.actual]+extra));
    const ranking=node('ol','rank');
    for(const item of value.actions.slice(0,3)) {
      const row=node('li');
      row.append(node('span','',LABELS[item.label]),node('span','score',item.score.toFixed(2)));
      ranking.append(row);
    }
    byId('prediction').replaceChildren(result,node('h3','result-subheading','得分最高的三个动作'),ranking);
  }

  function selectClip() {
    currentClip = corpus.byId.get(sampleMenu.value);
    play.setClip(currentClip);
    byId('clip-meta').textContent=sampleId(currentClip)+' · 5 秒 · 显示其中 3 枚标签';
    byId('prediction').replaceChildren(node('p','empty','选择识别片段后，将显示模型预测与各类得分。'));
  }

  function updateSamples(preferred) {
    const id=actionFilter.value;
    const candidates=corpus.clips.filter(clip=>id==='all'||String(clip.label)===id);
    sampleMenu.replaceChildren(...candidates.map(clip=>option(sampleId(clip),sampleId(clip)+'  '+LABELS[clip.label])));
    if(preferred && candidates.some(clip=>sampleId(clip)===preferred)) sampleMenu.value=preferred;
    selectClip();
  }

  const recordedLabels = new Set(corpus.clips.map(clip => clip.label));
  const availableLabels = BATCHES.flat().filter(id => recordedLabels.has(id));
  actionFilter.replaceChildren(option('all', '全部动作'), ...availableLabels.map(id => option(id, LABELS[id])));
  actionFilter.addEventListener('change',()=>updateSamples());
  sampleMenu.addEventListener('change',selectClip);
  const jumpButton = byId('select-jump');
  jumpButton.disabled = !recordedLabels.has(29);
  jumpButton.addEventListener('click',()=>{actionFilter.value='29'; updateSamples(jumpClip);});
  byId('recognition-form').addEventListener('submit',event=>{event.preventDefault(); recognize();});

  function validationTile(title,value,rule,passed) {
    const box=node('div',passed?'validation-tile':'validation-tile warn');
    box.append(node('h3','',title),node('strong','',value),node('p','',rule));
    return box;
  }

  function drawVersions(status = null) {
    const active=manager.active.version;
    const pending=manager.preview;
    const next=manager.nextLabels;
    const steps=BATCHES.map((batch,index)=>{
      const version=index+1;
      const article=node('article',version===active?'version-step current':'version-step');
      const header=node('header');
      header.append(node('strong','',versionName(version)),
        node('span','stage',version===active?'当前版本':version<active?'可回滚版本':'待发布'));
      article.append(header,node('p','',(index===0?'基础类  ':'新增  ')+actionNames(batch)));
      return article;
    });
    byId('version-steps').replaceChildren(...steps);
    byId('next-labels').textContent=next.length ? '下一批新增 '+actionNames(next) : '预置动作已全部上线';
    byId('normal-check').disabled=!next.length;
    byId('wrong-check').disabled=!next.length;
    byId('release-button').disabled=!pending?.passed;
    byId('rollback-button').disabled=!manager.active.previous;
    byId('audit-active').textContent='当前 '+versionName(active)+' 在本机提供识别';
    const oldRule='准确率最多下降 '+points(GATE.oldDrop,0)+' 个百分点';
    const newRule='准确率至少达到 '+percent(GATE.newAccuracy,0);
    const output=byId('validation-result');
    if(pending) {
      const row=node('div','validation-grid');
      const delta=pending.oldDrop<0?'提升 '+points(-pending.oldDrop)+' pp':'下降 '+points(pending.oldDrop)+' pp';
      row.append(validationTile('旧动作变化',delta,oldRule+' · '+pending.oldWindows+' 窗',pending.oldPassed),
        validationTile('新动作准确率',percent(pending.newAccuracy,2),newRule+' · '+pending.newWindows+' 窗',pending.newPassed));
      const message=pending.passed
        ? '两个条件都满足，'+versionName(pending.version)+' 可以发布。'
        : (pending.swapped?'错标候选被拦截。':'候选未通过验证。')+' 识别继续使用 '+versionName(active)+'。';
      output.replaceChildren(row,node('p',pending.passed?'notice':'notice warn',message));
    } else {
      const message=status??(next.length ? '发布门槛为 '+oldRule+'，并且新动作'+newRule+'。' : '可以回滚到上一版，也可以重新评测。');
      output.replaceChildren(node('p','notice',message));
    }

    const history=manager.history;
    const rows=history.slice(0,6).map(item=>{
      const li=node('li');
      const date=new Date(item.time);
      const time=node('time','',date.toLocaleTimeString('zh-CN',{hour12:false}));
      time.dateTime=item.time;
      const name=item.action==='rollback'
        ? auditLabels.rollback+' '+versionName(item.version)
        : versionName(item.version)+' '+auditLabels[item.action];
      li.append(node('strong','',name));
      if(item.validation) {
        const change=item.validation.oldDrop<0?'提升 '+points(-item.validation.oldDrop):'下降 '+points(item.validation.oldDrop);
        li.append(node('span','audit-detail','新类 '+percent(item.validation.newAccuracy,2)+' · 旧类'+change+' 个百分点'));
      }
      li.append(time);
      return li;
    });
    if (!rows.length) rows.push(node('li','empty','验证、发布和回滚记录会显示在这里。'));
    byId('audit-log').replaceChildren(...rows);
    byId('download-audit').disabled=!history.length;
  }

  function applyVersionChange(status) {
    persist();
    updateSide();
    recognize();
    drawVersions(status);
  }

  function syncVersionFromStorage() {
    const snapshot = readSnapshot(storage);
    const serialized = JSON.stringify(snapshot);
    if (serialized === storedSnapshot) return false;
    storedSnapshot = serialized;
    manager = new VersionManager(corpus, snapshot);
    updateSide();
    recognize();
    drawVersions('已同步另一窗口的版本记录。需要发布时，请按当前版本重新验证。');
    return true;
  }

  function bindVersionAction(id, change) {
    byId(id).addEventListener('click', async () => {
      const apply = () => {
        if (!syncVersionFromStorage()) change();
      };
      try {
        if (storage && navigator.locks) await navigator.locks.request(storageKey, apply);
        else apply();
      } catch (error) {
        drawVersions(error.message);
      }
    });
  }

  bindVersionAction('normal-check', () => { manager.validate(); persist(); drawVersions(); });
  bindVersionAction('wrong-check', () => { manager.validate(true); persist(); drawVersions(); });
  bindVersionAction('release-button', () => {
    const newModel=manager.publish();
    applyVersionChange(versionName(newModel.version)+' 已发布，旧版本可回滚。');
  });
  bindVersionAction('rollback-button', () => {
    const previous=manager.rollback();
    applyVersionChange('已回滚到 '+versionName(previous.version)+'，模型参数和动作范围已恢复。');
  });
  bindVersionAction('restore-base', () => {
    manager = new VersionManager(corpus);
    applyVersionChange('基础版 V1 已就绪，版本记录已重置。');
  });
  byId('download-audit').addEventListener('click',()=>downloadJson('xrf55-version-history.json',manager.snapshot()));
  window.addEventListener('storage', event => {
    if (event.key === storageKey || event.key === null) syncVersionFromStorage();
  });

  function matrix() {
    if(!report) return;
    const active=report.stages.find(item=>String(item.version)===byId('matrix-version').value);
    if(!active) return;
    const abbreviations={23:'深蹲',29:'开合跳',31:'挥手',32:'鼓掌',36:'坐下',37:'站起',39:'走路',45:'跺脚'};
    const matrixTable=table(['真实 / 预测',...active.labels.map(id=>abbreviations[id])],
      active.matrix.map((values,i)=>[LABELS[active.labels[i]],...values]), {
        className:'matrix',
        cell(cell,row,column) {
          const count=active.matrix[row][column];
          const total=active.matrix[row].reduce((a,b)=>a+b,0);
          if(count) {
            cell.style.backgroundColor=row===column
              ? `rgba(10,138,114,${.14+.49*count/total})`
              : `rgba(75,114,180,${.07+.34*count/total})`;
          }
        },
      });
    byId('matrix').replaceChildren(matrixTable);
  }

  function showReport(label) {
    const status=byId('benchmark-status');
    if(!report) {
      status.textContent='运行评测后可查看准确率、混淆矩阵和计算耗时。';
      return;
    }
    const {stages,latency,updateLatency}=report;
    byId('export-report').disabled=false;
    status.textContent=label+' · '+report.environment;
    byId('metric-cards').replaceChildren(
      metric('识别耗时 P50',millis(latency.p50),versionName(report.selected)+' 特征提取与分类'),
      metric('识别耗时 P95',millis(latency.p95),latency.runs+' 次基于录制信号的识别'),
      metric('V2 候选验证 P50',millis(updateLatency.p50),'生成候选和检查独立验证集'),
    );
    byId('accuracy-table').replaceChildren(table(['版本','类别','测试窗','全部类别','基础四类'],
      stages.map(item=>[versionName(item.version),item.labels.length,item.total,
        percent(item.accuracy,2),percent(item.baseCohort.accuracy,2)])));
    byId('benchmark-units').textContent='特征测试按版本覆盖的类别计算。识别耗时以 '+latency.groupSize+' 次一组的均值计算分位数，共 '+latency.groups+' 组。';
    const selector=byId('matrix-version');
    const preserved=selector.value;
    selector.replaceChildren(...stages.map(item=>option(item.version,versionName(item.version))));
    selector.value=stages.some(item=>String(item.version)===preserved) ? preserved : String(report.selected);
    matrix();
  }

  byId('matrix-version').addEventListener('change',matrix);
  byId('run-benchmark').addEventListener('click',async event=>{
    const button=event.currentTarget;
    button.disabled=true;
    button.textContent='正在评测';
    byId('benchmark-status').textContent='正在评测留出测试集及本机计算耗时。';
    await new Promise(resolve=>setTimeout(resolve,30));
    try {
      const name=navigator.userAgent.match(/(?:Edg|Chrome|Firefox)\/\d+(?:\.\d+)*/);
      const client=name ? name[0].replace('/',' ') : '当前浏览器';
      report=createReport(corpus,client+' · 本机 CPU');
      showReport('本机刚完成');
    } catch(error) {
      byId('benchmark-status').textContent='评测未完成。'+error.message;
    } finally {
      button.disabled=false;
      button.textContent='运行本机评测';
    }
  });
  byId('export-report').addEventListener('click',()=>{
    if(report) downloadJson('xrf55-system-benchmark.json',report);
  });
  byId('lab-direction').addEventListener('change',event=>renderLab(byId('lab-content'),event.target.value,payload.gpu));

  const nav=[...document.querySelectorAll('[data-view]')];
  function openPage(name) {
    for(const button of nav) {
      const selected=button.dataset.view===name;
      byId('view-'+button.dataset.view).hidden=!selected;
      if(selected) button.setAttribute('aria-current','page');
      else button.removeAttribute('aria-current');
    }
    if (name!=='recognize') play.pause();
    if (name==='lab'&&!byId('lab-content').hasChildNodes()) {
      renderLab(byId('lab-content'),byId('lab-direction').value,payload.gpu);
    }
  }
  nav.forEach(button=>button.addEventListener('click',()=>openPage(button.dataset.view)));

  updateSamples(startingClip);
  byId('storage-status').textContent = initialSnapshot ? '已读取本机版本记录' : '版本记录将在操作后保存';
  updateSide();
  recognize();
  drawVersions();
  showReport('已保存的实测');
  openPage('recognize');
  byId('startup').hidden=true;
}

try {
  const payload=JSON.parse(byId('xrf-inputs').textContent);
  const corpus=createCorpus(payload.manifest,decode(payload.features),decode(payload.recordings));
  setup(payload,corpus);
} catch(error) {
  byId('startup').textContent='无法载入本地系统。'+error.message;
  console.error(error);
}
