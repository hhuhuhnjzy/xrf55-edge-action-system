import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readCorpus, readInputs } from '../scripts/load-data.mjs';
import { classifyRecording, createCorpus, floatsFromBytes } from '#corpus';
import { extractFeatures, predict } from '#rfid';
import { availableVersions, readSnapshot, storageKey, VersionManager } from '#versions';
import { createReport, evaluateVersion, timeRecognition } from '#evaluation';

const corpus = await readCorpus();
const stamp = () => '2026-01-01T00:00:00.000Z';

test('实验按人留出，录制窗口能重算同一份特征', () => {
  assert.deepEqual([...new Set(corpus.validation.map(row=>row.subject))],[7,8]);
  assert.deepEqual([...new Set(corpus.test.map(row=>row.subject))],[9,10,11]);
  const clip=corpus.byId.get('10_29_01');
  const test=corpus.test.find(row=>row.subject===clip.subject && row.label===clip.label && row.trial===clip.trial);
  const rebuilt=extractFeatures(clip.phase);
  assert.equal(rebuilt.length,136);
  rebuilt.forEach((value,index)=>assert.ok(Math.abs(value-test.features[index])<1e-6,index));
});

test('错标候选被拦截，当前模型与预测保持一致', () => {
  const manager=new VersionManager(corpus,null,stamp);
  const walking=corpus.byId.get('09_39_01');
  const initial=manager.active;
  assert.equal(classifyRecording(initial.classifier,walking).predicted,39);
  assert.throws(()=>manager.publish(),/验证/);
  const checked=manager.validate(true);
  assert.equal(checked.newAccuracy,.0625);
  assert.equal(checked.passed,false);
  assert.throws(()=>manager.publish(),/验证/);
  assert.equal(manager.active,initial);
  assert.equal(classifyRecording(initial.classifier,walking).predicted,39);
  assert.equal(manager.history[0].action,'rejected');
});

test('先验证再发布三版并可逐级回滚，回滚会清除候选', () => {
  const manager=new VersionManager(corpus,null,stamp);
  const first=manager.active;
  assert.equal(manager.validate().newAccuracy,.7875);
  assert.equal(manager.publish().version,2);
  assert.equal(classifyRecording(manager.active.classifier,corpus.byId.get('10_29_01')).predicted,29);
  assert.equal(manager.validate().newAccuracy,.6);
  assert.equal(manager.publish().version,3);
  assert.throws(()=>manager.validate(),/全部发布/);
  assert.equal(manager.rollback().version,2);
  manager.validate();
  assert.equal(manager.rollback(),first);
  assert.equal(manager.preview,null);
  assert.throws(()=>manager.publish(),/验证/);
  assert.throws(()=>manager.rollback(),/基础/);
});

test('本机记录可重建已发布模型与日志，过期和损坏记录安全回退', () => {
  const manager=new VersionManager(corpus,null,stamp);
  manager.validate();
  while(manager.active.version<3) {
    manager.publish();
    if(manager.active.version<3) manager.validate();
  }
  const snapshot=manager.snapshot();
  const store={getItem:key=>key===storageKey?JSON.stringify(snapshot):null};
  const restored=new VersionManager(corpus,readSnapshot(store),stamp);
  assert.equal(restored.active.version,3);
  assert.deepEqual(restored.active.classifier,manager.active.classifier);
  assert.equal(restored.history.length,4);
  assert.equal(restored.rollback().version,2);
  assert.equal(new VersionManager(corpus,{...snapshot,dataset:'another'}).active.version,1);
  assert.equal(readSnapshot({getItem:()=>'{invalid'}),null);
});

test('各版本只评支持的类别，基础四类用共同窗口作对照', () => {
  const {versions}=availableVersions(corpus);
  const results=versions.map(version=>evaluateVersion(version,corpus.test));
  assert.deepEqual(results.map(row=>row.total),[240,360,480]);
  assert.deepEqual(results.map(row=>row.correct),[177,221,230]);
  assert.deepEqual(results.map(row=>row.baseCohort.total),[240,240,240]);
  assert.deepEqual(results.map(row=>row.baseCohort.correct),[177,159,133]);
  assert.equal(results[2].matrix.flat().reduce((a,b)=>a+b),480);
});

test('资料缺少类别或带有无效相位时，载入阶段给出原因', async () => {
  const input = await readInputs();
  const features = floatsFromBytes(input.features);
  const recordings = floatsFromBytes(input.recordings);
  const manifest = structuredClone(input.manifest);
  // Use a supported label from the same split without creating duplicate identifiers.
  for (const row of manifest.entries) {
    if (row.split === 'validation' && row.label === 29) {
      row.label = 23;
      row.trial += 100;
    }
  }
  assert.throws(() => createCorpus(manifest, features, recordings), /验证集缺少/);
  recordings[0] = Number.NaN;
  assert.throws(() => createCorpus(input.manifest, features, recordings), /回放相位包含无效数值/);
});

test('已保存的浏览器报告可复算版本得分和混淆矩阵', async () => {
  const saved = JSON.parse(await readFile(new URL('../data/browser-benchmark.json', import.meta.url), 'utf8'));
  assert.equal(saved.dataset, corpus.id);
  const { versions } = availableVersions(corpus);
  assert.equal(saved.stages.length, versions.length);
  for (const [index, version] of versions.entries()) {
    const actual = evaluateVersion(version, corpus.test);
    const recorded = saved.stages[index];
    assert.deepEqual(actual.matrix, recorded.matrix);
    assert.equal(actual.total, recorded.total);
    assert.equal(actual.correct, recorded.correct);
    assert.deepEqual(actual.baseCohort, recorded.baseCohort);
  }
});

test('用户界面的相位识别与批量特征预测一致，计时使用组均值', () => {
  const {versions}=availableVersions(corpus);
  const newest=versions.at(-1);
  for (const clip of corpus.clips) {
    assert.equal(classifyRecording(newest.classifier,clip).predicted,
      predict(newest.classifier,extractFeatures(clip.phase)));
  }
  let clock=0;
  const options={now:()=>++clock,warmup:2,repeats:2,groupSize:8,updateRepeats:3};
  const measured=timeRecognition(newest,corpus.clips,options);
  assert.equal(measured.groups,12);
  assert.equal(measured.runs,96);
  assert.equal(measured.p50,1/8);
  const report=createReport(corpus,'test clock',options);
  assert.equal(report.latency.p95,1/8);
  assert.equal(report.updateLatency.runs,3);
  assert.equal(report.updateLatency.p50,1);
  assert.throws(() => createReport(corpus, 'test clock', {updateRepeats: 0}), /候选验证次数无效/);
});

test('复现实验配置覆盖三个离线实验', async () => {
  const lab=JSON.parse(await readFile(new URL('../data/gpu-evidence.json',import.meta.url),'utf8'));
  assert.equal(lab.folds.length,4);
  assert.equal(lab.labelOrder.length,12);
  assert.ok(lab.zero.fusion_paired.unseen_only.mean>0);
  assert.ok(lab.incremental[3].replay.old.mean>lab.incremental[3].new_only.old.mean);
  assert.ok(lab.distill.trajectory[10].feature_bytes<lab.distill.full[120].feature_bytes);
});
