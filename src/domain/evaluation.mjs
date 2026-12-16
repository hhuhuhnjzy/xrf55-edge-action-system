import { BATCHES, DIMENSIONS, modelBytes, predict, sampleId, stateBytes } from '#rfid';
import { classifyRecording } from '#corpus';
import { availableVersions, validationSummary, VersionManager } from '#versions';

function buildGroup(labelSet, activation, rows) {
  const labels = new Set(labelSet);
  let total = 0;
  let correct = 0;
  for (const row of rows) {
    if (!labels.has(row.label)) continue;
    total++;
    if (predict(activation.classifier, row.features) === row.label) correct++;
  }
  return {total, correct, accuracy: total ? correct / total : null};
}

export function evaluateVersion(activation, test) {
  const labels = activation.classifier.labels;
  const index = new Map(labels.map((label, i) => [label, i]));
  const matrix = labels.map(() => labels.map(() => 0));
  const byParticipant = new Map();
  let correct = 0;
  let total = 0;
  for (const row of test) {
    if (!index.has(row.label)) continue;
    const response = predict(activation.classifier, row.features);
    matrix[index.get(row.label)][index.get(response)]++;
    const item = byParticipant.get(row.subject) ?? {subject: row.subject, total: 0, correct: 0};
    item.total++;
    if (response === row.label) {
      correct++;
      item.correct++;
    }
    byParticipant.set(row.subject, item);
    total++;
  }
  return {
    version: activation.version,
    labels: [...labels],
    total,
    correct,
    accuracy: total ? correct / total : null,
    baseCohort: buildGroup(BATCHES[0], activation, test),
    byParticipant: [...byParticipant.values()].map(item => ({
      ...item, accuracy: item.correct / item.total,
    })),
    matrix,
    modelBytes: modelBytes(activation.classifier),
    updateStateBytes: stateBytes(activation.stats),
  };
}

function nearestRank(values, percentile) {
  return values[Math.max(0, Math.ceil(percentile * values.length) - 1)];
}

export function timeRecognition(activation, recordings, {
  now = () => performance.now(),
  warmup = 64,
  repeats = 64,
  groupSize = 32,
} = {}) {
  const eligible = recordings.filter(row => activation.classifier.labels.includes(row.label));
  if (!eligible.length || !Number.isInteger(repeats) || repeats < 1 ||
      !Number.isInteger(warmup) || warmup < 0 ||
      !Number.isInteger(groupSize) || groupSize < 1) throw new RangeError('评测次数或窗口无效');
  for (let i = 0; i < warmup; i++) {
    classifyRecording(activation.classifier, eligible[i % eligible.length]);
  }
  const durations = [];
  const runs = eligible.length * repeats;
  for (let lower = 0; lower < runs; lower += groupSize) {
    const upper = Math.min(lower + groupSize, runs);
    const start = now();
    for (let i = lower; i < upper; i++) {
      classifyRecording(activation.classifier, eligible[i % eligible.length]);
    }
    durations.push((now() - start) / (upper - lower));
  }
  durations.sort((a,b) => a-b);
  return {
    windows: eligible.length,
    warmup,
    repeats,
    groupSize,
    groups: durations.length,
    runs,
    p50: nearestRank(durations, 0.50),
    p95: nearestRank(durations, 0.95),
  };
}

function timeUpdate(corpus, {now, updateRepeats}) {
  const duration = [];
  for (let i = 0; i < updateRepeats + 3; i++) {
    const manager = new VersionManager(corpus);
    const start = now();
    const check = manager.validate();
    const time = now() - start;
    if (!check.passed) throw new Error('V2 基准候选未通过验证');
    if (i >= 3) duration.push(time);
  }
  duration.sort((a,b) => a-b);
  return {runs: duration.length, p50: nearestRank(duration, 0.50), p95: nearestRank(duration, 0.95)};
}

export function createReport(corpus, environment, options = {}) {
  const updateRepeats = options.updateRepeats ?? 24;
  if (!Number.isInteger(updateRepeats) || updateRepeats < 1) throw new RangeError('候选验证次数无效');
  const {versions, validations} = availableVersions(corpus);
  const newest = versions.at(-1);
  const now = options.now ?? (() => performance.now());
  return {
    schema: 1,
    dataset: corpus.id,
    date: new Date().toISOString(),
    environment,
    selected: newest.version,
    featureDimensions: DIMENSIONS,
    stages: versions.map(model => evaluateVersion(model, corpus.test)),
    validations: validations.map(validationSummary),
    latency: timeRecognition(newest, corpus.clips, {...options, now}),
    updateLatency: timeUpdate(corpus, {now, updateRepeats}),
    recordingExamples: corpus.clips.map(sampleId),
  };
}
