'use strict';

const TAGS = 23;
const POINTS = 148;
const WINDOW_SIZE = TAGS * POINTS;
const BATCHES = [[31, 32, 36, 39], [23, 29], [37, 45]];
const LABELS = {
  23: '自重深蹲', 29: '开合跳', 31: '挥手', 32: '鼓掌',
  36: '坐下', 37: '站起', 39: '走路', 45: '跺脚',
};
const TAU = 2 * Math.PI;
const SEGMENTS = 8;
const FREQUENCIES = 8;
const PER_TAG = 5;
const DIMENSIONS = TAGS * PER_TAG + SEGMENTS + FREQUENCIES + 5;
const GATE = Object.freeze({ oldDrop: 0.10, newAccuracy: 0.50 });

const fourier = Array.from({ length: FREQUENCIES }, (_, frequency) => {
  const angles = Array.from({ length: POINTS - 5 }, (_, index) =>
    TAU * (frequency + 1) * index / (POINTS - 5));
  return { real: angles.map(Math.cos), imag: angles.map(Math.sin) };
});

function wrapPhase(delta) {
  return delta - TAU * Math.round(delta / TAU);
}

// Input is one preprocessed, tag-major RFID phase window in radians.
function extractFeatures(phase) {
  if (phase.length !== WINDOW_SIZE) {
    throw new RangeError('Expected 23 × 148 phase readings');
  }

  const encoded = new Float32Array(DIMENSIONS);
  const envelope = new Float64Array(POINTS - 5);
  let cursor = 0;
  let meanStep = 0;
  let meanLag = 0;
  let meanExcursion = 0;

  for (let tag = 0; tag < TAGS; tag++) {
    const offset = tag * POINTS;
    let deltaEnergy = 0;
    let lagEnergy = 0;
    let lagAbsolute = 0;
    let lagLongEnergy = 0;
    let displacement = 0;
    let lowest = 0;
    let highest = 0;

    for (let t = 1; t < POINTS; t++) {
      const point = phase[offset + t];
      const delta = wrapPhase(point - phase[offset + t - 1]);
      displacement += delta;
      lowest = Math.min(lowest, displacement);
      highest = Math.max(highest, displacement);
      deltaEnergy += delta * delta;

      if (t >= 5) {
        const lag = wrapPhase(point - phase[offset + t - 5]);
        const amplitude = Math.abs(lag);
        lagEnergy += lag * lag;
        lagAbsolute += amplitude;
        envelope[t - 5] += Math.min(amplitude, 1.2) / TAGS;
      }
      if (t >= 18) {
        const lag = wrapPhase(point - phase[offset + t - 18]);
        lagLongEnergy += lag * lag;
      }
    }
    const step = Math.sqrt(deltaEnergy / (POINTS - 1));
    const lag = lagAbsolute / (POINTS - 5);
    const excursion = highest - lowest;
    meanStep += step / TAGS;
    meanLag += lag / TAGS;
    meanExcursion += excursion / TAGS;
    encoded[cursor++] = Math.log(0.01 + step);
    encoded[cursor++] = Math.log(0.015 + lag);
    encoded[cursor++] = Math.log(0.015 + Math.sqrt(lagEnergy / (POINTS - 5)));
    encoded[cursor++] = Math.log(0.025 + Math.sqrt(lagLongEnergy / (POINTS - 18)));
    encoded[cursor++] = Math.log(0.10 + excursion);
  }

  const meanEnvelope = envelope.reduce((total, value) => total + value, 0) / envelope.length;
  const scale = 0.02 + meanEnvelope;
  for (let segment = 0; segment < SEGMENTS; segment++) {
    const start = Math.floor(segment * envelope.length / SEGMENTS);
    const end = Math.floor((segment + 1) * envelope.length / SEGMENTS);
    let sum = 0;
    for (let t = start; t < end; t++) sum += envelope[t];
    encoded[cursor++] = sum / (end - start) / scale;
  }

  for (const { real, imag } of fourier) {
    let powerReal = 0;
    let powerImag = 0;
    for (let t = 0; t < envelope.length; t++) {
      const value = envelope[t] - meanEnvelope;
      powerReal += value * real[t];
      powerImag += value * imag[t];
    }
    encoded[cursor++] = Math.hypot(powerReal, powerImag) / (envelope.length * scale);
  }

  let envelopeVariance = 0;
  let peak = 0;
  for (const value of envelope) {
    envelopeVariance += (value - meanEnvelope) ** 2;
    peak = Math.max(peak, value);
  }
  encoded[cursor++] = Math.log(0.01 + meanStep);
  encoded[cursor++] = Math.log(0.015 + meanLag);
  encoded[cursor++] = Math.log(0.10 + meanExcursion);
  encoded[cursor++] = Math.sqrt(envelopeVariance / envelope.length) / scale;
  encoded[cursor++] = peak / scale;
  return encoded;
}

function fitNormalizer(rows) {
  if (!rows.length) throw new RangeError('A normalizer needs training samples');
  const mean = new Float64Array(DIMENSIONS);
  const inverseScale = new Float64Array(DIMENSIONS);
  for (const { features } of rows) {
    for (let j = 0; j < DIMENSIONS; j++) {
      mean[j] += features[j];
      inverseScale[j] += features[j] * features[j];
    }
  }
  for (let j = 0; j < DIMENSIONS; j++) {
    mean[j] /= rows.length;
    const variance = Math.max(0, inverseScale[j] / rows.length - mean[j] ** 2);
    inverseScale[j] = 1 / Math.max(Math.sqrt(variance), 0.025);
  }
  return { mean, inverseScale };
}

function normalize(features, normalizer) {
  if (features.length !== DIMENSIONS) throw new RangeError('Unexpected feature width');
  const normalized = new Float64Array(DIMENSIONS);
  for (let j = 0; j < DIMENSIONS; j++) {
    normalized[j] = (features[j] - normalizer.mean[j]) * normalizer.inverseScale[j];
  }
  return normalized;
}

const MATRIX_SIZE = DIMENSIONS * (DIMENSIONS + 1) / 2;
const SHRINKAGE = 0.15;

// Accumulate packed lower-triangle second moments and per-class counts and sums.
function addSamples(previous, rows, normalizer) {
  const classes = new Map(previous?.classes);
  const cross = new Float64Array(previous?.cross ?? MATRIX_SIZE);
  const changed = new Map();

  for (const row of rows) {
    if (!Object.hasOwn(LABELS, row.label)) throw new TypeError('Unrecognized action label');
    const x = normalize(row.features, normalizer);
    if (!x.every(Number.isFinite)) throw new TypeError('Non-finite feature');

    let state = changed.get(row.label);
    if (!state) {
      const old = classes.get(row.label);
      state = { count: old?.count ?? 0, sum: new Float64Array(old?.sum ?? DIMENSIONS) };
      changed.set(row.label, state);
      classes.set(row.label, state);
    }
    state.count++;
    let cell = 0;
    for (let j = 0; j < DIMENSIONS; j++) {
      state.sum[j] += x[j];
      for (let k = 0; k <= j; k++) cross[cell++] += x[j] * x[k];
    }
  }
  return { classes, cross, count: (previous?.count ?? 0) + rows.length };
}

function cholesky(matrix) {
  const lower = new Float64Array(DIMENSIONS * DIMENSIONS);
  let cell = 0;
  for (let row = 0; row < DIMENSIONS; row++) {
    for (let col = 0; col <= row; col++) {
      let value = matrix[cell++];
      for (let k = 0; k < col; k++) {
        value -= lower[row * DIMENSIONS + k] * lower[col * DIMENSIONS + k];
      }
      if (row === col) {
        if (!(value > 0)) throw new Error('Covariance is not positive definite');
        lower[row * DIMENSIONS + col] = Math.sqrt(value);
      } else {
        lower[row * DIMENSIONS + col] = value / lower[col * DIMENSIONS + col];
      }
    }
  }
  return lower;
}

function solveCovariance(lower, vector) {
  const weights = new Float64Array(vector);
  for (let row = 0; row < DIMENSIONS; row++) {
    for (let k = 0; k < row; k++) weights[row] -= lower[row * DIMENSIONS + k] * weights[k];
    weights[row] /= lower[row * DIMENSIONS + row];
  }
  for (let row = DIMENSIONS - 1; row >= 0; row--) {
    for (let k = DIMENSIONS - 1; k > row; k--) weights[row] -= lower[k * DIMENSIONS + row] * weights[k];
    weights[row] /= lower[row * DIMENSIONS + row];
  }
  return weights;
}

function makeClassifier(stats, normalizer) {
  if (!stats.count) throw new RangeError('A classifier needs labeled examples');
  const labels = [...stats.classes.keys()].sort((a, b) => a - b);
  const covariance = new Float64Array(stats.cross);
  const means = labels.map(label => {
    const state = stats.classes.get(label);
    let cell = 0;
    for (let row = 0; row < DIMENSIONS; row++) {
      for (let col = 0; col <= row; col++) {
        covariance[cell++] -= state.sum[row] * state.sum[col] / state.count;
      }
    }
    return state.sum.map(value => value / state.count);
  });

  for (let j = 0; j < covariance.length; j++) covariance[j] *= (1 - SHRINKAGE) / stats.count;
  for (let j = 0; j < DIMENSIONS; j++) covariance[j * (j + 3) / 2] += SHRINKAGE;

  const lower = cholesky(covariance);
  const coefficients = means.map(mean => solveCovariance(lower, mean));
  const biases = means.map((mean, index) =>
    -0.5 * mean.reduce((sum, value, j) => sum + value * coefficients[index][j], 0));
  return { labels, coefficients, biases, normalizer };
}

function linearScore(classifier, normalized, index) {
  let score = classifier.biases[index];
  const weights = classifier.coefficients[index];
  for (let j = 0; j < DIMENSIONS; j++) score += weights[j] * normalized[j];
  return score;
}

function predict(classifier, features) {
  const normalized = normalize(features, classifier.normalizer);
  let best = 0;
  let bestScore = linearScore(classifier, normalized, 0);
  for (let index = 1; index < classifier.labels.length; index++) {
    const score = linearScore(classifier, normalized, index);
    if (score > bestScore) {
      best = index;
      bestScore = score;
    }
  }
  return classifier.labels[best];
}

function accuracy(classifier, rows) {
  if (!rows.length) throw new RangeError('An evaluation split cannot be empty');
  let correct = 0;
  for (const row of rows) correct += Number(predict(classifier, row.features) === row.label);
  return { correct, count: rows.length, rate: correct / rows.length };
}

function createBase(rows) {
  const normalizer = fitNormalizer(rows);
  const stats = addSamples(null, rows, normalizer);
  return { version: 1, stats, classifier: makeClassifier(stats, normalizer), previous: null };
}

function trainCandidate(active, rows) {
  const normalizer = active.classifier.normalizer;
  const stats = addSamples(active.stats, rows, normalizer);
  return {
    version: active.version + 1, stats,
    classifier: makeClassifier(stats, normalizer), previous: active,
  };
}

function evaluateUpdate(active, rows, validation, newLabels) {
  const oldLabels = active.classifier.labels;
  if (newLabels.some(label => oldLabels.includes(label))) throw new RangeError('Expected new classes');
  if (rows.some(row => !newLabels.includes(row.label))) throw new RangeError('Unexpected training label');
  if (newLabels.some(label => !rows.some(row => row.label === label))) {
    throw new RangeError('Missing training class');
  }

  const candidate = trainCandidate(active, rows);
  const oldValid = validation.filter(row => oldLabels.includes(row.label));
  const newValid = validation.filter(row => newLabels.includes(row.label));
  const oldBefore = accuracy(active.classifier, oldValid);
  const oldAfter = accuracy(candidate.classifier, oldValid);
  const newAfter = accuracy(candidate.classifier, newValid);
  const oldDrop = oldBefore.rate - oldAfter.rate;
  const passed = oldDrop <= GATE.oldDrop + 1e-12 && newAfter.rate + 1e-12 >= GATE.newAccuracy;
  return { candidate, oldBefore, oldAfter, oldDrop, newAfter, passed };
}

function sampleId(row) {
  return [row.subject, row.label, row.trial].map(id => String(id).padStart(2, '0')).join('_');
}

function stateBytes(stats) {
  // Logical persistent state: f64 moments and normalizer, and u32 counts and class IDs.
  return stats.cross.byteLength + 2 * DIMENSIONS * 8 + 4 +
    stats.classes.size * (8 + DIMENSIONS * 8);
}

function replayBytes(exampleCount) {
  return exampleCount * (4 + DIMENSIONS * 4) + 2 * DIMENSIONS * 8;
}

function modelBytes(classifier) {
  return 2 * DIMENSIONS * 8 + classifier.labels.length * (12 + DIMENSIONS * 8);
}

function rowsFromBuffer(index, floats, stride, field) {
  if (index.length * stride !== floats.length) throw new RangeError('Buffer/index length mismatch');
  return index.map((item, row) => ({
    ...item, [field]: floats.subarray(row * stride, (row + 1) * stride),
  }));
}

// Return the raw LDA score of each class in descending order.
function rankActions(classifier, features) {
  const normalized = normalize(features, classifier.normalizer);
  return classifier.labels.map((label, index) => ({
    label,
    score: linearScore(classifier, normalized, index),
  })).sort((left, right) => right.score - left.score);
}

export {
  TAGS, POINTS, WINDOW_SIZE, DIMENSIONS, BATCHES, LABELS, GATE, SHRINKAGE,
  extractFeatures, wrapPhase, addSamples, makeClassifier, predict,
  accuracy, createBase, trainCandidate, evaluateUpdate, sampleId,
  stateBytes, replayBytes, modelBytes, rowsFromBuffer,
  rankActions,
};
