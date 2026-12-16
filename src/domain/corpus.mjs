import { BATCHES, DIMENSIONS, LABELS, TAGS, POINTS, WINDOW_SIZE,
  extractFeatures, rankActions, rowsFromBuffer, sampleId } from '#rfid';

const splitNames = ['train', 'validation', 'test'];
const actionLabels = BATCHES.flat();

export function floatsFromBytes(bytes) {
  if (bytes.byteLength % 4 !== 0) throw new RangeError('Float32 数据长度无效');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const result = new Float32Array(bytes.byteLength / 4);
  for (let i = 0; i < result.length; i++) result[i] = view.getFloat32(i * 4, true);
  return result;
}

function validateEntries(rows) {
  const identifiers = new Set();
  const subjects = new Map();
  for (const row of rows) {
    if (!Object.hasOwn(LABELS, row.label) || !splitNames.includes(row.split) ||
        !Number.isInteger(row.subject) || row.subject < 1 ||
        !Number.isInteger(row.trial) || row.trial < 1) {
      throw new TypeError('动作、人员或试次编号有误');
    }
    if (subjects.has(row.subject) && subjects.get(row.subject) !== row.split) {
      throw new Error('同一参与者出现在多个数据划分中');
    }
    subjects.set(row.subject, row.split);
    const key = sampleId(row);
    if (identifiers.has(key)) throw new Error('记录编号重复');
    identifiers.add(key);
  }
}

export function createCorpus(manifest, features, recordings) {
  if (typeof manifest?.ordered_source_sha256 !== 'string' || !manifest.ordered_source_sha256 ||
      !Array.isArray(manifest.entries) || !Array.isArray(manifest.demo)) {
    throw new Error('样本清单缺少数据来源或窗口列表');
  }
  if (manifest.signal_shape?.[0] !== TAGS || manifest.signal_shape[1] !== POINTS ||
      manifest.feature_dimensions !== DIMENSIONS || manifest.window_seconds !== 5) {
    throw new Error('样本维度与模型输入不一致');
  }
  if (!features.every(Number.isFinite)) throw new Error('训练或测试特征包含无效数值');
  if (!recordings.every(Number.isFinite)) throw new Error('回放相位包含无效数值');
  const entries = rowsFromBuffer(manifest.entries, features, DIMENSIONS, 'features');
  validateEntries(entries);
  const clips = rowsFromBuffer(manifest.demo, recordings, WINDOW_SIZE, 'phase');
  validateEntries(clips);
  const validation = entries.filter(row => row.split === 'validation');
  const test = entries.filter(row => row.split === 'test');
  const testIds = new Set(test.map(sampleId));
  if (!clips.length || clips.some(row => row.split !== 'test' || !testIds.has(sampleId(row)))) {
    throw new Error('回放片段必须来自留出的测试人员');
  }
  for (const [name, rows] of [['验证集', validation], ['测试集', test]]) {
    const labels = new Set(rows.map(row => row.label));
    if (actionLabels.some(label => !labels.has(label))) throw new Error(`${name}缺少预置动作样本`);
  }
  const batches = BATCHES.map(labels =>
    entries.filter(row => row.split === 'train' && labels.includes(row.label)));
  if (batches.some((rows, index) => BATCHES[index].some(label => !rows.some(row => row.label === label)))) {
    throw new Error('新增动作样本不完整');
  }
  return {
    id: manifest.ordered_source_sha256,
    manifest,
    validation,
    test,
    batches,
    clips,
    byId: new Map(clips.map(clip => [sampleId(clip), clip])),
  };
}

export function classifyRecording(classifier, clip) {
  const actions = rankActions(classifier, extractFeatures(clip.phase));
  const best = actions[0];
  return {
    predicted: best.label,
    actual: clip.label,
    supported: classifier.labels.includes(clip.label),
    actions,
  };
}
