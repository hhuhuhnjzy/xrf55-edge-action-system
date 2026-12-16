import { BATCHES, GATE, createBase, evaluateUpdate } from '#rfid';

export const storageKey = 'xrf55-edge-release.v2';
const snapshotVersion = 1;
const auditLimit = 24;
const allowedActions = new Set(['verified', 'rejected', 'published', 'rollback']);

function measureGate(active, corpus, swapped = false) {
  const step = active.version;
  const labels = BATCHES[step];
  if (!labels) throw new Error('预置批次已全部发布');
  const training = corpus.batches[step];
  const rows = swapped
    ? training.map(row => ({...row, label: labels.find(label => label !== row.label)}))
    : training;
  return evaluateUpdate(active, rows, corpus.validation, labels);
}

export function availableVersions(corpus) {
  const versions = [createBase(corpus.batches[0])];
  const validations = [];
  while (versions.length < BATCHES.length) {
    const candidate = measureGate(versions.at(-1), corpus);
    validations.push(candidate);
    if (!candidate.passed) break;
    versions.push(candidate.candidate);
  }
  return {versions, validations};
}

export function validationSummary(check) {
  return {
    oldBefore: check.oldBefore.rate,
    oldAfter: check.oldAfter.rate,
    oldDrop: check.oldDrop,
    newAccuracy: check.newAfter.rate,
    oldWindows: check.oldAfter.count,
    newWindows: check.newAfter.count,
    oldPassed: check.oldDrop <= GATE.oldDrop + 1e-12,
    newPassed: check.newAfter.rate + 1e-12 >= GATE.newAccuracy,
    passed: check.passed,
  };
}

function validRecord(record) {
  return record && allowedActions.has(record.action) &&
    Number.isInteger(record.version) && record.version >= 1 && record.version <= BATCHES.length &&
    typeof record.time === 'string' && Number.isFinite(Date.parse(record.time)) &&
    typeof record.swapped === 'boolean' &&
    (!record.validation || (
      Number.isFinite(record.validation.oldDrop) &&
      Number.isFinite(record.validation.newAccuracy)
    ));
}

export function readSnapshot(storage) {
  try {
    const value = storage?.getItem(storageKey);
    return value ? JSON.parse(value) : null;
  } catch {
    return null;
  }
}

export class VersionManager {
  #corpus;
  #clock;
  #active;
  #preview = null;
  #events = [];

  constructor(corpus, snapshot = null, clock = () => new Date().toISOString()) {
    this.#corpus = corpus;
    this.#clock = clock;
    this.#active = createBase(corpus.batches[0]);
    if (snapshot?.schema !== snapshotVersion || snapshot.dataset !== corpus.id ||
        !Number.isInteger(snapshot.activeVersion) ||
        snapshot.activeVersion < 1 || snapshot.activeVersion > BATCHES.length ||
        !Array.isArray(snapshot.events)) return;

    while (this.#active.version < snapshot.activeVersion) {
      const candidate = measureGate(this.#active, corpus);
      if (!candidate.passed) break;
      this.#active = candidate.candidate;
    }
    this.#events = snapshot.events.filter(validRecord).slice(0, auditLimit);
  }

  get active() { return this.#active; }
  get nextLabels() { return BATCHES[this.#active.version] ?? []; }
  get preview() { return this.#preview?.summary ?? null; }
  get history() {
    return this.#events.map(event => ({
      ...event, ...(event.validation && {validation:{...event.validation}}),
    }));
  }

  #record(action, version, swapped = false, validation = null) {
    const event = {action, version, swapped, time: this.#clock()};
    if (validation) event.validation = {oldDrop:validation.oldDrop, newAccuracy:validation.newAccuracy};
    this.#events = [event, ...this.#events].slice(0, auditLimit);
  }

  validate(swapped = false) {
    const check = measureGate(this.#active, this.#corpus, swapped);
    const summary = {...validationSummary(check), version: check.candidate.version, swapped};
    this.#preview = {check, base: this.#active, summary: Object.freeze(summary)};
    this.#record(check.passed ? 'verified' : 'rejected', check.candidate.version, swapped, summary);
    return this.preview;
  }

  publish() {
    const staged = this.#preview;
    if (!staged?.check.passed || staged.base !== this.#active) {
      throw new Error('发布前需要通过当前版本的验证');
    }
    this.#active = staged.check.candidate;
    this.#preview = null;
    this.#record('published', this.#active.version, staged.summary.swapped, staged.summary);
    return this.#active;
  }

  rollback() {
    if (!this.#active.previous) throw new Error('已经是基础版本');
    this.#active = this.#active.previous;
    this.#preview = null;
    this.#record('rollback', this.#active.version);
    return this.#active;
  }

  snapshot() {
    return {
      schema: snapshotVersion,
      dataset: this.#corpus.id,
      activeVersion: this.#active.version,
      events: this.history,
    };
  }
}
