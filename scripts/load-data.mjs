import { readFile } from 'node:fs/promises';
import { createCorpus, floatsFromBytes } from '#corpus';

const dataURL = filename => new URL(`../data/${filename}`, import.meta.url);

export async function readInputs() {
  const [manifest, features, recordings, gpu] = await Promise.all([
    readFile(dataURL('manifest.json'), 'utf8'),
    readFile(dataURL('features.f32')),
    readFile(dataURL('recordings.f32')),
    readFile(dataURL('gpu-evidence.json'), 'utf8'),
  ]);
  return {manifest: JSON.parse(manifest), features, recordings, gpu: JSON.parse(gpu)};
}

export async function readCorpus() {
  const input = await readInputs();
  return createCorpus(input.manifest, floatsFromBytes(input.features), floatsFromBytes(input.recordings));
}
