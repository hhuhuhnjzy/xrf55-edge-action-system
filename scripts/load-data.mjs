import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createCorpus, floatsFromBytes } from '#corpus';

export const defaultData = fileURLToPath(new URL('../data/', import.meta.url));

export async function readInputs(directory = defaultData) {
  const [manifest, features, recordings, gpu] = await Promise.all([
    readFile(join(directory, 'manifest.json'), 'utf8'),
    readFile(join(directory, 'features.f32')),
    readFile(join(directory, 'recordings.f32')),
    readFile(join(directory, 'gpu-evidence.json'), 'utf8'),
  ]);
  return { manifest: JSON.parse(manifest), features, recordings, gpu: JSON.parse(gpu) };
}

export function corpusFromInputs(input) {
  return createCorpus(input.manifest, floatsFromBytes(input.features), floatsFromBytes(input.recordings));
}

export async function readCorpus(directory = defaultData) {
  return corpusFromInputs(await readInputs(directory));
}
