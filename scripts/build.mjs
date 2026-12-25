import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { corpusFromInputs, defaultData, readInputs } from './load-data.mjs';

const root = new URL('../', import.meta.url);
const get = (name) => readFile(new URL(name, root), 'utf8');
const inline = value => JSON.stringify(value).replaceAll('<', '\\u003c');
const target = process.argv[2] ?? fileURLToPath(new URL('dist/index.html', root));
const directory = process.argv[3] ?? defaultData;
const [spec, shell, styles, raw] = await Promise.all([
  get('package.json').then(JSON.parse), get('src/index.html'), get('src/styles.css'), readInputs(directory),
]);
corpusFromInputs(raw);
const entries = await Promise.all(Object.entries(spec.imports).map(async ([key, source]) => {
  const javascript = await get(source);
  const data = Buffer.from(javascript + `\n//# sourceURL=xrf55/${source.slice(2)}\n`).toString('base64');
  return [key, 'data:text/javascript;base64,' + data];
}));
let savedReport = null;
try {
  savedReport = JSON.parse(await readFile(resolve(directory, 'browser-benchmark.json'), 'utf8'));
  if (savedReport.dataset !== raw.manifest.ordered_source_sha256) throw new Error('浏览器评测数据不匹配');
} catch (error) {
  if (error.code !== 'ENOENT') throw error;
}
const payload = {
  manifest: raw.manifest,
  features: raw.features.toString('base64'),
  recordings: raw.recordings.toString('base64'),
  gpu: raw.gpu,
  savedReport,
};
const slots = {
  '<!-- CSS -->': styles,
  '<!-- MODULES -->': inline({imports: Object.fromEntries(entries)}),
  '<!-- DATA -->': inline(payload),
};
let html = shell;
for (const [slot, content] of Object.entries(slots)) {
  if (!html.includes(slot)) throw new Error('缺少页面构建位置 ' + slot);
  html = html.replace(slot, () => content);
}
await mkdir(dirname(resolve(target)), {recursive:true});
await writeFile(target, html);
console.log(target);
