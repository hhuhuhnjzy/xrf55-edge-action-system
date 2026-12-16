import { writeFile } from 'node:fs/promises';
import { platform, arch, cpus } from 'node:os';
import { readCorpus } from './load-data.mjs';
import { createReport } from '#evaluation';

const corpus = await readCorpus();
const machine = cpus()[0]?.model ?? arch();
const report = createReport(corpus, `Node ${process.version} · ${machine} · ${platform()}`);
const json = JSON.stringify(report, null, 2) + '\n';
if (process.argv[2]) await writeFile(process.argv[2], json);
else process.stdout.write(json);
