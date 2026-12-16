'use strict';

const fs = require('node:fs');
const path = require('node:path');
const local = name => path.join(__dirname, name);
const source = name => path.join(__dirname, '..', '..', 'data', name);
const manifest = JSON.parse(fs.readFileSync(source('manifest.json'), 'utf8'));
const selected = manifest.entries.flatMap((row, index) =>
  row.split === 'test' ? [] : [{ row, index }]);
const featureBytes = fs.readFileSync(source('features.f32'));
const rowBytes = manifest.feature_dimensions * Float32Array.BYTES_PER_ELEMENT;
const data = {
  index: selected.map(({ row }) => row),
  demo: manifest.demo,
  features: Buffer.concat(selected.map(({ index }) =>
    featureBytes.subarray(index * rowBytes, (index + 1) * rowBytes))).toString('base64'),
  recordings: fs.readFileSync(source('recordings.f32')).toString('base64'),
};
const template = fs.readFileSync(local('demo-template.html'), 'utf8');
const page = template
  .replace('<!--RFID_DATA-->', () => JSON.stringify(data).replaceAll('<', '\\u003c'))
  .replace('/* RFID_CORE */', () => fs.readFileSync(local('core.js'), 'utf8'))
  .replace('/* RFID_UI */', () => fs.readFileSync(local('demo-ui.js'), 'utf8'));
const target = process.argv[2] ?? local('离线演示.html');
fs.writeFileSync(target, page);
console.log(target);
