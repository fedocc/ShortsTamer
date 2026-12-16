// Update the last slide in the offline presentation. No network or npm packages.
import { readFileSync, renameSync, writeFileSync } from 'node:fs';
import { Script } from 'node:vm';
import { strict as assert } from 'node:assert';

const file = name => new URL(name, import.meta.url);
const read = name => readFileSync(file(name), 'utf8');
const deck = '../ShortsTamer.html';
const qr = 'data:image/png;base64,' + readFileSync(file('../repo-qr.png')).toString('base64');
let html = read(deck);

for (const [part, source] of [
  ['markup', 'slide.html'],
  ['style', 'slide.css'],
  ['script', 'slide.js'],
]) {
  const marker = key => part === 'markup' ? '<!--' + key + '-->' : '/*' + key + '*/';
  const start = marker('finale:' + part);
  const end = marker('/finale:' + part);
  assert.equal(html.split(start).length, 2, 'Missing or duplicate ' + start);
  assert.equal(html.split(end).length, 2, 'Missing or duplicate ' + end);
  const left = html.indexOf(start) + start.length;
  const right = html.indexOf(end);
  assert(right > left, 'Invalid boundaries for ' + part);
  const text = read(source).trimEnd();
  if (part === 'script') new Script(text, { filename: source });
  if (part === 'markup') {
    for (const id of ['s16', 'demo-loop', 'pick-loop']) {
      assert(text.includes('id="' + id + '"'), 'Required element missing: ' + id);
    }
    assert(text.includes('{{QR}}'), 'Missing QR anchor');
  }
  html = html.slice(0, left) + '\n' + text.replaceAll('{{QR}}', qr) + '\n' + html.slice(right);
}
if (html !== read(deck)) {
  writeFileSync(file(deck + '.tmp'), html);
  renameSync(file(deck + '.tmp'), file(deck));
  console.log('Updated ShortsTamer.html');
} else {
  console.log('ShortsTamer.html matches the source of slide 16.');
}
