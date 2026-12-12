'use strict';
const fs = require('node:fs');
const {test} = require('node:test');
const assert = require('node:assert/strict');
const {ndcg, summarize, compressionRows, montageRows} = require('../src/web/results.js');
const dir = __dirname + '/../experiments/defense/';

test('supplemental tables distinguish agreement, success, rejected clips and the sampling interval', () => {
  const report = JSON.parse(fs.readFileSync(dir+'../compression-v3.json','utf8'));
  const index = compressionRows({compression:report.summary, memory:report.config.per_method_bytes});
  assert.equal(index.length,5);
  assert.deepEqual(index[1],['INT8','60,5',89,21,'0,159']);
  const clips = montageRows(JSON.parse(fs.readFileSync(dir+'../clip-diagnostics.json','utf8')).summary);
  assert.equal(clips.length,7);
  assert.deepEqual(clips[2],['Раз в 2 секунды',25,1,3,4]);
  assert.deepEqual(clips[3],['Скорость ×2',23,3,3,2]);
  for (const [,ok,no] of clips) assert.equal(ok+no,26);
});

test('a miss, rank 1 and rank 2 have different gains', () => {
  assert.equal(ndcg(null),0);
  assert.equal(ndcg(1),1);
  assert.equal(ndcg(2),1/Math.log2(3));
});

for (const name of ['third-community','third-elicited','movie-real']) {
  test('explorer matches all audited cutoffs and missing movies in ' + name, () => {
    const report = JSON.parse(fs.readFileSync(dir+name+'.json','utf8'));
    const rows = fs.readFileSync(dir+name+'-ranks.jsonl','utf8').trim().split('\n').map(JSON.parse);
    const group = {rows,outside:report.missing.length,methods:Object.keys(report.results),final:report.selected};
    for (const cutoff of [1,3,10]) for (const include of [true,false]) {
      const {total,stats,paired} = summarize(group,cutoff,include);
      assert.equal(total,include ? report.all_questions : report.questions);
      for (const k of Object.keys(paired)) assert.equal(paired[k],report.other_tests.enriched[k]);
      for (const m of group.methods) {
        const original = report.results[m];
        assert.equal(stats[m].hits,Math.round(original['hit_at_'+cutoff]*report.questions));
        assert.ok(Math.abs(stats[m].value-original.ndcg_at_10) < 1e-12);
      }
    }
  });
}
