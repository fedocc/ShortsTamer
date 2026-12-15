'use strict';
const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {runInNewContext} = require('node:vm');
const source = readFileSync('extension-quick/ranking.js','utf8');
const ranking = runInNewContext(source + '\nShortsRanking');
const item = (key,score,proof=0) => ({key,score,proof});
const names = rows => Array.from(rows,i => i.key);

test('one outlier cannot replace a leader; sustained leads can, even if runners change',()=>{
  const rank = ranking.create();
  const a = item('a',46), b = item('b',85);
  assert.equal(rank.update([a],0)[0].key,'a');
  assert.equal(rank.update([b],3000)[0].key,'a');
  assert.equal(rank.update([b,item('c',23)],4400)[0].key,'a');
  assert.equal(rank.update([b,item('d',20)],6100)[0].key,'b');
  assert.equal(rank.update([a],9000)[0].key,'b');
});

test('near ties keep their positions and stale responses cannot remove a proven scene',()=>{
  const rank = ranking.create();
  const initial = [item('a',50),item('b',48),item('c',47)];
  assert.deepEqual(names(rank.update(initial,0)),['a','b','c']);
  for (let time=3000;time<=15000;time+=3000) {
    assert.deepEqual(names(rank.update([item('c',50),item('a',49),item('b',48)],time)),['a','b','c']);
  }
  assert.equal(rank.update([item('clip',155,3),item('a',109,1)],16000)[0].key,'clip');
  for (let i=0;i<20;i++) assert.equal(rank.update([item('a',109,1)],17500+3000*i)[0].key,'clip');
  assert.equal(rank.update([])[0].key,'clip');
});

test('a changing explicit name, no response, and an empty reference do not crash',()=>{
  const rank = ranking.create();
  const a = item('a',155,3), b = item('b',109,1), c = item('c',60);
  rank.update([a,b,c],1000);
  assert.deepEqual(names(rank.update([a,c],1100)),['a','c']);
  assert.deepEqual(names(rank.update([],1200)),['a','c']);
  assert.deepEqual(names(ranking.create().update([],10)),[]);
});

test('a generic still during a cut does not displace a strong gallery suggestion',()=>{
  const rank = ranking.create();
  const scene = {...item('scene',72),anchor:true};
  const other = item('other',41);
  assert.equal(rank.update([scene,other],0)[0].key,'scene');
  assert.equal(rank.update([other],3000)[0].key,'scene');
  assert.equal(rank.update([other],6000)[0].key,'scene');
  assert.equal(rank.update([item('caption',82)],9000)[0].key,'scene');
  assert.equal(rank.update([item('caption',82)],12000)[0].key,'caption');
});

test('verification requires reference support, explicit names and stills remain distinct',()=>{
  const data = {local_visual:{verified:true,support:3}};
  const hit = {via:['reference']};
  assert.equal(ranking.weigh(hit,0,data,true,'').proof,3);
  assert.equal(ranking.weigh(hit,0,{local_visual:{verified:true,support:1}},true,'').proof,0);
  assert.equal(ranking.weigh(hit,1,data,true,'').proof,0);
  assert.equal(ranking.weigh({...hit,near_duplicate:true},0,data,false,'').proof,2);
  assert.equal(ranking.weigh({explicit:true},0,{},false,'').proof,1);
  assert.equal(ranking.weigh({via:['clip']},0,data,true,'').proof,0);
  assert.equal(ranking.hints({scene_check:{hint:{title:'Weak'},supported:true}}).length,0);
  assert.equal(ranking.hints({scene_check:{hint:{title:'Strong'},clear:true}}).length,1);
});
