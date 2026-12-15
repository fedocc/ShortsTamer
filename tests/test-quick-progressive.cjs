'use strict';
const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {runInNewContext} = require('node:vm');

const source = name => readFileSync('extension-quick/' + name + '.js','utf8');
const film = {target_id:'wiki:123',title:'Previous',target_scope:'movie'};
const next = {target_id:'wiki:234',title:'Better',target_scope:'movie'};
const clip = {key:'youtube:123',video:{},scope:{},source:'blob:one'};

async function session(answer) {
  const calls = [];
  const capture = runInNewContext(source('capture') + '\nShortsCapture;');
  const runtime = {sendMessage: async msg => {
    if (!msg.catalog) return {error:true};
    if (msg.type === 'health') return {status:'ok',corpus_mode:'cmu',retrieval_version:4};
    calls.push(msg);
    return answer(msg);
  }};
  const lookup = runInNewContext(source('ranking') + '\n' + source('lookup') + '\nShortsLookup;',
    {chrome:{runtime},ShortsCapture:{current:()=>clip,merge:capture.merge}, DOMException});
  const controller = new AbortController();
  const live = await lookup.open(clip,controller.signal);
  return {calls,live,lookup};
}

test('weak top ten plus fresh evidence triggers targeted retrieval and corrects a stale guess',async () => {
  const {calls,live} = await session(q => q.refine ?
    {hits:[next],retrieval:{needs_more:false,refined:true}} :
    {hits:[film],retrieval:{needs_more:true}});
  const meta = {text:'Shorts'};
  const a = await live.analyze({text:'на дороге стояла телега'},meta);
  assert.equal(a.more,true);
  assert.equal(calls[0].refine,undefined);
  assert.equal((await live.analyze({text:'стояла телега'},meta)).unchanged,true);
  const b = await live.analyze({text:'Телега с оранжевыми колёсами'},meta);
  assert.equal(calls.length,2);
  assert.equal(calls[1].refine,true);
  assert.equal(calls[1].dialogue,'на дороге стояла Телега с оранжевыми колёсами');
  assert.equal(calls[1].text,'Shorts ' + calls[1].dialogue);
  assert.equal(b.items[0].title,next.title);
  assert.equal(b.more,false);
  await live.analyze({text:'другие новые слова'},meta);
  assert.equal(calls[2].refine,undefined);
});

test('a better late match replaces a weak initial result without claiming verification',async () => {
  const match = {...next,record_type:'subtitle_fragment',text:'детали новой реплики',
    dialogue:{terms:5,pairs:2,idf:23,conflict:false,verified:false}};
  const {live} = await session(q => q.refine ?
    {hits:[match],retrieval:{needs_more:true,refined:true,route:'local_candidate'}} :
    {hits:[film],retrieval:{needs_more:true}});
  await live.analyze({text:'Было довольно поздно'});
  const result = await live.analyze({text:'Внезапно появились детали новой реплики'});
  assert.equal(result.items[0].title,next.title);
  assert.equal(result.more,true);
  assert.equal(result.items[0].proof,0);
  assert.equal(result.items[0].reason,'Похожая реплика');
});

test('a later passage can correct an article even before a second challenge, but cannot take a verified title',async () => {
  const match = {...next,record_type:'subtitle_fragment',text:'детали новой реплики',
    dialogue:{reranked:true,terms:5,pairs:2,idf:23,conflict:false,verified:false}};
  for (const verified of [false,true]) {
    const initial = verified ? {...film,record_type:'subtitle_fragment',dialogue:{verified:true}} : film;
    const {live} = await session(q => q.dialogue.includes('поздно') && !q.dialogue.includes('детали') ?
      {hits:[initial],retrieval:{needs_more:false}} :
      {hits:[match],retrieval:{needs_more:true,route:'local_candidate'}});
    await live.analyze({text:'Было довольно поздно'});
    const result = await live.analyze({text:'Внезапно появились детали новой реплики'});
    assert.equal(result.items[0].title,verified ? film.title : next.title);
    assert.equal(result.items[0].proof,verified ? 2 : 0);
  }
});

test('three extra retrieval passes per segment, no repeated evidence after seeking',async () => {
  const {calls,live} = await session(() => ({hits:[film], retrieval:{needs_more:true}}));
  for (let i=0; i<10; i++) await live.analyze({text:'дорожка'+i+' остановка'+i});
  assert.equal(calls.filter(q => q.refine).length,3);
  live.rewind();
  await live.analyze({text:'после перемотки'});
  assert.equal(calls.at(-1).dialogue,'после перемотки');
  assert.equal(calls.at(-1).refine,undefined);
});

test('a late response from a previous segment has no authority over the new search',async () => {
  let finish;
  const {live} = await session(q => q.dialogue === 'первая сцена' ?
    new Promise(resolve => {finish=resolve;}) : {hits:[next]});
  const pending = live.analyze({text:'первая сцена'});
  live.rewind();
  finish({hits:[film]});
  assert.equal((await pending).unchanged,true);
  const fresh = await live.analyze({text:'новая сцена'});
  assert.equal(fresh.items[0].title,next.title);
});

test('episode numbers need corroboration and the link must identify the actual episode',async () => {
  const {lookup} = await session();
  const row = {title:'Example',series_title:'The Show',series_imdb_id:'tt1234567',
    target_id:'tt9876543',target_scope:'episode',season:4,episode:18,record_type:'subtitle_fragment'};
  assert.equal(lookup.candidates({hits:[row]})[0].meta,'Сериал');
  const review = {...row,dialogue:{verified:false,source_ambiguous:true}};
  const [unconfirmed] = lookup.candidates({hits:[review]},true);
  assert.equal(unconfirmed.meta,'Сериал');
  assert.match(unconfirmed.reason,/похожи/);
  assert.equal(unconfirmed.proof,0);
  const tentative = {...row,dialogue:{reranked:true,possible_episode:true}};
  const [possible] = lookup.candidates({hits:[tentative]},true);
  assert.equal(possible.meta,'Возможно · Сезон 4 · Серия 18');
  assert.equal(possible.url,'https://www.imdb.com/title/tt9876543/');
  assert.equal(possible.proof,0);
  assert.equal(lookup.candidates({hits:[film,tentative]},true)[1].meta,'Сериал');
  const verified = {...row,dialogue:{verified:true}};
  const [result] = lookup.candidates({hits:[verified]},true);
  assert.equal(result.meta,'Сезон 4 · Серия 18');
  assert.equal(result.url,'https://www.imdb.com/title/tt9876543/');
  assert.equal(result.reason,'Совпала реплика');
  assert.equal(lookup.candidates({hits:[{...verified,target_scope:'episode_group'}]})[0].meta,'Сериал');
  assert.equal(lookup.candidates({hits:[{...verified,episode:-1}]})[0].meta,'Сериал');
});

function fixture(tracks=[],button=null) {
  const player = {querySelector:()=>button,querySelectorAll:s=>s==='video'?[video]:[],
    getAttribute:()=>null,matches:()=>true,contains:()=>true};
  const video = {currentSrc:'blob:source',textTracks:tracks,readyState:3,videoWidth:360,videoHeight:640,
    getBoundingClientRect:()=>({width:360,height:640,left:0,top:0,right:360,bottom:640}),
    closest:sel=>sel.includes('ad-showing')?null:player};
  const document = {visibilityState:'visible',hasFocus:()=>true,querySelectorAll:()=>[video]};
  const window = {}; window.top=window;
  const api = runInNewContext(source('capture') + '\nShortsCapture;',{
    document,window,location:{protocol:'https:',hostname:'www.youtube.com',pathname:'/shorts/demo'},
    getComputedStyle:()=>({visibility:'visible'}),innerWidth:1000,innerHeight:900,clearTimeout,setTimeout});
  const control = new AbortController();
  api.enableCaptions(api.current(),control.signal);
  return {control,video};
}

test('captions respect the active language, earlier preferences and manual changes',() => {
  const en = {kind:'subtitles',language:'en',mode:'disabled'};
  const ru = {kind:'captions',language:'ru',mode:'disabled'};
  const a = fixture([en,ru]);
  assert.equal(ru.mode,'showing'); assert.equal(en.mode,'disabled');
  a.control.abort();
  assert.equal(ru.mode,'disabled');
  en.mode='showing';
  const b = fixture([en,ru]);
  b.control.abort();
  assert.equal(en.mode,'showing'); assert.equal(ru.mode,'disabled');
  en.mode='disabled';
  const c = fixture([ru]);
  ru.mode='hidden';
  c.control.abort();
  assert.equal(ru.mode,'hidden');
});

test('only one scoped CC click, restored on stop and never applied to a replacement video',() => {
  const button = new EventTarget();
  let on=false;
  button.getAttribute = k => k==='aria-pressed'?String(on):null;
  button.isConnected=true;
  button.click=()=>{on=!on;button.dispatchEvent(new Event('click'));};
  const a=fixture([],button);
  assert.equal(on,true);
  a.control.abort();
  assert.equal(on,false);
  const b=fixture([],button);
  button.click(); button.click();
  b.control.abort();
  assert.equal(on,true,'manual toggle wins');
  on=false;
  const c=fixture([],button);
  c.video.currentSrc='blob:two';
  c.control.abort();
  assert.equal(on,true,'no effect on a new media source');
});
