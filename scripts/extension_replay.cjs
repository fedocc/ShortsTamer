'use strict';
// Run with a local --third --serve --media server (7344), after --gallery. Never contacts YouTube.
// Real worker and content scripts. The DOM, one-second clock, video element and JPEG delivery are simulated.
const {readFileSync} = require('node:fs');
const {spawn} = require('node:child_process');
const {createInterface} = require('node:readline');
const {runInNewContext} = require('node:vm');
const assert = require('node:assert/strict');
const {performance} = require('node:perf_hooks');
const {tab,flush} = require('../tests/shorts-tab.cjs');

const root='http://127.0.0.1:7344';
const sender={url:'https://www.youtube.com/shorts/replay',tab:{id:123},frameId:0,id:'shortstamer-replay'};
let listener;
const runtime = {id:sender.id,getURL:s=>'chrome-extension://shortstamer-replay/'+s,
  onMessage:{addListener:fn=>listener=fn}};
const requests=[];
async function localFetch(url, options) {
  assert.equal(new URL(url).origin,root);
  assert.equal(options.redirect,'error');
  if (url.endsWith('/search')) {
    const data=JSON.parse(options.body);
    assert.deepEqual(Object.keys(data).sort(),['frameTimesMs','localConsent','localFrames','source','text']);
    assert.equal(data.text,'');
    assert.equal(data.localConsent,true);
    assert.equal(data.source,'video');
    requests.push(data.localFrames.length);
  }
  return fetch(url,options);
}
runInNewContext(readFileSync('extension-yandex/background.js','utf8'),
  {chrome:{runtime},fetch:localFetch,AbortSignal,atob,btoa});

async function play(trial) {
  const calls = new Set(), ms=[];
  let image=false, step=0;
  function transport(message) {
    const start=performance.now();
    const promise=new Promise((resolve,reject)=>{
      if (!listener(message,sender,v=>{
        if(v.error)return reject(Error('Local '+message.type+' failed'));
        if(message.type==='preview')image=v.dataUrl?.startsWith('data:image/jpeg;base64,')===true;
        if(message.type==='search')ms.push(Math.round((performance.now()-start)*1000)/1000);
        resolve(v);
      }))reject(Error('Extension worker rejected '+message.type));
    });
    calls.add(promise);
    return promise;
  }
  async function drain(){
    while(calls.size){
      const current=[...calls];
      await Promise.all(current);
      for(const call of current)calls.delete(call);
      await flush();
    }
  }
  requests.length=0;
  const t=tab({transport,localFrame:i=>trial.frames[i]});
  await t.click('catalogue');
  await drain();
  assert.equal(t.pressed('catalogue'),'true','Check port 7344 and the reference gallery');
  t.video.currentTime=.5;
  assert.equal(trial.frames.length,12);
  await t.click();
  let pinned=null;
  for(let n=1;n<=12;n++){
    if(n>1)await t.advance(1000);
    await drain();
    const card=t.control('title');
    if(card){
      const url=new URL(card.href);
      assert.equal(url.origin,'https://en.wikipedia.org');
      const id='wiki:'+url.searchParams.get('curid');
      if(!pinned){pinned=id;step=n;}
      assert.equal(id,pinned);
    }else assert.equal(pinned,null);
  }
  assert.equal(t.streams,0);
  assert.deepEqual(requests,Array.from({length:step||12},(_,i)=>i+1));
  assert.equal(ms.length,requests.length);
  if(pinned) assert.equal(image,true,'The card is missing a local preview');
  await t.click();
  return {file_id:trial.file_id,family:trial.family,expected:trial.wanted,pinned,image,
    first_frame:step||null,search_ms:ms};
}

async function main(){
  const python=process.platform==='win32'?'.venv/Scripts/python.exe':'.venv/bin/python';
  const options=process.env.SHORTSTAMER_ORIGINAL_ONLY==='1' ? []:['--controls'];
  const proc=spawn(python,['-u','-m','scripts.extension_inputs',...options],{stdio:['ignore','pipe','inherit']});
  const exit=new Promise((resolve,reject)=>{proc.on('close',resolve);proc.on('error',reject);});
  let count=0;
  try {
    for await(const line of createInterface({input:proc.stdout,crlfDelay:Infinity})){
      const observation=await play(JSON.parse(line));
      process.stdout.write(JSON.stringify(observation)+'\n');
      count++;
    }
    assert.equal(await exit,0);
    assert.equal(count,options.length?62:29);
  } finally { if(proc.exitCode===null)proc.kill(); }
}
main().catch(e=>{console.error(e.message);process.exitCode=1;});
