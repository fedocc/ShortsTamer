'use strict';
const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {runInNewContext} = require('node:vm');
const {tab, flush} = require('./shorts-tab.cjs');

const answer = (count, ok, title='Casablanca') => ({
  hits:[{title, target_id:'wiki:57585', via:['reference'], thumbnail:true, year:1942}],
  local_visual:{frames:count,verified:ok,reference_movies:26,support:ok ? count : 0},
  search_ms:25,corpus_mode:'cmu'
});
async function respond(t, data) {
  assert.ok(t.pending.length);
  t.pending.shift()(data);
  await flush();
}

test('no catalog probe until a trusted choice, failed probe never grants capture or redirects frames', async () => {
  const t = tab();
  await t.click('catalogue', false);
  assert.equal(t.messages.length, 0);
  await t.click('catalogue');
  assert.equal(t.pressed('catalogue'), 'false');
  assert.equal(t.draws.length, 0);
  assert.equal(t.messages[0].catalog, 'cmu');
  assert.match(t.panel.text, /Open-Defense/);
  await t.click();
  assert.equal(t.searches.length, 1);
  assert.equal(t.searches[0].catalog, undefined);
});

test('one frame per second, no speculative card, one verified poster, no further frames until navigation', async () => {
  const t = tab({cinemaReady:true});
  await t.click('catalogue');
  assert.equal(t.pressed('catalogue'),'true');
  await t.advance(800);
  assert.equal(t.draws.length,0);
  await t.click();
  for(let n=1;n<=4;n++) {
    if(n>1)await t.advance(1000);
    const msg = t.searches.at(-1);
    assert.deepEqual(msg.frameTimesMs,Array.from({length:n},(_,i)=>i*1000));
    assert.deepEqual(msg.localFrames,t.draws.map(r=>r.jpeg));
    assert.equal(msg.catalog,'cmu');
    assert.equal(msg.localConsent,true);
    await respond(t,answer(n,n===4));
    if(n<4)assert.doesNotMatch(t.panel.text,/Casablanca/);
  }
  assert.match(t.panel.text,/Casablanca/);
  assert.equal(t.control('title').href,'https://en.wikipedia.org/?curid=57585');
  assert.equal(t.messages.at(-1).targetId,'wiki:57585');
  assert.equal(t.messages.at(-1).catalog,'cmu');
  await t.advance(4000);
  assert.equal(t.draws.length,4);
  assert.equal(t.photos.length,1);
  t.visit('another');
  await t.advance(1000);
  assert.doesNotMatch(t.panel.text,/Casablanca/);
  assert.equal(t.searches.at(-1).videoKey,'youtube:another');
  assert.deepEqual(t.searches.at(-1).frameTimesMs,[0]);
  assert.equal(t.streams,0);
});

test('sliding buffer bounded at 12 and purged on pause, loop, seek, manual mode and leaving Shorts', async () => {
  const t = tab({cinemaReady:true});
  await t.click('catalogue');
  await t.click();
  for(let n=1;n<=15;n++){
    if(n>1)await t.advance(1000);
    const msg=t.searches.at(-1);
    assert.equal(msg.localFrames.length,Math.min(n,12));
    assert.deepEqual(msg.localFrames,t.draws.slice(-12).map(d=>d.jpeg));
    await respond(t,answer(msg.localFrames.length,false));
  }
  t.video.paused=true;await t.advance(1500);
  t.video.paused=false;await t.advance(1000);
  assert.deepEqual(t.searches.at(-1).frameTimesMs,[0]);
  await respond(t,answer(1,false));
  for (const pos of [0,30]) {
    t.video.currentTime=pos;
    await t.advance(1000);
    assert.deepEqual(t.searches.at(-1).frameTimesMs,[0]);
    await respond(t,answer(1,false));
  }
  await t.click('frame');
  assert.equal(t.searches.at(-1).catalog,'cmu');
  assert.equal(t.searches.at(-1).frameTimesMs,undefined);
  await respond(t,answer(1,false));
  await t.click('resume');await t.advance(1000);
  assert.deepEqual(t.searches.at(-1).frameTimesMs,[0]);
  t.location.pathname='/watch';
  await t.advance(500);
  assert.equal(t.pressed('catalogue'),'false');
  assert.equal(t.pressed('auto'),'false');
});

test('old backend, bad support and previous tab cannot pin; switching with a pending response cancels capture', async () => {
  const t = tab({cinemaReady:true});
  await t.click('catalogue');await t.click();
  await respond(t,answer(1,true));
  assert.doesNotMatch(t.panel.text,/Casablanca/);
  await t.advance(1000);
  await respond(t,answer(2,false));
  await t.advance(1000);
  await respond(t,{...answer(3,true),corpus_mode:'pilot'});
  assert.doesNotMatch(t.panel.text,/Casablanca/);
  await t.advance(1000);
  await t.click('catalogue');
  assert.equal(t.pressed('auto'),'false');
  await respond(t,answer(4,true));
  assert.doesNotMatch(t.panel.text,/Casablanca/);
  assert.equal(t.photos.length,0);
  await t.click();
  assert.equal(t.searches.at(-1).catalog,undefined);
});

test('worker uses only the fixed local address, checks times and strips routing identifiers', async () => {
  const sent=[];
  let listener;
  const runtime={id:'mock',getURL:x=>'chrome-extension://mock/'+x,onMessage:{addListener:fn=>listener=fn}};
  const fetch=async (url,options)=>{
    sent.push({url,options});
    if (url.endsWith('jpg'))return new Response(Buffer.from([255,216,255,1,255,217]),{headers:{'Content-Type':'image/jpeg'}});
    return {ok:true,json:async()=>({hits:[]})};
  };
  runInNewContext(readFileSync('extension-yandex/background.js','utf8'),{chrome:{runtime},fetch,AbortSignal,atob,btoa});
  const sender={url:'https://www.youtube.com/shorts/mock',tab:{id:123},frameId:0,id:'mock'};
  const send=(msg,from=sender)=>new Promise(resolve=>{if(!listener(msg,from,resolve)) resolve(false);});
  const q={type:'search',videoKey:'youtube:123',catalog:'cmu',text:'',source:'video',localConsent:true,
    localFrames:Array(12).fill('/9j/AAAA'),frameTimesMs:Array.from({length:12},(_,i)=>i*1000)};
  for(const variant of [{catalog:'http://example.org/'},{catalog:undefined},{source:'caption'},{localConsent:false},
    {frameTimesMs:undefined},{frameTimesMs:[]},{frameTimesMs:Array(12).fill(0)},
    {frameTimesMs:q.frameTimesMs.map((v,i)=>i===11 ? 12001 : v)},
    {frameTimesMs:q.frameTimesMs.map((v,i)=>i===5 ? 5000.1 : v)},
    {frameTimesMs:[...q.frameTimesMs,12000],localFrames:[...q.localFrames,'/9j/AAAA']}]){
    assert.equal(await send({...q,...variant}),false);
  }
  assert.equal(sent.length,0);
  assert.deepEqual((await send(q)).hits,[]);
  assert.equal(sent[0].url,'http://127.0.0.1:7344/search');
  assert.deepEqual(JSON.parse(sent[0].options.body),{text:'',source:'video',localConsent:true,
    localFrames:q.localFrames,frameTimesMs:q.frameTimesMs});
  const photo={type:'preview',targetId:'wiki:57585',videoKey:q.videoKey,catalog:'cmu'};
  for(const variant of [{targetId:'wiki:../1'},{targetId:'tt1234567'},{number:2},{catalog:undefined}]){
    assert.equal((await send({...photo,...variant})).error,true);
  }
  assert.equal(sent.length,1);
  assert.match((await send(photo)).dataUrl,/^data:image\/jpeg;base64,/);
  assert.equal(sent.at(-1).url,'http://127.0.0.1:7344/thumb/wiki:57585.jpg');
});
