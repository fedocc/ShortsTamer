'use strict';

const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {runInNewContext} = require('node:vm');
const capture = runInNewContext(readFileSync('extension-quick/capture.js','utf8')+'\nShortsCapture;');
const source = ['ranking','lookup'].map(name =>
  readFileSync('extension-quick/' + name + '.js', 'utf8')).join('\n');
const clip = {key:'youtube:123',video:{},scope:{},source:'blob:one'};
const film = {title:'One', year:1990, target_scope:'movie',target_id:'tt1234567', thumbnail:true};
const trailer = {target_id:'wiki:57585',title:'Casablanca',year:1942,thumbnail:true};
const ok = {status:'ok', local_clip:true, audio:true};
const cmu = {...ok,corpus_mode:'cmu'};
const offline = {error:true};
const batch = (...positions) => ({frames:positions.map(t=>'frame-'+t),positions});
const tick = () => new Promise(resolve => setImmediate(resolve));

function fixture(answer, titles) {
  const calls = [], controller = new AbortController();
  const api = {current:()=>clip,merge:capture.merge};
  const runtime = {sendMessage:async msg => {calls.push(msg); return answer?.(msg);}};
  const lookup = runInNewContext(source+'\nShortsLookup;', {
    ShortsCapture:api, ShortsTitles:titles, chrome:{runtime}, DOMException
  });
  return {calls,controller,api,lookup,open:()=>lookup.open(clip,controller.signal),
    searches:()=>calls.filter(m=>m.type==='search')};
}

test('an offline session only probes health and a new session can recover',async()=>{
  let online = false;
  const t = fixture(m=>!online?offline:m.type==='health'?ok:{hits:[film]});
  const first = await t.open();
  assert.equal(first.online,false);
  assert.equal((await first.analyze({frames:['raw'],audio:'sound'})).error,'offline');
  assert.deepEqual(t.calls.map(c=>c.type),['health','health']);
  online = true;
  const live = await t.open();
  assert.equal(live.online,true);
  assert.equal((await live.analyze(batch(0))).items[0].title,film.title);
  assert.equal(t.searches().length,1); // The second host did not identify itself as CMU.
});

test('named suggestions work offline and identical suggestions do not refresh the ranking',async()=>{
  const t=fixture(()=>offline,{match:desc=>desc?.title===film.title?[{...film,explicit:true}]:[]});
  const live=await t.open();
  const desc={title:film.title};
  const result=live.suggest(desc);
  assert.equal(result.items[0].key,film.target_id);
  assert.equal(live.suggest(desc),null);
  assert.equal((await live.analyze({},desc)).items[0].title,film.title);
  assert.equal(await result.photo(film.target_id),'');
  assert.equal(t.calls.length,2);
});

test('pilot combines description, speech, captions and frames with explicit local consent',async()=>{
  const t=fixture(m=>m.catalog?offline:m.type==='health'?ok:m.type==='transcribe'?{text:'Speech'}:{hits:[film]});
  const live=await t.open();
  assert.deepEqual(structuredClone(live.service),{audio:true,local_clip:true,continuous:true});
  const media={...batch(0),text:'words',audio:'sound'};
  const result=await live.analyze(media,{text:'<b>Short</b>'});
  assert.deepEqual(t.calls.map(m=>m.type),['health','health','transcribe','search']);
  assert.ok(t.calls.every(m=>m.videoKey===clip.key));
  assert.equal(t.calls[2].audio,'sound');
  assert.equal(media.audio,'');
  assert.equal(t.calls[2].localConsent,true);
  const [request]=t.searches();
  assert.equal(request.text,'Short Speech words');
  assert.equal(request.source,'speech');
  assert.deepEqual(request.localFrames,media.frames);
  assert.equal(request.localConsent,true);
  assert.equal(request.frameTimesMs,undefined);
  assert.equal(result.items[0].url,'https://www.imdb.com/title/tt1234567/');
});

test('both probes and both searches run concurrently, with one transcription and catalog-specific requests',async()=>{
  let releaseHealth,releaseSearch;
  const waitingHealth=new Promise(resolve=>{releaseHealth=resolve;});
  const waitingSearch=new Promise(resolve=>{releaseSearch=resolve;});
  const t=fixture(m=>{
    if (m.type==='health') return m.catalog?cmu:waitingHealth;
    if (m.type==='transcribe') return {text:'speech'};
    if (m.type==='preview') return {dataUrl:'data:image/jpeg;base64,/9j/AAAA'};
    return m.catalog?{hits:[trailer]}:waitingSearch;
  });
  const opening=t.open();
  await tick();
  assert.deepEqual(t.calls.map(m=>m.catalog),[undefined,'cmu']);
  releaseHealth(ok);
  const live=await opening;
  const analyzing=live.analyze({...batch(10000,11000,12017),audio:'sound'});
  await tick();
  assert.equal(t.calls.filter(m=>m.type==='transcribe').length,1);
  assert.equal(t.calls.find(m=>m.type==='transcribe').catalog,undefined);
  const [pilot,gallery]=t.searches();
  assert.equal(t.searches().length,2);
  assert.equal(pilot.catalog,undefined);
  assert.equal(pilot.source,'speech');
  assert.equal(pilot.frameTimesMs,undefined);
  assert.equal(gallery.catalog,'cmu');
  assert.equal(gallery.source,'video');
  assert.deepEqual(Array.from(gallery.frameTimesMs),[0,1000,2017]);
  assert.deepEqual(Array.from(gallery.localFrames),pilot.localFrames);
  assert.ok(t.searches().every(m=>m.text==='speech' && m.localConsent===true));
  releaseSearch({hits:[film]});
  const result=await analyzing;
  const movie=result.items.find(item=>item.key===trailer.target_id);
  assert.equal(movie.url,'https://en.wikipedia.org/?curid=57585');
  assert.equal(movie.cmu,true);
  assert.ok(result.items.some(item=>item.key===film.target_id));
  assert.equal(await result.photo(movie.photo,movie.cmu),'data:image/jpeg;base64,/9j/AAAA');
  assert.equal(t.calls.at(-1).catalog,'cmu');
});

test('a CMU-only session preserves real playback offsets when no absolute positions are available',async()=>{
  const t=fixture(m=>!m.catalog?offline:m.type==='health'?cmu:{hits:[trailer]});
  const live=await t.open();
  const out=await live.analyze({frames:['a','b','c'],text:'test',times:[0,1000,2017]});
  const [request]=t.searches();
  assert.equal(request.source,'video');
  assert.equal(request.catalog,'cmu');
  assert.deepEqual(request.frameTimesMs,[0,1000,2017]);
  assert.equal(out.items[0].url,'https://en.wikipedia.org/?curid=57585');
});

test('a text-only host never receives images, and a failed image request retries only on that host',async()=>{
  const t=fixture(m=>{
    if (m.type==='health') return m.catalog?cmu:{...ok,audio:false,local_clip:false};
    if (m.type==='transcribe') return {text:'words'};
    if (m.localFrames) throw Error('gallery temporarily unavailable');
    return m.catalog?offline:{hits:[film]};
  });
  const live=await t.open();
  const out=await live.analyze({...batch(120,1180,2210),text:'words',audio:'sound'});
  assert.equal(out.items[0].title,film.title);
  assert.equal(t.calls.find(m=>m.type==='transcribe').catalog,'cmu');
  const [pilot,combined,retry]=t.searches();
  assert.equal(t.searches().length,3);
  assert.equal(pilot.localFrames,undefined);
  assert.equal(pilot.localConsent,undefined);
  assert.equal(pilot.catalog,undefined);
  assert.equal(combined.catalog,'cmu');
  assert.ok(combined.localFrames);
  assert.equal(retry.catalog,'cmu');
  assert.equal(retry.text,'words');
  assert.equal(retry.localFrames,undefined);
  assert.equal(retry.frameTimesMs,undefined);
  assert.equal(retry.localConsent,undefined);
});

test('neither a missing input nor an empty search invents a card',async()=>{
  const t=fixture(m=>m.type==='health'?ok:m.localFrames?offline:{hits:[]});
  const live=await t.open();
  assert.equal((await live.analyze({frames:[]})).error,'empty');
  assert.equal(t.searches().length,0);
  assert.equal((await live.analyze({frames:['jpeg'],text:'caption'})).error,'none');
  assert.equal(t.calls.at(-1).text,'caption');
  assert.equal(t.calls.at(-1).localFrames,undefined);
});

test('timeline spans rounds but resets on loop, seek, invalid positions and new sessions',async()=>{
  const t=fixture(m=>!m.catalog?offline:m.type==='health'?cmu:{hits:[trailer]});
  const live=await t.open();
  await live.analyze(batch(100,1100));
  await live.analyze(batch(2050));
  assert.deepEqual(Array.from(t.calls.at(-1).frameTimesMs),[0,1000,1950]);
  await live.analyze(batch(300));
  assert.equal(t.calls.at(-1).frameTimesMs,undefined);
  await live.analyze(batch(1300,2300));
  assert.deepEqual(Array.from(t.calls.at(-1).localFrames),['frame-300','frame-1300','frame-2300']);
  await live.analyze(batch(9010));
  assert.equal(t.calls.at(-1).frameTimesMs,undefined);
  await live.analyze({frames:['invalid'],positions:[NaN]});
  await live.analyze(batch(9200,10200));
  assert.equal(t.calls.at(-1).frameTimesMs,undefined);
  const next=await t.open();
  await next.analyze(batch(11200));
  assert.equal(t.calls.at(-1).frameTimesMs,undefined);
});

test('the gallery timeline never exceeds nine frames or 12 seconds and detects repeated positions',()=>{
  const timeline=fixture().lookup.timeline();
  for (const step of [500,2100]) {
    let sequence;
    for (let i=0;i<15;i++) sequence=timeline(batch(i*step));
    assert.equal(sequence.frames.length,step===500?9:6);
    assert.equal(sequence.times[0],0);
    assert.ok(sequence.times.at(-1)<=12000);
    assert.equal(timeline(batch(step*14)).times,undefined);
  }
});

test('identical processed input is skipped, a failed input retries, and new dialogue is accumulated once',async()=>{
  let failed=true;
  const t=fixture(m=>m.type==='health'?ok:failed?offline:{hits:[film]});
  const live=await t.open();
  const media={frames:['same'],text:'first line'};
  assert.equal((await live.analyze(media)).error,'search');
  assert.equal(t.searches().length,2); // Combined input, then text only.
  failed=false;
  assert.equal((await live.analyze(media)).items[0].title,film.title);
  assert.equal((await live.analyze({...media})).unchanged,true);
  assert.equal(t.searches().length,3);
  await live.analyze({...media,text:'second line'},{text:'blurb'});
  assert.equal(t.calls.at(-1).text,'blurb first line second line');
  await live.analyze({...media,text:'second line',frames:['changed']},{text:'blurb'});
  assert.equal(t.calls.at(-1).text,'blurb first line second line');
  assert.equal(t.searches().length,5);
});

test('a changed Short or a replaced player invalidates a late transcription before search',async()=>{
  for (const change of [{source:'blob:second'},{key:'youtube:other'},{video:{}},{scope:{}}]) {
    const t=fixture(m=>{
      if (m.type==='health') return ok;
      t.api.current=()=>({...clip,...change});
      return {text:'Late'};
    });
    const live=await t.open();
    await assert.rejects(live.analyze({...batch(0),audio:'sound'}),{name:'AbortError'});
    assert.equal(t.calls.at(-1).type,'transcribe');
    assert.equal(t.searches().length,0);
  }
});

test('aborted rounds and closed sessions discard late replies and revoke future access',async()=>{
  let release;
  const waiting=new Promise(resolve=>{release=resolve;});
  const t=fixture(m=>m.type==='health'?ok:waiting);
  const live=await t.open();
  const round=new AbortController();
  const pending=live.analyze(batch(30),{},round.signal);
  await tick();
  round.abort();
  release({hits:[film]});
  await assert.rejects(pending,{name:'AbortError'});
  const out=await live.analyze(batch(30));
  assert.equal(out.items[0].key,film.target_id);
  t.controller.abort();
  await assert.rejects(live.analyze(batch(1000)),{name:'AbortError'});
  await assert.rejects(out.photo(film.target_id),{name:'AbortError'});
  assert.throws(()=>live.suggest({}),{name:'AbortError'});
  assert.equal(t.searches().length,2);
});

test('deduplicate episodes, keep distinct remakes and ignore untrusted URLs',()=>{
  const series={series_title:'The Office',series_imdb_id:'tt0386676',target_scope:'episode'};
  const list=fixture().lookup.candidates({hits:[series,series,film,
    {...film,year:2020,target_id:'tt2345678',imdb_url:'https://example.net/'},film]});
  assert.equal(list.length,3);
  assert.equal(list[0].photo,'tt0386676');
  assert.equal(list[0].meta,'Сериал');
  assert.equal(list[2].url,'https://www.imdb.com/title/tt2345678/');
  assert.match(list[2].meta,/2020/);
});
