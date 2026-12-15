'use strict';

const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {runInNewContext} = require('node:vm');
const source = readFileSync(process.argv[2] || 'extension-quick/capture.js', 'utf8');
const models = {audio:true, local_clip:true};

function tab() {
  let now = 10000, serial = 0;
  const timers = new Map(), controller = new AbortController();
  const t = {draws:0, tracks:[], focus:true};
  const bounds = () => ({top:5, bottom:645, left:5, right:365, width:360, height:640});
  const cc = {innerText:'', getBoundingClientRect:bounds};
  const reel = {id:'first', matches:() => true, getAttribute:() => reel.id,
    querySelectorAll:selector => selector === '.ytp-caption-segment' ? [cc] : []};
  const video = {currentSrc:'blob:one', readyState:4, videoWidth:1080, videoHeight:1920,
    getBoundingClientRect:bounds, closest:selector => selector.includes('.ad-showing') ? t.ad : reel,
    captureStream() {
      t.tracks = ['video', 'audio'].map(kind => ({kind, readyState:'live', stop() { this.readyState = 'ended'; }}));
      return {getTracks:() => t.tracks, getAudioTracks:() => t.tracks.slice(1)};
    }};
  const document = {visibilityState:'visible', hasFocus:() => t.focus,
    querySelectorAll:() => [video], createElement:() => ({
      getContext:() => ({drawImage:() => { ++t.draws; }}),
      toDataURL() {
        if (t.cors) throw new DOMException('Blocked canvas', 'SecurityError');
        return 'data:image/jpeg;base64,/9j/' + btoa(String(t.draws));
      }
    })};
  const location = {hostname:'www.youtube.com', pathname:'/shorts/first', protocol:'https:'};
  const env = {document, location, innerWidth:1200, innerHeight:720, Blob, DOMException, btoa,
    getComputedStyle:el => ({display:el.hidden ? 'none' : 'block', visibility:'visible', opacity:'1'}),
    Date:class extends Date { static now() { return now; } },
    setTimeout(fn, delay) { timers.set(++serial, {fn, at:now + delay}); return serial; },
    clearTimeout(id) { timers.delete(id); },
    MediaStream:class {constructor(tracks) { this.tracks = tracks; }},
    MediaRecorder:class {
      static isTypeSupported() { return true; }
      constructor(stream) { t.recorded = stream.tracks; }
      start() { this.state = 'recording'; }
      stop() {
        this.state = 'inactive';
        if (t.stall) return;
        this.ondataavailable?.({data:new Blob([Uint8Array.of(0x1a,0x45,0xdf,0xa3)])});
        this.onstop?.();
      }
    }};
  env.window = env.top = env;
  const api = runInNewContext(source + '\nShortsCapture', env);
  function advance(ms) {
    const end = now + ms;
    while (timers.size) {
      const [id, timer] = [...timers].sort((a,b) => a[1].at - b[1].at)[0];
      if (timer.at > end) break;
      now = timer.at;
      timers.delete(id);
      timer.fn();
    }
    now = end;
  }
  function clean() {
    assert.equal(timers.size, 0);
    assert.ok(t.tracks.every(track => track.readyState === 'ended'));
  }
  return Object.assign(t, {video, cc, reel, location, document, controller, advance, clean, current:api.current,
    collect:(caps = models, clip = api.current()) => api.collect(clip, caps, controller.signal)});
}

test('discovery never reads pixels or opens a stream and rejects unrelated, protected or hidden video', () => {
  for (const change of [
    t => t.location.hostname = 'www.youtube.com.example.org', t => t.location.pathname = '/watch',
    t => t.reel.id = 'other', t => t.ad = true, t => t.video.mediaKeys = {},
    t => t.video.currentSrc = '', t => t.video.readyState = 1, t => t.video.hidden = true,
    t => t.document.visibilityState = 'hidden', t => t.focus = false
  ]) {
    const t = tab();
    assert.equal(t.current().key, 'youtube:first');
    change(t);
    assert.equal(t.current(), null);
    assert.equal(t.draws, 0);
    assert.equal(t.tracks.length, 0);
  }
});

test('one paused snapshot is immediate and a blocked canvas still allows visible subtitles', async () => {
  for (const cors of [false, true]) {
    const t = tab();
    t.video.paused = true;
    t.cors = cors;
    t.cc.hidden = true;
    t.cc.innerText = 'Невидимые данные';
    t.video.textTracks = ['hidden','showing'].map(mode => ({mode, kind:'subtitles', activeCues:[{text:mode}]}));
    const result = t.collect();
    assert.equal(t.draws, 1);
    const {frames, text, audio} = await result;
    assert.equal(frames.length, cors ? 0 : 1);
    assert.equal(text, 'showing');
    assert.equal(audio, '');
    assert.equal(t.tracks.length, 0);
    t.clean();
  }
});

test('rolling captions are merged once and finish early without retaining audio', async () => {
  const t = tab();
  t.cc.innerText = 'В старой башне спрятаны часы';
  const result = t.collect();
  t.advance(400);
  t.cc.innerText = 'спрятаны часы и огромный серебряный колокол';
  t.advance(200);
  const data = await result;
  assert.equal(data.text, 'В старой башне спрятаны часы и огромный серебряный колокол');
  assert.equal(data.audio, '');
  assert.equal(data.frames.length, 1);
  t.clean();
});

test('only enabled sources are sampled, maximum three JPEGs and bounded WebM even on stalled stop', async () => {
  for (const [audio, local_clip, stall] of [[true,true,false], [true,false,true], [false,true,false], [false,false,false]]) {
    const t = tab();
    t.stall = stall;
    const result = t.collect({audio, local_clip});
    assert.equal(t.draws, local_clip ? 1 : 0);
    if (audio) {
      assert.equal(t.recorded.length, 1);
      assert.equal(t.recorded[0].kind, 'audio');
      assert.equal(t.tracks[0].readyState, 'ended');
    } else assert.equal(t.tracks.length, 0);
    t.advance(stall ? 6000 : 5600);
    const data = await result;
    assert.equal(data.frames.length, local_clip ? 3 : 0);
    assert.ok(data.frames.every(frame => frame.startsWith('/9j/')));
    assert.equal(data.audio, audio && !stall ? 'GkXfow==' : '');
    t.clean();
  }
});

test('cancellation, route change, player replacement and hidden tabs discard the entire sample', async () => {
  for (const change of [
    t => t.controller.abort(), t => t.video.currentSrc = 'blob:two',
    t => t.location.pathname = '/shorts/second', t => t.document.visibilityState = 'hidden'
  ]) {
    const t = tab();
    const result = t.collect();
    change(t);
    if (!t.controller.signal.aborted) t.advance(200);
    t.clean();
    await assert.rejects(result, {name:'AbortError'});
  }
});

test('pausing after the first frame ends capture immediately, and abort interrupts pending encoding', async () => {
  for (const stall of [false, true]) {
    const t = tab();
    t.stall = stall;
    const pending = t.collect();
    t.video.paused = true;
    t.advance(200);
    if (stall) {
      t.controller.abort();
      await assert.rejects(pending, {name:'AbortError'});
    } else assert.equal((await pending).frames.length, 1);
    t.clean();
  }
});

test('a stale or pre-cancelled click never accesses the media', async () => {
  for (const cancel of [false, true]) {
    const t = tab();
    const clip = t.current();
    if (cancel) t.controller.abort();
    else t.video.currentSrc = 'blob:replacement';
    await assert.rejects(t.collect(models, clip), {name:'AbortError'});
    assert.equal(t.draws, 0);
    assert.equal(t.tracks.length, 0);
    t.clean();
  }
});

test('live mode waits for measured positions even with sufficient subtitles', async () => {
  const t = tab();
  t.cc.innerText='Больше восьми слов в субтитрах достаточно для поиска без звука';
  t.video.currentTime=1;
  const result=t.collect({...models,continuous:true});
  for (const n of [2.01,3.04]) {t.video.currentTime=n; t.advance(1000);}
  const data=await result;
  assert.equal(data.frames.length,3);
  assert.deepEqual(Array.from(data.positions),[1000,2010,3040]);
  assert.deepEqual(Array.from(data.times),[0,1010,2040]);
  assert.equal(t.tracks.length,0);
  t.clean();
});

test('a stream-backed player keeps its own audio and video tracks alive', async () => {
  const t=tab();
  const track=kind=>({kind,readyState:'live',stop(){this.readyState='ended';}});
  const video=track('video'), audio=track('audio'), copy=track('audio');
  audio.clone=()=>copy;
  t.video.srcObject={getAudioTracks:()=>[audio],getTracks:()=>[video,audio]};
  const result=t.collect({...models,continuous:true});
  t.advance(2800);
  assert.equal((await result).audio,'GkXfow==');
  assert.equal(audio.readyState,'live');
  assert.equal(video.readyState,'live');
  assert.equal(copy.readyState,'ended');
  t.clean();
});
