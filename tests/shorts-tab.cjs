'use strict';
// An isolated fake Shorts tab per case. No HTTP, real media or wall-clock timers.
const {readFileSync} = require('node:fs');
const {runInNewContext} = require('node:vm');
const assert = require('node:assert/strict');
const filename = process.argv[2] || 'extension-yandex/content.js';
const script = readFileSync(filename, 'utf8');
const flush = () => new Promise(setImmediate);

function tab({transport, localFrame, cinemaReady = false} = {}) {
  const messages = [], pending = [], photos = [], draws = [], recordings = [];
  const timers = new Map(), page = {}, location = {hostname:'www.youtube.com'};
  let now = 100000, serial = 0, video, streams = 0;
  // Keep the 350 ms discovery poll independent of the 1 s capture interval.
  function schedule(fn, delay, repeat = false) {
    timers.set(++serial, {fn, at:now + delay, repeat:repeat ? delay : 0});
    return serial;
  }
  async function advance(ms) {
    const end = now + ms;
    await flush();
    while (true) {
      const next = [...timers.entries()].sort((a,b) => a[1].at - b[1].at)[0];
      const at = Math.min(end, next?.[1].at ?? Infinity);
      if (video && !video.paused) video.currentTime += (at - now) / 1000;
      now = at;
      if (!next || next[1].at > end) break;
      const [id, timer] = next;
      if (timer.repeat) timer.at += timer.repeat;
      else timers.delete(id);
      timer.fn();
      await flush();
    }
  }

  class Element {
    constructor(tag) {
      Object.assign(this, {tagName:tag.toUpperCase(), textContent:'', innerText:'', hidden:false,
        style:{}, dataset:{}, children:[], events:{}, attributes:{}});
    }
    append(...items) { this.children.push(...items); }
    replaceChildren(...items) { this.children = items; }
    get firstChild() { return this.children[0] ?? null; }
    get text() { return [this.textContent, ...this.children.filter(x => !x.hidden).map(x => x.text)].join(' '); }
    setAttribute(k,v) { this.attributes[k] = String(v); }
    getAttribute(k) { return this.attributes[k] ?? null; }
    addEventListener(k,f) { this.events[k] = f; }
    focus() {}
    getBoundingClientRect() { return {left:20,top:40,right:400,bottom:690,width:380,height:650}; }
    querySelectorAll(s) {
      if (s === 'video') return video ? [video] : [];
      if (s.includes('.ytp-caption-segment')) return [cc];
      return [];
    }
    closest(s) {
      if (s.includes('.ad-showing') && this.ad) return reel;
      return s.includes('ytd-reel-video-renderer') ? reel : null;
    }
    matches(s) { return s.includes('[is-active]'); }
  }
  const reel = new Element('ytd-reel-video-renderer'), cc = new Element('span');
  const document = Object.assign(new Element('document'), {
    documentElement:new Element('html'), visibilityState:'visible', hasFocus:()=>true,
    getElementById:()=>null,
    createElement(tag) {
      if (tag !== 'canvas') return new Element(tag);
      return {
        getContext:()=>({drawImage(source) { draws.push({source, now}); },
          getImageData:video.pixels}),
        toDataURL() {
          if (video.cors) throw new DOMException('Tainted canvases may not be exported.', 'SecurityError');
          const jpeg = localFrame ? localFrame(draws.length - 1) : '/9j/' + btoa(video.currentSrc + '#' + (video.frame ?? now));
          draws.at(-1).jpeg = jpeg;
          return 'data:image/jpeg;base64,' + jpeg;
        }
      };
    }
  });
  function visit(id) {
    location.pathname = '/shorts/' + id;
    location.href = 'https://' + location.hostname + location.pathname;
    reel.setAttribute('video-id', id);
    cc.innerText = '';
    video = Object.assign(new Element('video'), {currentSrc:'blob:' + id, textTracks:[],
      readyState:4, videoWidth:1080, videoHeight:1920, paused:false, ended:false, currentTime:0,
      captureStream() {
        streams++;
        const track = {kind:'audio',readyState:'live',stop(){this.readyState='ended';}};
        return {getTracks:()=>[track],getAudioTracks:()=>[track]};
      }});
  }
  const runtime = {sendMessage(message) {
    messages.push(structuredClone(message));
    if (transport) return transport(message);
    if (message.type === 'health' && message.catalog === 'cmu' && cinemaReady)
      return Promise.resolve({status:'ok', movie_pictures:true, corpus_mode:'cmu', movie_count:42207, reference_movies:26,
        local_clip:true, audio:true});
    if (message.type === 'health') return Promise.resolve({status:'ok',audio:true,local_clip:true});
    if (message.type === 'transcribe') return Promise.resolve({text:'Речь'});
    if (message.type === 'preview') return new Promise(resolve => photos.push(resolve));
    return new Promise(resolve => pending.push(resolve));
  }};
  const env = {document, location, chrome:{runtime}, innerWidth:1200, innerHeight:800,
    Date:class extends Date {static now(){return now;}},
    addEventListener:(name,fn)=>page[name]=fn,
    setInterval:(fn,delay)=>schedule(fn,delay,true), setTimeout:schedule,
    clearInterval:id=>timers.delete(id), clearTimeout:id=>timers.delete(id),
    getComputedStyle:()=>({display:'block',visibility:'visible',opacity:'1'}),
    MediaStream:class {}, MediaRecorder:class {
      static isTypeSupported(){return true;}
      start(){this.state='recording'; recordings.push(this);}
      stop(){this.state='inactive'; this.onstop?.();}
    }, Blob, DOMException, btoa, URL, console};
  env.window = env.top = env;
  visit('first');
  runInNewContext(script,env,{filename});
  const panel = document.documentElement.children.find(el=>el.id==='shortstamer-panel');
  function control(name, root = panel) {
    if (root.className === 'st-' + name) return root;
    for (const child of root.children) {
      const found = control(name,child);
      if (found) return found;
    }
  }
  assert.ok(control('auto'), 'auto capture control');
  async function click(name='auto', isTrusted=true) {
    control(name).events.click({isTrusted});
    await flush();
  }
  async function reply(title, resolve=pending.shift(), fields={}, others=[]) {
    assert.ok(resolve,'pending search');
    resolve({hits:[{title,year:2001,text:'Сюжет',target_id:'tt1234567',target_scope:'movie',via:['clip'],...fields},...others],
      ranking:'clip',local_visual:{frames:1},search_ms:8,corpus_mode:'pilot'});
    await flush();
  }
  function resize(width,height) {
    env.innerWidth = width;
    env.innerHeight = height;
    page.resize?.();
  }
  return {advance, click, reply, control, resize, visit, draws, photos, panel, recordings, messages, pending, page,
    document, location, cc, get video(){return video;}, removeVideo(){video=null;},
    get streams(){return streams;}, get searches(){return messages.filter(m=>m.type==='search');},
    pressed:name=>control(name).getAttribute('aria-pressed'),
    intervals:ms=>[...timers.values()].filter(t=>t.repeat===ms).length};
}

module.exports = {tab, flush};
