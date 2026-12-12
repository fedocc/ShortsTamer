'use strict';
// In-memory content script test. No browser, HTTP, timers or real videos.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const file = process.argv[2] || 'extension-yandex/content.js';
const messages = [], pending = [], ticks = [];
let now = 100000;
class Element {
  constructor(tag, text = '') {
    Object.assign(this, {tagName:tag.toUpperCase(), textContent:text, innerText:text,
      hidden:false, style:{}, dataset:{}, children:[], events:{}, attributes:{}});
  }
  append(...items) { for (const x of items) { x.parentElement = this; this.children.push(x); } }
  replaceChildren(...items) { this.children = []; this.append(...items); }
  get text() { return [this.textContent, ...this.children.filter(x => !x.hidden).map(x => x.text)].join(' '); }
  setAttribute(k,v) { this.attributes[k] = v; }
  getAttribute(k) { return this.attributes[k] ?? null; }
  addEventListener(k,f) { this.events[k] = f; }
  getBoundingClientRect() { return {left:20,top:40,right:400,bottom:690,width:380,height:650}; }
  querySelectorAll(s) {
    if (s === 'video') return [video];
    if (s.includes('.ytp-caption-segment')) return [cc];
    return [];
  }
  querySelector(s) { return this.querySelectorAll(s)[0] || null; }
  closest(s) { return s.includes('ytd-reel-video-renderer') ? reel : null; }
  matches(s) { return s.includes('[is-active]'); }
}
const reel = new Element('ytd-reel-video-renderer'), cc = new Element('span');
const document = Object.assign(new Element('document'), {documentElement:new Element('html'),
  body:new Element('body'), visibilityState:'visible', getElementById:()=>null, createElement:t=>new Element(t)});
const location = {hostname:'www.youtube.com'};
let video;
function visit(id, text) {
  location.pathname = '/shorts/' + id;
  location.href = 'https://' + location.hostname + location.pathname;
  reel.setAttribute('video-id', id);
  video = Object.assign(new Element('video'), {currentSrc:'blob:' + id, textTracks:[], paused:false, ended:false});
  reel.replaceChildren(video,cc);
  cc.textContent = cc.innerText = text;
}
const runtime = {onMessage:{addListener(){}}, sendMessage(msg) {
  messages.push(msg);
  return msg.type === 'search' ? new Promise(resolve => pending.push(resolve)) :
    Promise.resolve({ok:true,status:'ok',ranking:'hybrid',corpus_mode:'pilot',visual:false});
}};
const env = {document, location, chrome:{runtime}, innerWidth:1200, innerHeight:800,
  addEventListener(){}, setInterval:f=>ticks.push(f), Date:class extends Date {static now(){return now;}},
  getComputedStyle:()=>({display:'block',visibility:'visible',opacity:'1'}), console, URL};
env.window = env.top = env;
async function step(ms=0) {
  now += ms;
  for (const tick of ticks) tick();
  await new Promise(setImmediate);
}
const response = title => ({hits:[{title,year:2001,text:'Сюжет',target_id:'tt1234567',target_scope:'movie'}],
  match:null,ranking:'hybrid',search_ms:8,corpus_mode:'pilot',visual:{available:false}});
const timeouts = new Map(), stops = [], records = [];
let n = 0, captureError = false, sampleError = false, reads = 0, streams = 0;
env.setTimeout = (fn, delay) => {const id = ++n; timeouts.set(id,{fn,at:now+delay}); return id;};
env.clearTimeout = id => timeouts.delete(id);
env.Blob = Blob;
env.btoa = btoa;
env.MediaStream = class {constructor(tracks){this.tracks=tracks;}};
env.MediaRecorder = class {
  static isTypeSupported(){return true;}
  constructor(stream) {
    assert.equal(stream.tracks.length,1);
    assert.equal(stream.tracks[0].kind,'audio');
    this.state='inactive';
  }
  start(){this.state='recording'; records.push(this);}
  stop(){
    this.state='inactive';
    this.ondataavailable?.({data:new Blob([new Uint8Array([0x1a,0x45,0xdf,0xa3,1])])});
    this.onstop?.();
  }
};
const page = {};
env.addEventListener = (name, f)=>page[name]=f;
const original=document.createElement;
document.createElement = t=> {
  if (t !== 'canvas') return original(t);
  return {
    getContext(){return {drawImage(source) { assert.equal(source,video); reads++; } };},
    toDataURL(){ if(sampleError) throw Error('CORS'); return 'data:image/jpeg;base64,/9j/'+btoa(String(now));}
  };
};
function clip(id,text='') {
  visit(id,text);
  Object.assign(video,{videoWidth:1080,videoHeight:1920,readyState:4,currentTime:0,
    captureStream(){
      streams++;
      if(captureError)throw Error('no access');
      const tracks=['video','audio'].map(kind=>({kind,readyState:'live',stop(){stops.push(id+':'+kind);}}));
      return {getTracks:()=>tracks,getAudioTracks:()=>[tracks[1]]};
    }});
}
const asr = [];
runtime.sendMessage = msg=>{
  messages.push(msg);
  if (msg.type==='health')return Promise.resolve({status:'ok',audio:true,local_clip:true});
  if (msg.type==='transcribe')return new Promise(resolve=>asr.push(resolve));
  return new Promise(resolve=>pending.push(resolve));
};
async function tick(ms) {
  await step(ms);
  for (const [id,t] of timeouts)if (t.at<=now) {timeouts.delete(id); t.fn();}
  await new Promise(setImmediate);
}
(async()=>{
  clip('aaaaa123456');
  vm.runInNewContext(fs.readFileSync(file,'utf8'),env,{filename:file});
  const panel = document.documentElement.children.find(x=>x.id==='shortstamer-panel');
  const av=panel.children[0].children.find(el=>el.className==='st-av');
  await tick(850);
  assert.equal(messages.length,0);
  av.events.click({isTrusted:false});
  assert.equal(messages.length,0);
  av.events.click({isTrusted:true});
  await tick(0);
  assert.equal(records.length,1);
  await tick(2300);
  await tick(2200);
  await tick(1500);
  assert.equal(asr.length,1);
  assert.equal(records[0].state,'inactive');
  assert.equal(stops.length,2);
  assert.equal(messages.at(-1).localConsent,true);
  asr.shift()({text:'Реплика из видеоролика'});
  await tick(0);
  assert.equal(pending.length,1);
  assert.equal(messages.at(-1).text,'Реплика из видеоролика');
  assert.equal(messages.at(-1).localFrames.length,3);
  assert.equal(messages.at(-1).localConsent,true);
  pending.shift()({...response('Кино'),local_visual:{frames:3}});
  await tick(15000);
  assert.equal(records.length,1);
  assert.match(panel.text,/Кино/);
  clip('aaaaa123457'); await tick(0); await tick(900);
  assert.equal(records.length,2);
  clip('aaaaa123458'); await tick(0);
  assert.equal(records[1].state,'inactive');
  assert.equal(asr.length,0);
  assert.doesNotMatch(panel.text,/Кино/);
  await tick(900); await tick(6000);
  assert.equal(asr.length,1);
  clip('aaaaa123459');await tick(0);
  asr.shift()({text:'Устаревший текст'}); await tick(0);
  assert.equal(pending.length,0);
  await tick(900); document.visibilityState='hidden'; document.events.visibilitychange();
  assert.equal(records.at(-1).state,'inactive');
  assert.equal(asr.length,0);
  document.visibilityState='visible';
  captureError=sampleError=true;
  clip('aaaaa123460','Открылась дверь в дом');
  await tick(0); await tick(1200);
  assert.equal(pending.length,1);
  assert.equal(messages.at(-1).source,'caption');
  assert.ok(!messages.at(-1).localFrames);
  captureError=sampleError=false;
  clip('aaaaa123461'); await tick(0); await tick(900);
  assert.equal(records.at(-1).state,'recording');
  av.events.click({isTrusted:true});await tick(10000);
  assert.equal(records.at(-1).state,'inactive');
  assert.equal(asr.length,0);
  assert.equal(timeouts.size,0);
  assert.match(panel.text,/Включить кадры и речь/);
  console.log('PASS Trusted opt-in, 6s Opus + 3 frames, cleanup, no repeated submission, switch & late ASR, hidden tab, CORS fallback, stop.');

  pending.shift()(response('Старое описание'));
  const control = name => panel.children[0].children.find(el=>el.className===name);
  const frame = control('st-frame');
  const snapshot = () => frame.events.click({isTrusted:true});
  const imageURL = 'http://127.0.0.1:7340/lab#image';
  assert.equal(frame.textContent,'По кадру');
  assert.ok(fs.readFileSync('extension-yandex/popup.html','utf8').includes('href="'+imageURL+'"'));
  clip('bbbb123456','Здесь есть хорошо видимые субтитры');
  video.paused = true;
  await tick(0); await tick(900);
  const caption = pending.shift();
  const count = messages.length, audioCount = streams, initialReads = reads;
  frame.events.click({isTrusted:false});
  document.visibilityState = 'hidden';
  snapshot();
  document.visibilityState = 'visible';
  assert.equal(reads,initialReads);
  assert.equal(messages.length,count);
  snapshot();
  assert.equal(reads,initialReads+1);
  assert.equal(video.paused,true);
  assert.deepEqual(JSON.parse(JSON.stringify(messages.at(-1))),{
    type:'search', videoKey:'youtube:bbbb123456', text:'', source:'video',
    localConsent:true, localFrames:['/9j/'+btoa(String(now))]
  });
  const frameResult = title => ({...response(title),ranking:'clip',local_visual:{frames:1}});
  pending.shift()(frameResult('Найдено по картинке'));
  await tick(5000);
  caption(response('Поздний ответ по субтитрам'));
  cc.innerText = 'Теперь в ролике уже другая реплика';
  video.paused = false;
  await tick(5000);
  assert.match(panel.text,/Найдено по картинке/);
  assert.match(panel.text,/По описанию сцены/);
  assert.match(panel.text,/Точного совпадения нет/);
  assert.doesNotMatch(panel.text,/Поздний ответ|другая реплика/);
  assert.equal(messages.length,count+1);
  assert.equal(streams,audioCount);
  assert.equal(reads,initialReads+1);

  snapshot(); await tick(1000); snapshot();
  const older = pending.shift(), newer = pending.shift();
  const hit = frameResult('Новый кадр');
  Object.assign(hit.hits[0],{via:['clip'],reference:true,near_duplicate:true});
  newer(hit); await tick(0);
  older(frameResult('Предыдущий кадр')); await tick(0);
  assert.match(panel.text,/Новый кадр/);
  assert.match(panel.text,/Очень похожая иллюстрация/);
  assert.doesNotMatch(panel.text,/Предыдущий кадр/);
  snapshot();
  video.currentSrc = 'blob:replaced';
  pending.shift()(frameResult('Чужой кадр')); await tick(0);
  assert.doesNotMatch(panel.text,/Чужой кадр|Новый кадр/);
  snapshot();
  clip('bbbb123457');
  pending.shift()(frameResult('Прошлый ролик')); await tick(0);
  assert.doesNotMatch(panel.text,/Прошлый ролик/);
  assert.equal(streams,audioCount);

  sampleError = true;
  const beforeError = messages.length;
  snapshot(); await tick(3000);
  assert.match(panel.text,/Не удалось прочитать кадр/);
  assert.equal(control('st-result').children[0].href,imageURL);
  sampleError = false;
  video.getBoundingClientRect = ()=>({left:-200,top:0,right:-100,bottom:400,width:100,height:400});
  snapshot();
  assert.match(panel.text,/Не вижу видео/);
  assert.equal(control('st-result').children[0].href,imageURL);
  assert.equal(messages.length,beforeError);
  assert.equal(streams,audioCount);
  delete video.getBoundingClientRect;
  snapshot();
  pending.shift()({error:true});
  await tick(2500);
  assert.match(panel.text,/Поиск по кадру недоступен/);
  assert.equal(messages.length,beforeError+1);
  cc.innerText = 'Вернулись к обычному поиску';
  control('st-resume').events.click({isTrusted:true});
  assert.equal(messages.at(-1).source,'caption');
  pending.shift()(response('Обычный поиск')); await tick(0);
  assert.match(panel.text,/Обычный поиск/);
  console.log('PASS One trusted snapshot, paused or playing, no audio/text, persistent result, superseded requests, CORS, missing video, server error and resume.');

  av.events.click({isTrusted:true}); await tick(0);
  assert.equal(records.at(-1).state,'recording');
  snapshot();
  assert.equal(records.at(-1).state,'inactive');
  assert.equal(messages.at(-1).localFrames.length,1);
  pending.shift()(frameResult('Один кадр')); await tick(8000);
  assert.match(panel.text,/Один кадр/);
  assert.equal(asr.length,0);
  assert.equal(streams,audioCount+1);
  clip('bbbb123458'); await tick(0); await tick(900);
  assert.equal(streams,audioCount+2);
  assert.equal(records.at(-1).state,'recording');
  av.events.click({isTrusted:true});
  console.log('PASS Snapshot cancels active AV, opt-in resumes on the next Short.');
})().catch(err=>{console.error(err); process.exitCode = 1;});
