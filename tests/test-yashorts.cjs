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
(async () => {
  const first = 'В старой башне спрятаны часы';
  const second = 'Рыбак поймал серебряную рыбку';
  visit('aaaaa123456',first);
  vm.runInNewContext(fs.readFileSync(file,'utf8'),env,{filename:file});
  const panel = document.documentElement.children.find(x=>x.id==='shortstamer-panel');
  assert.ok(panel && !panel.hidden,'visible panel on /shorts/<id>');
  await step(2800);
  assert.equal(pending.length,1,'first CC request');
  visit('bbbbb123456',second);
  document.events['yt-navigate-finish']?.();
  await step();
  await step(2800);
  assert.deepEqual(messages.filter(x=>x.type==='search').map(x=>[x.videoKey,x.text,x.source]),
    [['youtube:aaaaa123456',first,'caption'],['youtube:bbbbb123456',second,'caption']]);
  pending[1](response('Новый фильм'));
  await step();
  assert.match(panel.text,/Новый фильм/);
  pending[0](response('Устаревший ответ'));
  await step(3000);
  assert.match(panel.text,/Новый фильм/);
  assert.doesNotMatch(panel.text,/Устаревший ответ/);
  assert.equal(pending.length,2,'no repeats on unchanged captions');
  visit('ccccc123456','Увы');
  await step();
  assert.doesNotMatch(panel.text,/Новый фильм/);
  await step(3500);
  assert.equal(pending.length,2,'insufficient text');
  location.pathname = '/watch';
  await step();
  assert.equal(panel.hidden,true,'panel hidden outside Shorts');
  console.log('PASS',file,'visible CC → next Short → stale response ignored → result cleared → hidden on exit');
})().catch(err=>{console.error(err); process.exitCode = 1;});
