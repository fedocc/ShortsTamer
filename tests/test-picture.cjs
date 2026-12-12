'use strict';
// Exercise the same handlers as /lab#image without touching the actual clipboard or network.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const events = {}, posted = [], crops = [];
class Element {
  constructor(tag) {
    Object.assign(this, {tag,value:'', children:[], style:{}, classList:{add(){},remove(){}}});
  }
  addEventListener() {}
  remove() {this.removed=true;}
  append(...children) {this.children.push(...children);}
  replaceChildren(...children) {this.children = children;}
  get childElementCount() {return this.children.length;}
  getBoundingClientRect() {return {left:0, top:0, width:400, height:200};}
  querySelectorAll() {return [];}
  getContext() {return {drawImage:(_image,...params) => crops.push(params)};}
  toDataURL() {return 'data:image/jpeg;base64,/9j/';}
  async decode() {}
  pause() {}
  load() {}
  removeAttribute() {}
  setPointerCapture() {}
  setAttribute() {}
}
const html = fs.readFileSync('src/web/lab.html','utf8');
const elements = Object.fromEntries([...html.matchAll(/ id="(\w+)"/g)].map(m=>[m[1],new Element()]));
const image = elements.picture;
Object.assign(image,{naturalWidth:1600,naturalHeight:800,clientWidth:400,clientHeight:200});
elements.state.parentElement = new Element();
const document = {
  getElementById: id => elements[id],
  addEventListener: (name, fn) => events[name] = fn,
  querySelectorAll: () => [], createElement: tag => new Element(tag)
};
const location = {hash:'#image'};
const picture = new Blob(['fixture'], {type:'image/png'});
const ready = () => new Promise(resolve=>setImmediate(resolve));
const env = {document, location, URL, AbortController, AbortSignal, performance,
  setTimeout, clearTimeout, innerHeight:800,
  navigator:{platform:'MacIntel',clipboard:{read:async()=>[{types:['image/png'],getType:async()=>picture}]}},
  history:{replaceState:(_s,_title,hash)=>location.hash=hash},
  addEventListener: (name,fn) => events[name] = fn,
  fetch: async (url, opts) => {
    if(url==='/health') return {ok:true,json:async()=>({status:'ok',local_clip:true,audio:true,documents:100})};
    assert.equal(url,'/search');
    posted.push(JSON.parse(opts.body));
    return {ok:true,json:async()=>({hits:[{title:'Movie',via:['clip']}],local_visual:{frames:1}})};
  }};
env.window=env;
const paste = (files, expectImage) => {
  let intercepted=false;
  events.paste({clipboardData:{files},preventDefault:()=>intercepted=true});
  assert.equal(intercepted,expectImage);
};
const submit = async () => {elements.search.onsubmit({preventDefault(){}});await ready();};
(async()=>{
  vm.runInNewContext(fs.readFileSync('src/web/lab.js','utf8'),env,{filename:'lab.js'});
  await ready();
  assert.equal(elements.send.disabled,true);
  paste([],false);
  paste([picture],true);
  assert.equal(elements.switches.hidden,true);
  assert.equal(elements.send.disabled,false);
  assert.equal(posted.length,0);
  const event=(x,y)=>({button:0,pointerId:1,clientX:x,clientY:y,preventDefault(){}});
  elements.still.onpointerdown(event(300,150));
  elements.still.onpointerup(event(100,50));
  assert.equal(elements.uncrop.hidden,false);
  await submit();
  assert.deepEqual(crops[0],[400,200,800,400,0,0,640,320]);
  assert.deepEqual(posted,[{text:'',source:'manual',localFrames:['/9j/'],localConsent:true}]);
  assert.match(elements.status.textContent,/Точного совпадения нет/);
  elements.uncrop.onclick();
  elements.query.value='деталь';
  await submit();
  assert.deepEqual(crops[1],[0,0,1600,800,0,0,640,320]);
  assert.equal(posted[1].text,'деталь');
  elements.remove.onclick();
  assert.equal(elements.send.disabled,true);
  location.hash='#video';events.hashchange();
  assert.equal(elements.query.value,'');
  assert.equal(elements.switches.hidden,false);
  elements.vision.checked=false;
  paste([picture],true);
  assert.equal(location.hash,'#image');
  assert.equal(elements.send.disabled,false);
  await elements.paste.onclick();
  assert.equal(posted.length,2);
  assert.equal(elements.name.textContent,'Картинка из буфера');
  await submit();
  assert.deepEqual(posted[2],posted[0]);
  assert.equal(elements.uncrop.hidden,true);
  elements.remove.onclick();
  console.log('PASS image paste, opt-in, crop, reset, no speech, hint, mode changes, weak result.');

  const page = Object.fromEntries([...fs.readFileSync('src/web/index.html','utf8').matchAll(/ id="(\w+)"/g)]
    .map(m=>[m[1],new Element()]));
  page.state.parentElement = new Element();
  const app = {document:{...document,getElementById:id=>page[id]},
    fetch:async()=>({ok:true,json:async()=>({release_id:'test',documents:3,samples:[]})})};
  vm.runInNewContext(fs.readFileSync('src/web/app.js','utf8'),app,{filename:'app.js'});
  await ready();
  const sample = {title:'Название',text:'Зелёный огурец',thumbnail:true,target_id:'tt1234567'};
  const art = card=>card.children.find(c=>c.tag==='img');
  for (const render of [env.showHit,app.card]) {
    for (const id of ['tt1234567','ruwiki-train:12345','episode-group:tt0386676:classy-christmas']) {
      const img = art(render({...sample,target_id:id},0,'огурец'));
      assert.equal(img.src,'/thumb/'+id+'.jpg');
      assert.match(img.alt,/Название/);
    }
    for (const id of ['tt123','ruwiki-train:123456789','episode-group:tt0386676:other','../tt1234567',
      'https://other.invalid/img.jpg',['tt1234567']]) {
      assert.equal(art(render({...sample,target_id:id,preview:true},0,'огурец')),undefined);
    }
    assert.equal(art(render({...sample,thumbnail:false},0,'огурец')),undefined);
  }
  const still = art(env.showHit({...sample,preview:true},0));
  assert.equal(still.src,'/thumb/tt1234567.jpg');
  still.onerror();
  assert.equal(still.src,'/preview/tt1234567.jpg');
  still.onerror();
  assert.equal(still.removed,true);
  assert.equal(art(env.showHit({...sample,thumbnail:false,preview:true},0)).src,'/preview/tt1234567.jpg');
  const episode = {...sample, series_title:'Шерлок', series_imdb_id:'tt1475582', title:'Этюд в розовых тонах',
    season:1, episode:1, year:2010, via:['clip'], reference:true};
  const weak = env.showHit(episode,0);
  assert.equal(art(weak).alt,'Иллюстрация из каталога · Шерлок');
  assert.deepEqual(weak.children.at(-1).children.map(c=>c.textContent),['Шерлок','Серия не определена']);
  const noPhoto = env.showHit({...episode,thumbnail:false,reference:false},0);
  assert.deepEqual(noPhoto.children.at(-1).children.map(c=>c.textContent),['Шерлок','Серия не определена']);
  for (const fields of [{near_duplicate:true},{via:['clip','text']},{series_imdb_id:'tt123'}]) {
    const [title,meta,details] = env.showHit({...episode,...fields},0).children.at(-1).children;
    assert.equal(title.textContent,'Шерлок · Этюд в розовых тонах');
    assert.match(meta.textContent,/Сезон 1 · Серия 1/);
    assert.equal(details.children.at(-1).textContent,episode.text);
  }
  elements.query.value='подсказка';
  assert.match(env.showHit(episode,0).children.at(-1).children[1].textContent,/Серия 1/);
  elements.query.value='';
  console.log('PASS weak frame shows only the series, hints and near duplicates retain the episode.');
  const excerpt = app.card(sample,0,'зеленый').children.at(-1).children.find(c=>c.className==='excerpt');
  assert.equal(excerpt.children.find(c=>c.tag==='mark').textContent,'Зелёный');
  console.log('PASS local thumbnails for both pages, strict IDs, fallback on error, text highlighting.');
})().catch(err=>{console.error(err);process.exitCode=1;});
