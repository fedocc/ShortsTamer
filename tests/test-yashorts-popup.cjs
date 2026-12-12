'use strict';
const {test}=require('node:test');
const assert=require('node:assert/strict');
const {readFileSync}=require('node:fs');
const {runInNewContext}=require('node:vm');
const read=name=>readFileSync('extension-yandex/'+name,'utf8');
const version=JSON.parse(read('manifest.json')).version;
const mime='image/jpeg';
const jpeg=Buffer.from([255,216,255,224,1,2,255,217]);
const dataUrl='data:image/jpeg;base64,'+jpeg.toString('base64');
const sample='tt1234567';
const features={status:'ok',local_clip:true,visual:false,thumbnail_count:1000,photo_count:1122,
  gallery_count:89,series_scene_shows:42,movie_pair:true,server_version:version,documents:5234,
  image_samples:[{target_id:sample},{target_id:'tt1234568'}],instance:'one'};

function worker() {
  let listen;
  const runtime={id:'test',getURL:path=>'chrome-extension://test/'+path,
    onMessage:{addListener:fn=>listen=fn}};
  const popup={url:runtime.getURL('popup.html'),id:'test'};
  const content={id:'test',url:'https://www.youtube.com/shorts/mock',tab:{id:123},frameId:0};
  const requests=[];
  const server={health:{...features},photo:()=>new Response(jpeg,{headers:{'Content-Type':mime}}),
    response:{local_visual:{frames:1},hits:[{target_id:sample,title:'Серия',series_title:'История'}]}};
  async function fetch(url,options){
    requests.push([url,options]);
    assert.ok(url.startsWith('http://127.0.0.1:7340/'));
    if(url.endsWith('/health'))return Response.json(server.health);
    if(url.endsWith('/search'))return Response.json(server.response);
    if(url.includes('/thumb/'))return server.photo();
    throw Error('Unexpected request');
  }
  runInNewContext(read('background.js'),{chrome:{runtime},fetch,AbortSignal,atob,btoa});
  const send=(message,sender=popup)=>new Promise(resolve=>{
    if(!listen(message,sender,resolve))resolve(false);
  });
  return {send,server,content,popup,requests};
}

test('only the popup can request an indexed local JPEG with no supplied bytes, URL, title or target',async()=>{
  const {send,popup,content,requests,server}=worker();
  const msg={type:'frame-demo',index:0};
  for(const sender of [content,{...popup,id:'unknown'},{...popup,url:popup.url+'?x'}])
    assert.equal(await send(msg,sender),false);
  for(const extra of [{index:'0'},{index:3},{index:-1},{index:1.2},{index:true},{index:null},{text:'target'},
    {targetId:sample},{url:'https://invalid.example/'},{localFrames:[dataUrl]},{videoKey:'youtube:12345'}])
    assert.equal(await send({...msg,...extra}),false);
  assert.equal(requests.length,0);
  const result=await send(msg);
  assert.equal(result.matched,true);
  assert.equal(result.label,'История · Серия');
  assert.equal(result.dataUrl,dataUrl);
  assert.deepEqual(requests.map(([url])=>new URL(url).pathname),['/health','/thumb/'+sample+'.jpg','/search']);
  const [,options]=requests[2];
  assert.deepEqual(JSON.parse(options.body),{
    text:'',source:'video',localConsent:true,localFrames:[jpeg.toString('base64')]});
  for(const [,init] of requests){
    assert.equal(init.redirect,'error');
    assert.equal(init.credentials,'omit');
    assert.equal(init.cache,'no-store');
  }
  server.response.hits[0].target_id='tt0000012';
  assert.equal((await send(msg)).matched,false);
  server.response.hits=[];
  assert.equal((await send(msg)).label,'');
  delete server.response.local_visual;
  assert.equal((await send(msg)).error,true);
});

test('only load validated image samples and never post malformed images or oversize frames',async()=>{
  const {send,server,requests}=worker();
  const msg={type:'frame-demo',index:0};
  for(const data of [{local_clip:false},{image_samples:[]},{image_samples:[{target_id:sample+'/2'}]},
    {image_samples:[{target_id:'ruwiki-train:2'}]},{image_samples:[{target_id:'https://invalid.example/'}]}]){
    server.health={...features,...data};
    assert.equal((await send(msg)).error,true);
  }
  assert.ok(requests.every(([url])=>url.endsWith('/health')));
  server.health=features;
  for(const bytes of [Buffer.of(1,2,3),Buffer.concat([jpeg,Buffer.alloc(180*1024),jpeg])]){
    server.photo=()=>new Response(bytes,{headers:{'Content-Type':mime}});
    assert.equal((await send(msg)).error,true);
  }
  assert.ok(!requests.some(([url])=>url.endsWith('/search')));
});

test('a different server instance invalidates the cached single photo and all old pending reads',async()=>{
  const {send,server,content,requests}=worker();
  await send({type:'health'});
  const get=targetId=>send({type:'preview',targetId,videoKey:'youtube:mock'},content);
  assert.equal((await get(sample)).count,undefined);
  let resolve;
  server.photo=()=>new Promise(done=>{resolve=done;});
  const late=get('tt1111111');
  server.health.instance='two';
  await send({type:'health'});
  server.photo=()=>new Response(jpeg,{headers:{'Content-Type':mime,'X-ShortsTamer-Photos':'3'}});
  assert.equal((await get(sample)).count,3);
  assert.equal((await get('tt1111111')).count,3);
  resolve(new Response(jpeg,{headers:{'Content-Type':mime}}));
  await late;
  const before=requests.length;
  assert.equal((await get('tt1111111')).count,3);
  assert.equal(requests.length,before);
});

async function popup(status=features) {
  const nodes=Object.fromEntries([...read('popup.html').matchAll(/\bid="([^"]+)"/g)]
    .map(([,id])=>[id,{dataset:{},removeAttribute(attr){delete this[attr];}}]));
  const messages=[];
  const data={status,reply:{matched:true,dataUrl,label:'Пример'}};
  const runtime={getManifest:()=>({version}),sendMessage:async msg=>{
    messages.push({...msg});
    return msg.type==='health'?data.status:data.reply;
  }};
  const document={getElementById:id=>nodes[id]};
  runInNewContext(read('popup.js'),{chrome:{runtime},document});
  await new Promise(resolve=>setImmediate(resolve));
  const click=(id,isTrusted=true)=>nodes[id].onclick({isTrusted});
  return {nodes,messages,data,click};
}

test('opening the popup checks local CLIP only, then trusted clicks cycle public references',async()=>{
  const {nodes,messages,click}=await popup();
  assert.deepEqual(messages,[{type:'health'}]);
  assert.match(nodes.status.textContent,/доступен/);
  assert.equal(nodes.version.textContent,'v'+version);
  assert.equal(nodes.notice.hidden,true);
  assert.equal(nodes.guide.hidden,false);
  assert.equal(nodes['photo-link'].hidden,false);
  assert.equal(nodes['local-link'].hidden,false);
  assert.equal(nodes.demo.hidden,false);
  assert.equal(nodes.demo.disabled,false);
  await click('demo',false);
  assert.equal(messages.length,1);
  await click('demo');
  assert.equal(nodes.photo.src,dataUrl);
  assert.match(nodes.outcome.textContent,/узнан/);
  await click('demo');await click('demo');
  assert.deepEqual(messages.slice(1).map(m=>m.index),[0,1,0]);
  await click('refresh');
  assert.equal(nodes.photo.src,undefined);
  assert.equal(nodes.report.hidden,true);
});

test('an older running server still permits frame search and explains the missing gallery',async()=>{
  const {nodes,click,data}=await popup({...features,gallery_count:undefined,server_version:undefined,
    movie_pair:undefined,photo_count:undefined});
  assert.match(nodes.notice.textContent,/одному фото/);
  assert.match(nodes.status.textContent,/доступен/);
  assert.match(nodes.features.textContent,/Карточки/);
  assert.equal(nodes.demo.hidden,false);
  data.status={...features,local_clip:false,visual:true};
  await click('refresh');
  assert.match(nodes.status.textContent,/отключён/);
  assert.equal(nodes.demo.hidden,true);
  assert.equal(nodes.guide.hidden,true);
  assert.equal(nodes['photo-link'].hidden,true);
  assert.equal(nodes['local-link'].hidden,false);
  assert.equal(nodes['text-test'].disabled,false);
  data.status={error:true};await click('refresh');
  assert.match(nodes.status.textContent,/Нет связи/);
  assert.equal(nodes.guide.hidden,true);
  assert.equal(nodes['local-link'].hidden,true);
  assert.equal(nodes['photo-link'].hidden,true);
  assert.equal(nodes.links.hidden,true);
  assert.equal(nodes.features.hidden,true);
  assert.equal(nodes['text-test'].disabled,true);
  assert.equal(nodes.refresh.disabled,false);
  data.status={...features,image_samples:[],thumbnail_count:0,photo_count:0,gallery_count:0};
  await click('refresh');
  assert.match(nodes.notice.textContent,/не подключён/);
  assert.equal(nodes.links.hidden,false);
  assert.equal(nodes.guide.hidden,false);
  assert.equal(nodes.demo.hidden,true);
});

test('an unexpected answer, failed demo or text request never masquerades as a lost connection',async()=>{
  const {nodes,data,click,messages}=await popup();
  data.reply={matched:false,dataUrl,label:'Другое название'};
  await click('demo');
  assert.match(nodes.outcome.textContent,/отличается/);
  data.reply={matched:true,dataUrl:'https://invalid.example/',label:'Wrong'};
  await click('demo');
  assert.equal(nodes.photo.src,undefined);
  assert.equal(nodes.match.hidden,true);
  assert.match(nodes.outcome.textContent,/Не удалось/);
  data.reply={error:true};
  await click('text-test');
  assert.match(nodes.answer.textContent,/Не удалось/);
  assert.equal(messages.at(-1).type,'search');
  assert.equal(messages.at(-1).localFrames,undefined);
  assert.equal(nodes.connection.dataset.state,'ready');
  data.reply={hits:[{title:'Огурец'}]};
  await click('text-test');
  assert.match(nodes.answer.textContent,/Огурец/);
});
