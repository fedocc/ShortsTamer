const {readFileSync}=require('node:fs');
const {runInNewContext}=require('node:vm');
const assert=require('node:assert/strict');
const script='extension-yandex/background.js';
let listener;
const runtime = {id:'test', getURL:x=>'chrome-extension://test/'+x,onMessage:{addListener:fn=>listener=fn}};
const requests=[];
const thumbURL='http://127.0.0.1:7340/thumb/';
const jpeg=Buffer.from([0xff,0xd8,0xff,0xe0,0x00,0x02,0xff,0xd9]);
const image=(bytes=jpeg,headers={})=>new Response(bytes,{headers:{'Content-Type':'image/jpeg',...headers}});
let thumbnail=()=>image();
const fetch=async (url,options)=>{
  requests.push([url,options]);
  if(url.startsWith(thumbURL))return thumbnail();
  return {ok:true,json:async()=>url.endsWith('transcribe')?{text:'abc'}:{hits:[]}};
};
runInNewContext(readFileSync(script,'utf8'),{chrome:{runtime},fetch,AbortSignal,atob,btoa});
const sender={url:'https://www.youtube.com/shorts/mock',tab:{id:123},frameId:0,id:'test'};
const send=(msg,from=sender)=>new Promise(resolve=>{if(!listener(msg,from,resolve)) resolve(false);});
const audio={type:'transcribe', videoKey:'youtube:123456',localConsent:true,audio:btoa('\x1a\x45\xdf\xa3xxxx')};
const q={type:'search',videoKey:'youtube:123456',text:'',source:'video',localConsent:true,localFrames:['/9j/AAAA']};
const preview=targetId=>({type:'preview',targetId,videoKey:'youtube:short_id'});
const dataUrl=bytes=>'data:image/jpeg;base64,'+bytes.toString('base64');
(async()=>{
 for (const msg of [q,audio]) {
  for (const from of [{...sender,frameId:3},{...sender,url:'https://other.invalid/'},{...sender,url:runtime.getURL('popup.html')}])assert.equal(await send(msg,from),false);
  assert.equal(await send({...msg,localConsent:false}),false);
  assert.equal(await send({...msg,videoKey:''}),false);
 }
 assert.equal(await send({...audio,audio:'AQAA'}),false);
 assert.equal(await send({...q,localFrames:['/9j/'+'A'.repeat(300000)]}),false);
 assert.equal(await send({...q,localFrames:Array(4).fill('/9j/')}),false);
 assert.equal(requests.length,0);
 assert.equal((await send(audio)).text,'abc');
 assert.equal(requests[0][0],'http://127.0.0.1:7340/transcribe');
 assert.equal(requests[0][1].headers['Content-Type'],'audio/webm');
 assert.equal(requests[0][1].headers['X-ShortsTamer'],'1');
 assert.equal(Buffer.from(requests[0][1].body).toString('base64'),audio.audio);
 assert.equal((await send(q)).hits.length,0);
 const payload=JSON.parse(requests[1][1].body);
 assert.equal(requests[1][0],'http://127.0.0.1:7340/search');
 assert.deepEqual(payload,{localConsent:true,localFrames:q.localFrames,source:'video',text:''});
 assert.equal(requests[1][1].redirect,'error');
 assert.equal(requests[1][1].credentials,'omit');
 assert.equal(requests[1][1].cache,'no-store');
 console.log('PASS worker: reject missing consent, bad origin, oversize, wrong media. Audio body and image-only JSON valid.');

 const request=preview('tt1234567');
 for(const from of [{...sender,id:'wrong'}, {...sender,frameId:2}, {...sender,tab:null},
   {...sender,url:'https://youtube.com.other.invalid/'}, {...sender,url:runtime.getURL('popup.html')}]) {
   assert.equal(await send(request,from),false);
 }
 for(const videoKey of ['',null,'youtube:../watch','https://youtube.com/shorts/mock']) {
   assert.equal(await send({...request,videoKey}),false);
 }
 for(const id of [null,undefined,['tt1234567'],1234567,'tt123456','tt1234567890123','tt1234567\n',
   'ruwiki-train:','ruwiki-train:123456789','episode-group:tt0386676:other','episode-group:tt1234567:classy-christmas',
   'http://127.0.0.1:7340/health','https://other.invalid/image.jpg','../tt1234567','tt1234567?x=1',
   'tt1234567.jpg','tt1234567%2Fimg','ruwiki-train%3A1']) {
   assert.equal((await send(preview(id))).error,true,String(id));
 }
 assert.equal(requests.length,2,'invalid previews never reach fetch');
 // Sender URLs can still point to the original YouTube page after SPA navigation.
 const spa={...sender,url:'https://www.youtube.com/watch?v=old'};
 const pair=await Promise.all([send(request,spa),send({...request,videoKey:'youtube:other'})]);
 assert.equal(requests.length,3,'concurrent readers share one request');
 for(const result of pair)assert.equal(result.dataUrl,dataUrl(jpeg));
 const [url,options]=requests[2];
 assert.equal(url,thumbURL+'tt1234567.jpg');
 assert.equal(options.method,'GET');
 assert.equal(options.redirect,'error');
 assert.equal(options.credentials,'omit');
 assert.equal(options.referrerPolicy,'no-referrer');
 assert.equal(options.cache,'no-store');
 assert.ok(options.signal instanceof AbortSignal);
 assert.equal(options.body,undefined);
 assert.equal(JSON.stringify(options).includes('short_id'),false);
 assert.equal((await send(request)).dataUrl,dataUrl(jpeg));
 assert.equal(requests.length,3,'cached across tabs and repeated predictions');
 for(const id of ['tt123456789012','ruwiki-train:1','ruwiki-train:12345678','episode-group:tt0386676:classy-christmas']) {
   assert.equal((await send(preview(id))).dataUrl,dataUrl(jpeg));
   assert.equal(requests.at(-1)[0],thumbURL+id+'.jpg');
 }
 console.log('PASS previews: exact ID allowlist, authorized SPA sender, local GET only, no video key, request coalescing.');

 const gallery=preview('tt9376821');
 const beforeGallery=requests.length;
 for (const number of [null,0,-1,2.1,4,NaN,'2',true,{},'../3']) {
   assert.equal((await send({...gallery,number})).error,true);
 }
 assert.equal((await send({...preview('ruwiki-train:9'),number:2})).error,true);
 assert.equal(await send({...gallery,number:2},{...sender,frameId:2}),false);
 assert.equal(requests.length,beforeGallery,'invalid photo request rejected before HTTP');
 thumbnail=()=>image(jpeg,{'X-ShortsTamer-Photos':'3'});
 const slots=await Promise.all([1,2,2,3,1].map(number=>send({...gallery,number})));
 for (const slot of slots) assert.equal(slot.count,3);
 assert.deepEqual(requests.slice(beforeGallery).map(r=>r[0]),['.jpg','/2.jpg','/3.jpg'].map(s=>thumbURL+gallery.targetId+s));
 assert.equal((await send(gallery)).dataUrl,dataUrl(jpeg));
 assert.equal((await send({...gallery,number:2})).count,3);
 assert.equal(requests.length,beforeGallery+3,'image slots cached independently');
 const incomplete=preview('tt9376822');
 for (const header of [undefined,'2','03','4','broken']) {
   thumbnail=()=>image(jpeg,header?{'X-ShortsTamer-Photos':header}:{});
   assert.equal((await send({...incomplete,number:3})).error,true);
 }
 assert.equal((await send(incomplete)).count,undefined);
 thumbnail=()=>image(jpeg,{'X-ShortsTamer-Photos':'2'});
 assert.equal((await send(preview('ruwiki-train:331'))).count,undefined);
 assert.equal((await send({...incomplete,number:2})).count,2);
 console.log('PASS gallery: strict per-ID slots, header checks, requests coalesced and cached by position.');

 const maxBytes=256*1024;
 const full=Buffer.concat([jpeg.subarray(0,3),Buffer.alloc(maxBytes-5),jpeg.subarray(-2)]);
 const retry=preview('tt2222222');
 for(const invalid of [
   ()=>new Response(jpeg,{status:404,headers:{'Content-Type':'image/jpeg'}}),
   ()=>image(jpeg,{'Content-Type':'image/jpegx'}),
   ()=>image(Buffer.from('not a JPEG')),
   ()=>image(jpeg.subarray(0,-2)),
   ()=>image(jpeg,{'Content-Length':String(maxBytes+1)}),
   ()=>image(jpeg,{'Content-Length':'2'}),
   ()=>image(Buffer.concat([full.subarray(0,-2),Buffer.of(0),full.subarray(-2)])),
   ()=>{throw new DOMException('timed out','TimeoutError');}
 ]) {
   thumbnail=invalid;
   const before=requests.length;
   const results=await Promise.all([send(retry),send(retry)]);
   for(const result of results)assert.equal(result.error,true);
   assert.equal(requests.length,before+1,'failed requests coalesce but are not cached');
 }
 let cancelled=false;
 thumbnail=()=>image(new ReadableStream({
   start(controller){
     controller.enqueue(full);
     controller.enqueue(Buffer.of(0));
     controller.enqueue(Buffer.of(1));
     controller.close();
   },
   cancel(){cancelled=true;}
 }));
 assert.equal((await send(retry)).error,true);
 assert.equal(cancelled,true,'cancel oversized streaming response before reading further');
 thumbnail=()=>image(full,{'Content-Length':String(maxBytes),'Content-Type':'image/jpeg; charset=binary'});
 assert.equal((await send(retry)).dataUrl===dataUrl(full),true,'256 KiB accepted, exact bytes preserved');
 console.log('PASS previews: MIME and JPEG markers, declared and streamed limits, timeouts and retry after errors.');

 thumbnail=()=>image();
 const ids=Array.from({length:31},(_,i)=>preview('tt'+(3000000+i)));
 for(const msg of ids.slice(0,30))await send(msg);
 const before=requests.length;
 await send(ids[0]);
 assert.equal(requests.length,before,'30 recent results fit');
 await send(ids[30]);
 await send(ids[0]);
 assert.equal(requests.length,before+1,'a recent hit survives eviction');
 await send(ids[1]);
 assert.equal(requests.length,before+2,'least recently used entry evicted');
 console.log('PASS previews: at most 30 successful thumbnails kept in memory.');
})().catch(err=>{console.error(err); process.exitCode = 1;});
