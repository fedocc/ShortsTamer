'use strict';
const {test} = require('node:test');
const assert = require('node:assert/strict');
const {tab, flush} = require('./shorts-tab.cjs');

test('one trusted opt-in, immediate JPEG, then one per second without captions or audio', async () => {
  const t = tab();
  assert.equal(t.pressed('auto'),'false');
  await t.click('auto',false);
  await t.advance(2400);
  assert.equal(t.draws.length,0);
  assert.equal(t.searches.length,0);
  t.cc.innerText = 'Реплика для проверки отключения субтитров';
  await t.click();
  assert.equal(t.pressed('auto'),'true');
  assert.equal(t.intervals(1000),1);
  assert.equal(t.draws.length,1);
  await t.reply('Первый кадр');
  assert.doesNotMatch(t.panel.text,/Первый кадр/);
  assert.match(t.panel.text,/Сравниваю кадры · 1/);
  await t.advance(999);
  assert.equal(t.draws.length,1);
  await t.advance(1);
  assert.match(t.panel.text,/Сравниваю кадры · 1/,'keep progress visible during inference');
  await t.reply('Следующий кадр');
  await t.advance(1000);
  assert.deepEqual(t.draws.map(d=>d.now),[102400,103400,104400]);
  assert.equal(t.searches.length,3);
  for (const [i,draw] of t.draws.entries()) {
    assert.equal(draw.source,t.video);
    assert.deepEqual(t.searches[i],{type:'search',videoKey:'youtube:first',text:'',source:'video',
      localFrames:[draw.jpeg],localConsent:true});
  }
  assert.equal(t.messages.some(m=>m.type==='transcribe'),false);
  assert.equal(t.streams,0);
});

test('slow search keeps only the newest waiting frame and stop discards queue and late reply', async () => {
  const t = tab();
  await t.advance(800);
  await t.click();
  await t.advance(3100);
  assert.equal(t.draws.length,4);
  assert.equal(t.searches.length,1);
  await t.reply('Первый ответ');
  assert.equal(t.searches.length,2);
  assert.deepEqual(t.searches.at(-1).localFrames,[t.draws.at(-1).jpeg]);
  await t.advance(1000);
  assert.equal(t.draws.length,5);
  assert.equal(t.searches.length,2);
  await t.click();
  assert.equal(t.pressed('auto'),'false');
  await t.reply('Ответ после остановки');
  assert.doesNotMatch(t.panel.text,/Ответ после остановки/);
  t.visit('next');
  await t.advance(3000);
  assert.equal(t.draws.length,5);
  assert.equal(t.searches.length,2);
});

test('new Short discards the old request and its queued frame, then continues capture', async () => {
  const t = tab();
  await t.advance(800);
  await t.click();
  const old = t.pending.shift();
  await t.advance(1050);
  t.document.events['yt-navigate-start']?.();
  t.visit('second');
  t.document.events['yt-navigate-finish']?.();
  await t.reply('Чужой результат',old);
  assert.doesNotMatch(t.panel.text,/Чужой результат/);
  for (let i=0; i<20 && t.searches.length<2; i++) await t.advance(100);
  assert.equal(t.pressed('auto'),'true');
  assert.equal(t.searches.length,2);
  assert.equal(t.searches.at(-1).videoKey,'youtube:second');
  assert.equal(t.draws.at(-1).source,t.video);
  await t.reply('Второй ролик');
  assert.doesNotMatch(t.panel.text,/Второй ролик/);
  assert.match(t.panel.text,/Сравниваю кадры · 1/);
  assert.doesNotMatch(t.panel.text,/Чужой результат/);
});

test('a replaced source and a late caption cannot overwrite the current frame', async () => {
  const t = tab();
  t.cc.innerText = 'Реплика перед началом автоматического поиска';
  await t.advance(900);
  assert.equal(t.searches.at(-1).source,'caption');
  const caption = t.pending.shift();
  await t.click();
  await t.reply('Результат по кадру');
  await t.reply('Запоздалая реплика',caption);
  assert.doesNotMatch(t.panel.text,/Результат по кадру/);
  assert.match(t.panel.text,/Сравниваю кадры · 1/);
  assert.doesNotMatch(t.panel.text,/Запоздалая реплика/);
  await t.advance(1000);
  t.video.currentSrc = 'blob:replacement';
  await t.reply('Устаревший источник');
  assert.doesNotMatch(t.panel.text,/Устаревший источник/);
});

for (const [reason, block] of [
  ['paused', t=>t.video.paused=true],
  ['blurred', t=>{t.document.hasFocus=()=>false; t.page.blur();}],
  ['hidden', t=>{t.document.visibilityState='hidden'; t.document.events.visibilitychange();}],
  ['player missing', t=>t.removeVideo()],
  ['source lost', t=>t.video.currentSrc=''],
  ['frame not decoded', t=>t.video.readyState=1],
  ['player off screen', t=>t.video.getBoundingClientRect=()=>({left:-400,right:-20,top:40,bottom:690,width:380,height:650})],
  ['ad playing', t=>t.video.ad=true],
  ['panel collapsed', t=>t.click('close')],
  ['page dismissed', t=>t.page.pagehide()],
  ['outside Shorts', t=>t.location.pathname='/watch']
]) {
  test('no capture while ' + reason, async () => {
    const t = tab();
    await t.advance(800);
    await t.click();
    await t.reply('Кадр');
    await block(t);
    await t.advance(3100);
    assert.equal(t.draws.length,1);
    assert.equal(t.searches.length,1);
    assert.equal(t.streams,0);
    if (['panel collapsed','page dismissed','outside Shorts'].includes(reason)) {
      if (reason==='panel collapsed') await t.click('toggle');
      if (reason==='page dismissed') t.page.pageshow();
      t.visit('again');
      await t.advance(2100);
      assert.equal(t.pressed('auto'),'false');
      assert.equal(t.draws.length,1);
    }
  });
}

test('CORS prevents frame delivery and repeated reads of the blocked video', async () => {
  const t = tab();
  await t.advance(800);
  t.video.cors = true;
  await t.click();
  await t.advance(3100);
  assert.equal(t.draws.length,1);
  assert.equal(t.searches.length,0);
  assert.equal(t.streams,0);
  t.visit('readable');
  await t.advance(1500);
  assert.equal(t.searches.length,1);
  assert.equal(t.searches[0].videoKey,'youtube:readable');
});

test('playback resumes without catch-up captures or a second interval', async () => {
  const t = tab();
  await t.click();
  assert.equal(t.draws.length,1,'ready video is captured immediately, even before the first poll');
  await t.reply('Начало');
  t.video.paused = true;
  await t.advance(3450);
  assert.equal(t.draws.length,1);
  t.video.paused = false;
  await t.advance(2300);
  assert.equal(t.intervals(1000),1);
  const resumed = t.draws.slice(1);
  assert.ok(resumed.length>=2);
  for (let i=1; i<resumed.length; i++) assert.equal(resumed[i].now-resumed[i-1].now,1000);
});

test('hiding the tab drops the queued frame and resumes with fresh pixels only', async () => {
  const t = tab();
  await t.advance(800);
  await t.click();
  await t.advance(1100);
  assert.equal(t.draws.length,2);
  t.document.visibilityState='hidden';
  t.document.events.visibilitychange();
  await t.reply('До скрытия');
  await t.advance(2000);
  assert.equal(t.searches.length,1);
  assert.equal(t.draws.length,2);
  t.document.visibilityState='visible';
  t.document.events.visibilitychange();
  await t.advance(1100);
  assert.equal(t.searches.length,2);
  assert.deepEqual(t.searches.at(-1).localFrames,[t.draws[2].jpeg]);
});

test('one-shot search pauses the live loop until explicit resume', async () => {
  const t = tab();
  await t.advance(800);
  await t.click();
  const previous = t.pending.shift();
  await t.advance(1100);
  t.video.paused = true;
  await t.click('frame');
  await t.reply('Разовый кадр');
  await t.reply('Устаревший автоматический ответ',previous);
  t.video.paused = false;
  await t.click('resume',false);
  await t.advance(3200);
  assert.equal(t.draws.length,3);
  assert.equal(t.searches.length,2);
  assert.match(t.panel.text,/Разовый кадр/);
  assert.doesNotMatch(t.panel.text,/Устаревший автоматический ответ/);
  await t.click('resume');
  await t.advance(1100);
  assert.equal(t.pressed('auto'),'true');
  assert.equal(t.searches.length,3);
  assert.equal(t.streams,0);
});

test('audio mode and frame loop are exclusive in both directions', async () => {
  const t = tab();
  await t.advance(800);
  await t.click('av');
  assert.equal(t.recordings.at(-1).state,'recording');
  await t.click();
  assert.equal(t.pressed('av'),'false');
  assert.equal(t.pressed('auto'),'true');
  assert.equal(t.recordings.at(-1).state,'inactive');
  await t.advance(1100);
  assert.equal(t.streams,1);
  assert.equal(t.searches.length,1);
  await t.click('av');
  assert.equal(t.pressed('auto'),'false');
  assert.equal(t.pressed('av'),'true');
  await t.reply('Ответ из прошлого режима');
  await t.advance(1200);
  assert.doesNotMatch(t.panel.text,/Ответ из прошлого режима/);
  assert.equal(t.searches.length,1);
  assert.equal(t.recordings.length,2);
  assert.equal(t.recordings.at(-1).state,'recording');
  await t.click('av');
});

const samplePhoto = 'data:image/jpeg;base64,/9j/AAAA/9k=';
async function sample(t, id, fields={}) {
  if (t.pending.length === 0) await t.advance(1000);
  await t.reply('Фильм ' + id, undefined, {target_id:'ruwiki-train:' + id, thumbnail:true, reference:true, ...fields});
}

async function withGallery(count=3, target_id='tt1234567') {
  const t=tab();
  await t.click();
  for(let n=0;n<3;n++) await sample(t,1,{target_id});
  t.photos.shift()({dataUrl:samplePhoto,count});
  await flush();
  return t;
}

test('compact mode keeps consent and stop visible and never changes the one-second clock',async()=>{
  const t=tab();t.resize(390,844);
  assert.ok(t.control('size').hidden);
  assert.match(t.panel.text,/Автопоиск · 1 кадр\/с.*Без звука и субтитров/);
  assert.ok(!t.control('frame').hidden&&!t.control('av').hidden);
  await t.click('size');
  assert.equal(t.draws.length,0);
  await t.click();
  assert.equal(t.control('body').dataset.view,'compact');
  assert.equal(t.control('size').getAttribute('aria-expanded'),'false');
  assert.equal(t.control('auto').getAttribute('aria-label'),'Стоп · Остановить автопоиск');
  assert.equal(t.control('auto').textContent,'Стоп');
  assert.ok(t.control('frame').hidden&&t.control('av').hidden&&t.control('manual').hidden);
  assert.equal(t.control('auto-info').hidden,false);
  assert.equal(t.control('auto').hidden,false);
  await t.click('size',false);
  assert.equal(t.control('body').dataset.view,'compact');
  await t.click('size');
  assert.equal(t.control('body').dataset.view,'full');
  assert.equal(t.control('size').getAttribute('aria-expanded'),'true');
  assert.ok(!t.control('frame').hidden&&!t.control('av').hidden&&!t.control('manual').hidden);
  await t.advance(2200);
  assert.deepEqual(t.draws.map(d=>d.now),[100000,101000,102000]);
  assert.equal(t.intervals(1000),1);
  await t.click('size');
  await t.click();
  assert.equal(t.intervals(1000),0);
  assert.ok(t.control('size').hidden&&!t.control('manual').hidden);
  assert.equal(t.control('auto').textContent,'Автопоиск · 1 кадр/с');
  assert.equal(t.streams,0);
});

test('zoom, resizing and navigation keep the stop and size controls in the same header',async()=>{
  const t=await withGallery(), header=t.control('heading');
  const controls=[t.control('auto'),t.control('size'),t.control('close')];
  assert.equal(t.control('body').children[0],header);
  const check=()=>{
    assert.deepEqual(header.children.slice(1),controls);
    assert.ok(controls.every(el=>!el.hidden));
    assert.equal(t.pressed('auto'),'true');
  };
  t.resize(568,320);
  await t.click('zoom');check();
  await t.click('size');check();
  t.visit('other');await t.advance(420);check();
  await t.click();
  assert.equal(t.intervals(1000),0);
  assert.ok(t.control('size').hidden);
});

test('viewport changes preserve the loaded photo, position and chosen layout until stopped',async()=>{
  const t=await withGallery();
  const view=()=>t.control('body').dataset.view;
  assert.equal(view(),'full');
  await t.click('next');
  t.photos.shift()({dataUrl:samplePhoto,count:3});
  await flush();
  const img=t.control('photo');
  for(const [w,h,mode] of [[640,480,'compact'],[1300,600,'compact'],[1280,720,'full'],[360,660,'compact']]){
    t.resize(w,h);
    assert.equal(view(),mode);
    assert.equal(t.control('photo'),img);
    assert.equal(t.control('page').textContent,'2/3');
    assert.match(t.control('position').text,/2 из 3/);
    assert.equal(t.photos.length,0);
  }
  await t.click('zoom');await t.click('size');await t.click('size');
  assert.equal(t.control('photo'),img);
  assert.equal(t.control('zoom').getAttribute('aria-expanded'),'true');
  t.resize(1440,920);
  assert.equal(view(),'compact');
  t.visit('other');await t.advance(420);
  assert.equal(view(),'compact');
  assert.ok(!t.control('photo'));
  await t.click('close');await t.click('toggle');
  assert.equal(t.pressed('auto'),'false');
  await t.click();
  assert.equal(view(),'full');
});

test('a size change keeps an open manual entry usable without losing draft text',async()=>{
  const t=tab();await t.click();
  const manual=t.control('manual'), field=manual.children[1].children[0];
  manual.open=true;
  field.value='подсказка';
  t.resize(400,600);
  assert.ok(!manual.hidden);
  await t.click('size');
  assert.ok(manual.hidden);
  await t.click('size');
  assert.ok(!manual.hidden&&manual.open);
  assert.equal(field.value,'подсказка');
  await t.click('frame');
  assert.ok(t.control('size').hidden);
  assert.ok(!t.control('resume').hidden);
  assert.equal(t.streams,0);
});

test('only user input browses the pinned gallery, preserving picture, zoom and focus across new predictions',async()=>{
  const t=await withGallery();
  const prev=t.control('prev'), first=t.control('photo'), zoom=t.control('zoom');
  assert.match(t.control('position').text,/1 из 3/);
  assert.equal(t.photos.length,0);
  await t.click('next',false);
  assert.equal(t.photos.length,0);
  await t.click('zoom');
  await t.click('next');
  await t.click('prev');
  assert.equal(t.photos.length,1);
  assert.equal(t.control('gallery').getAttribute('aria-busy'),'true');
  assert.equal(t.control('photo'),first);
  assert.deepEqual(t.messages.at(-1),{type:'preview',targetId:'tt1234567',videoKey:'youtube:first',number:2});
  const next=samplePhoto.replace('AAAA','BBBB');
  t.photos.shift()({dataUrl:next,count:3});
  await flush();
  for(let n=0;n<8;n++) await sample(t,2);
  assert.equal(t.control('title').text,'Фильм 1');
  assert.equal(t.control('gallery').getAttribute('aria-busy'),'false');
  assert.equal(t.control('photo').src,next);
  assert.match(t.control('position').text,/2 из 3/);
  assert.equal(t.control('zoom'),zoom);
  assert.equal(t.control('prev'),prev);
  assert.equal(zoom.getAttribute('aria-expanded'),'true');
  assert.equal(t.photos.length,0);
  first.events.error();
  assert.equal(t.control('photo').src,next);
});

test('gallery arrows wrap and ignore page events, shortcuts and modified keys',async()=>{
  const t=await withGallery();
  const keydown=t.control('art').events.keydown;
  for (const change of [{isTrusted:false},{ctrlKey:true},{metaKey:true},{shiftKey:true},{altKey:true},{key:'ArrowDown'}]) {
    keydown({isTrusted:true,key:'ArrowRight',...change});
  }
  assert.equal(t.photos.length,0);
  let blocked=0;
  for(const [key,n] of [['ArrowLeft',3],['ArrowRight',1]]) {
    keydown({isTrusted:true,key,preventDefault(){blocked++;},stopPropagation(){blocked++;}});
    assert.equal(t.messages.at(-1).number,n);
    t.photos.shift()({dataUrl:samplePhoto,count:3});
    await flush();
    assert.ok(t.control('position').text.includes(n+' из 3'));
  }
  assert.equal(blocked,4);
});

test('never replace a visible photo on a corrupt reply, a stale count or a different Short',async()=>{
  const t=await withGallery(2), first=t.control('photo');
  for(const reply of [{error:true},{count:3,dataUrl:samplePhoto},{count:2,dataUrl:'https://example.net/tracker'}]) {
    await t.click('next');
    t.photos.shift()(reply);
    await flush();
    assert.equal(t.control('photo'),first);
    assert.match(t.control('position').text,/Нет фото · 1 из 2/);
  }
  await t.click('prev');
  assert.equal(t.messages.at(-1).number,2);
  t.photos.shift()({count:2,dataUrl:samplePhoto});
  await flush();
  assert.match(t.control('position').text,/Фото · 2 из 2/);
  const oldZoom=t.control('zoom'), oldPhoto=t.control('photo');
  await t.click('next');
  const stale=t.photos.shift();
  t.visit('second');
  stale({count:2,dataUrl:samplePhoto});
  await flush();
  assert.equal(oldZoom.firstChild,oldPhoto);
  await t.advance(1000);
  assert.ok(!t.control('gallery'));
  assert.ok(!t.control('photo'));
});

test('legacy replies and single-image sources never reveal non-working gallery controls',async()=>{
  for(const count of [null,1,4,'2',-1]) {
    const t=await withGallery(count);
    assert.ok(!t.control('gallery'));
    assert.equal(t.control('photo').src,samplePhoto);
  }
  const t=await withGallery(2,'ruwiki-train:1');
  assert.ok(!t.control('gallery'));
  t.control('photo').events.error();
  assert.match(t.panel.text,/Фото недоступно/);
});

test('an uncertain episode uses only artwork of the matching series, an exact copy keeps its episode picture',async()=>{
  const show={title:'Ряд',target_id:'tt1234690',series_imdb_id:'tt1234690',tvmaze_show_id:123};
  for (const [art,exact,allow] of [[show,false,true],[{...show,target_id:'tt1234691'},false,false],
    [{...show,series_imdb_id:'tt1234691'},false,false],[{...show,title:'Чужое'},false,false],[show,true,false]]) {
    const t=tab();
    await t.click();
    for(let i=1;i<=3;i++) await sample(t,1,{target_scope:'episode',title:'Пролог',season:2,episode:3,
      series_imdb_id:show.target_id,series_title:show.title,series_art:art,target_id:'tt1234567',near_duplicate:exact});
    assert.equal(t.messages.at(-1).targetId,allow?show.target_id:'tt1234567');
    assert.equal(t.control('title').text,exact?'Ряд · Пролог':'Ряд');
    if (allow) assert.equal(t.control('source').href,'https://www.tvmaze.com/shows/123');
    if (exact) assert.match(t.panel.text,/Сезон 2 · Серия 3/);
    else assert.match(t.panel.text,/Серия не определена/);
  }
});

test('three leads in five pin one card, even through disagreement, errors or changing source', async () => {
  const t = tab();
  await t.click();
  for (const id of [1,2,1,3]) {
    await sample(t,id);
    assert.ok(!t.control('hit'));
    assert.equal(t.photos.length,0);
  }
  await sample(t,1);
  assert.equal(t.control('title').text,'Фильм 1');
  assert.deepEqual(t.messages.at(-1),{type:'preview',targetId:'ruwiki-train:1',videoKey:'youtube:first'});
  t.photos.shift()({dataUrl:samplePhoto});
  await flush();
  const img = t.control('photo');
  assert.equal(img.src,samplePhoto);
  assert.doesNotMatch(t.panel.text,/Фильм [23]|Сюжет/);
  await t.click('zoom');
  for (let n=0; n<12; n++) await sample(t,n+4);
  for (let n=0; n<6; n++) await sample(t,17);
  await t.advance(1000);
  t.pending.shift()({error:true});
  await flush();
  assert.equal(t.control('photo'),img);
  assert.equal(t.pressed('auto'),'true');
  assert.equal(t.control('zoom').getAttribute('aria-expanded'),'true');
  assert.equal(t.photos.length,0);
  assert.equal(t.searches.length,24);
  t.video.currentSrc = 'blob:replacement';
  await t.advance(1200);
  assert.equal(t.control('photo'),img);
  await t.click('retry',false);
  assert.equal(t.control('photo'),img);
  await t.click('retry');
  assert.ok(!t.control('hit'));
  await sample(t,1); // The in-flight response from before the reset.
  await sample(t,1);
  await sample(t,1);
  assert.ok(!t.control('hit'));
  for (let n=0;n<3;n++) await sample(t,22);
  assert.equal(t.control('title').text,'Фильм 22');
  assert.equal(t.intervals(1000),1);
});

test('ten different leaders never flicker, a new Short clears the card and rejects the old photo',async()=>{
  const t = tab();
  await t.click();
  for (let id=1; id<=10; id++) {
    await sample(t,id);
    assert.ok(!t.control('hit'));
  }
  assert.match(t.panel.text,/Пока нет устойчивой версии/);
  for (let n=0;n<3;n++) await sample(t,23);
  assert.equal(t.control('title').text,'Фильм 23');
  const stale=t.photos.shift();
  t.visit('second');
  await t.advance(1000);
  assert.ok(!t.control('hit'));
  for (let n=0;n<3;n++) await sample(t,42);
  stale({dataUrl:samplePhoto});
  await flush();
  assert.ok(!t.control('photo'));
  t.photos.shift()({dataUrl:'https://example.net/tracker'});
  await flush();
  assert.ok(!t.control('photo'));
  assert.match(t.panel.text,/Фото недоступно/);
  assert.equal(t.control('title').text,'Фильм 42');
});

test('different episodes vote for a show, identical names alone cannot pool votes', async()=>{
  const t=tab();
  await t.click();
  for (let i=1;i<=5;i++) await sample(t,i,{title:'Двойник'});
  assert.ok(!t.control('hit'));
  for (let i=1;i<=3;i++) await sample(t,i,{series_imdb_id:'tt0386676',series_title:'Офис',
    target_scope:'episode', target_id:'tt123456'+i, title:'Эпизод '+i, season:2,episode:i, year:2005});
  assert.equal(t.control('title').text,'Офис');
  assert.equal(t.control('title').href,'https://www.imdb.com/title/tt0386676/');
  assert.match(t.panel.text,/Серия не определена/);
  assert.doesNotMatch(t.panel.text,/Сезон 2|Эпизод|2005/);
  await t.click('retry');
  for (let i=1;i<=3;i++) await sample(t,7,{series_imdb_id:'tt0386676',series_title:'Офис',
    target_scope:'episode',target_id:'tt1234567',title:'Пилот',season:1,episode:1,thumbnail:false,near_duplicate:i===2});
  assert.match(t.panel.text,/Офис · Пилот/);
  assert.match(t.panel.text,/Сезон 1 · Серия 1/);
  assert.match(t.panel.text,/Пока без фото/);
});

test('automatic subtitles only replace a provisional pick once after repeated agreement', async()=>{
  const t=tab();
  async function line(id, i) {
    t.cc.innerText='Следующая фраза из фильма ' + i;
    await t.advance(2400);
    await t.reply('Вариант ' + id, undefined, {target_id:'ruwiki-train:' + id,via:['text']});
  }
  await line(1,1);
  const old = t.control('hit');
  assert.match(t.panel.text,/Вариант 1/);
  for (let i=2;i<=5;i++) {
    await line(i,i);
    assert.equal(t.control('hit'),old);
  }
  await line(5,6);
  assert.match(t.panel.text,/Вариант 5/);
  t.cc.innerText='Ещё одна совсем другая реплика из фильма';
  await t.advance(3500);
  assert.equal(t.searches.length,6);
  assert.equal(t.pending.length,0);
  await t.click();
  assert.ok(!t.control('hit'));
  assert.equal(t.searches.at(-1).source,'video');
});

test('split plot guesses can recover one work with repeated title leads and a corroborating still', async()=>{
  for (const mode of ['movie','series','no still','wrong still','only twice']) {
    const t=tab();
    await t.click();
    const series=mode==='series';
    const title=(series?'series':'movie')+':tt1111111';
    for (let n=1;n<=5;n++) {
      const fields={title_vote:n>=2 && n<=(mode==='only twice'?3:4) ? title : null};
      if(n===2) Object.assign(fields,{target_scope:series?'episode':'movie',
          target_id:series || mode==='wrong still'?'tt2222222':'tt1111111', reference:true,
          title_still_agree:mode!=='no still', series_title:series?'Сериал':null,
          series_imdb_id:series?'tt1111111':null});
      await sample(t,n,fields);
      if(n<5) assert.ok(!t.control('hit'));
    }
    if(series) {
      assert.match(t.panel.text,/Сериал/);
      assert.match(t.panel.text,/Серия не определена/);
      assert.doesNotMatch(t.panel.text,/Фильм 2/);
    } else if(mode==='movie') {
      assert.equal(t.control('title').text,'Фильм 2');
      assert.equal(t.messages.at(-1).targetId,'tt1111111');
      for (let i=0;i<5;i++) await sample(t,88);
      assert.equal(t.control('title').text,'Фильм 2');
    } else assert.ok(!t.control('hit'),mode);
  }
});

test('repeating a plot guess cannot pin a movie by itself, user may inspect one stable guess', async()=>{
  const t=tab();
  await t.click();
  for (let n=0;n<6;n++) await sample(t,27,{reference:false});
  assert.ok(t.control('reveal'));
  assert.ok(!t.control('hit'));
  assert.equal(t.photos.length,0);
  await t.click('reveal',false);
  assert.ok(!t.control('hit'));
  await t.click('reveal');
  for (let n=0;n<5;n++) await sample(t,55,{reference:false});
  assert.equal(t.control('title').text,'Фильм 27');
  assert.match(t.panel.text,/без подтверждения по фото/);
  assert.equal(t.photos.length,1);
  await t.click('retry');
  assert.ok(!t.control('reveal'));
  assert.ok(!t.control('hit'));
});

test('unsupported plot guesses need a photo, including after a prior guess expires',async()=>{
  for(const present of [false,undefined,'true',true]){
    const t=tab();await t.click();
    for(let i=0;i<5;i++)await sample(t,88,{reference:false,thumbnail:present});
    assert.ok(!t.control('hit'));
    assert.equal(Boolean(t.control('reveal')),present===true);
    for(let i=0;i<5;i++)await sample(t,99,{reference:false,thumbnail:false});
    assert.ok(!t.control('reveal')&&!t.control('hit'));
    assert.equal(t.photos.length,0);
    for(let i=0;i<5;i++)await sample(t,44,{reference:false,thumbnail:true});
    await t.click('reveal');
    assert.equal(t.control('title').text,'Фильм 44');
    assert.equal(t.photos.length,1);
  }
});

test('only an opened suggestion stays locked when a new majority replaces the original guess',async()=>{
  const t=tab();
  await t.click();
  for (let n=0;n<6;n++) await sample(t,27,{reference:false});
  const button=t.control('reveal');
  assert.ok(button);
  await t.click('reveal',false);
  for (let n=0;n<5;n++) {
    await sample(t,55,{reference:false});
    assert.equal(t.control('reveal'),button);
  }
  assert.equal(t.photos.length,0);
  assert.ok(!t.control('hit'));
  await t.click('reveal');
  assert.equal(t.control('title').text,'Фильм 55');
  assert.equal(t.messages.at(-1).targetId,'ruwiki-train:55');
  assert.equal(t.photos.length,1);
  t.photos.shift()({dataUrl:samplePhoto});
  await flush();
  const img=t.control('photo');
  assert.ok(img);
  for(let n=0;n<5;n++) await sample(t,77);
  assert.equal(t.control('title').text,'Фильм 55');
  assert.equal(t.control('photo'),img);
  assert.equal(t.photos.length,0);
});

test('old suggestions expire when a third matching vote drops out, for plots and titles',async()=>{
  for (const byTitle of [false,true]) {
    const t=tab();
    await t.click();
    for (let i=0;i<5;i++) {
      const fields={reference:false};
      if(byTitle && i<3) Object.assign(fields,{title_vote:'movie:tt3333333',
        title_hint:{title:'Гипотеза',target_id:'tt3333333'}});
      await sample(t,byTitle || i>=3 ? i+1 : 42,fields);
    }
    const old=t.control('reveal');
    assert.ok(old);
    await sample(t,88,{reference:false});
    assert.ok(!t.control('reveal'));
    old.events.click({isTrusted:true});
    await flush();
    assert.ok(!t.control('hit'));
    assert.equal(t.photos.length,0);
    assert.match(t.panel.text,/Пока нет устойчивой версии/);
  }
});

test('an opened guess keeps its warning and image on player replacement, including delayed replies',async()=>{
  const t=tab();
  await t.click();
  for(let n=0;n<3;n++) await sample(t,7,{reference:false});
  await t.click('reveal');
  assert.match(t.panel.text,/Догадка · без подтверждения по фото/);
  t.video.currentSrc='blob:another-quality';
  await t.advance(1000);
  assert.match(t.panel.text,/Догадка · без подтверждения по фото/);
  assert.doesNotMatch(t.panel.text,/Версия до конца ролика/);
  assert.equal(t.photos.length,1);
  t.photos.shift()({dataUrl:samplePhoto});
  await flush();
  const img=t.control('photo');
  assert.ok(img);
  await t.click('zoom');
  await sample(t,9);
  assert.equal(t.control('photo'),img);
  assert.equal(t.pressed('auto'),'true');
  assert.equal(t.control('zoom').getAttribute('aria-expanded'),'true');
  assert.match(t.panel.text,/без подтверждения по фото/);
  await t.advance(1000);
  t.pending.shift()({error:true});
  await flush();
  assert.match(t.panel.text,/Поиск прерван · догадка сохранена/);
  await sample(t,9);
  assert.match(t.panel.text,/без подтверждения по фото/);
  assert.equal(t.control('photo'),img);
  await t.click('retry');
  assert.ok(!t.control('hit'));
  for(let n=0;n<3;n++) await sample(t,99);
  assert.match(t.panel.text,/Версия до конца ролика/);
  assert.doesNotMatch(t.panel.text,/Догадка ·/);
  await t.click('retry');
  t.photos.shift()({dataUrl:samplePhoto});
  await flush();
  assert.ok(!t.control('photo'));
});

test('a visual winner can still replace an unopened plot-only suggestion', async()=>{
  const t=tab();
  await t.click();
  for (let n=0;n<3;n++) await sample(t,99,{reference:false});
  assert.ok(t.control('reveal'));
  for (let n=0;n<3;n++) await sample(t,2,{reference:n===1});
  assert.equal(t.control('title').text,'Фильм 2');
  assert.ok(!t.control('reveal'));
  t.visit('next');
  await t.advance(1000);
  assert.ok(!t.control('hit'));
  assert.ok(!t.control('reveal'));
});

test('repeated title evidence alone stays optional and uses the associated public photo', async()=>{
  for (const id of ['tt5555555','tt9999999']) {
    const t=tab();
    await t.click();
    for(let i=1;i<=5;i++) await sample(t,i,{title_vote:'movie:tt5555555',
      title_hint:{title:'Другая версия',target_id:id,year:1999}});
    assert.ok(!t.control('hit'));
    assert.equal(t.photos.length,0);
    if(id==='tt5555555') {
      await t.click('reveal');
      assert.equal(t.control('title').text,'Другая версия');
      assert.equal(t.messages.at(-1).targetId,id);
      assert.match(t.panel.text,/без подтверждения по фото/);
    } else assert.ok(!t.control('reveal'));
  }
});

test('an available episode repeated by the model is not proof of an episode', async()=>{
  const t=tab();
  await t.click();
  const episode = {target_scope:'episode', target_id:'tt4444444', series_imdb_id:'tt7777777',
    title:'Пилот',series_title:'Телесериал',year:1997,season:1,episode:1,reference:true};
  for(let n=0;n<3;n++) await sample(t,n,episode);
  assert.match(t.panel.text,/Телесериал/);
  assert.match(t.panel.text,/Серия не определена/);
  assert.doesNotMatch(t.panel.text,/Пилот|Сезон 1|1997/);
  await t.click('frame');
  await t.reply('Пилот',undefined,episode);
  assert.match(t.panel.text,/Серия не определена/);
  assert.doesNotMatch(t.panel.text,/Пилот|Сезон 1|1997/);
});

test('nearest-still agreement survives fusion, needs a clear lead and two matching first places',async()=>{
  for(const mode of ['clear','ambiguous','one lead','only twice']) {
    const t=tab();
    await t.click();
    for(let n=1;n<=5;n++){
      const fields={still_vote:n>=3 || mode!=='only twice' ? 'series:tt5555555' : null,
        clear_still:mode!=='ambiguous' && n===5, title_vote:'movie:tt2222222',
        title_hint:{title:'Слабая версия',target_id:'tt2222222'}};
      if(mode==='only twice' && n===3) fields.still_vote=null;
      if(n===5 || n===4 && mode!=='one lead') Object.assign(fields,{target_scope:'episode',
        target_id:'tt444444'+n,series_imdb_id:'tt5555555',series_title:'Сериал',episode:n});
      await sample(t,n,fields);
      if(n<5) assert.ok(!t.control('hit'));
    }
    if(mode==='clear') {
      assert.equal(t.control('title').text,'Сериал');
      assert.match(t.panel.text,/Серия не определена/);
    } else assert.ok(!t.control('hit'),mode);
  }
});

test('a repeated title can use plot support only with clear same-ID agreement on top and a second plot vote',async()=>{
  for(const mode of ['agree','one plot','different film','no margin']){
    const t=tab();
    await t.click();
    for(let i=1;i<=5;i++){
      const fields={reference:false, title_vote:i>=2?'movie:tt4444444':null,
        title_in_plots:i===3 || (i===4 && mode!=='one plot'), title_plot_agree:i===3 && mode!=='no margin'};
      if(i===3 && mode!=='different film') fields.target_id='tt4444444';
      await sample(t,i,fields);
    }
    if(mode==='agree'){
      assert.equal(t.control('title').text,'Фильм 3');
      assert.match(t.panel.text,/По названию и сюжету/);
    } else assert.ok(!t.control('hit'),mode);
  }
});

test('three separated still wins need matching retrieval on more than one frame',async()=>{
  for (const secondHit of [false,true]) {
    const t=tab();
    await t.click();
    const movie={title:'Проверка',target_scope:'movie',target_id:'tt1111111',reference:true,thumbnail:true};
    for (let n=1;n<=5;n++) {
      if(n>1)await t.advance(1000);
      const fields={target_id:'tt222222'+n,reference:false,still_vote:'movie:tt1111111',clear_still:true};
      if(n===5)Object.assign(fields,movie);
      await t.reply('Сцена '+n,undefined,fields,(n===2 && secondHit)?[movie]:[]);
    }
    if(secondHit)assert.equal(t.control('title').text,'Проверка');
    else assert.ok(!t.control('hit'));
  }
});

test('frozen frames and two-frame loops do not pin a guess or exhaust the voting window', async()=>{
  for (const moving of [false,true]) {
    const t=tab();
    t.video.frame='a';
    await t.click();
    for (const frame of ['a','a','a','b','a','b','a']) {
      t.video.frame=frame;
      if (moving) ++t.video.currentTime;
      await sample(t,1);
      assert.ok(!t.control('hit'));
      assert.ok(!t.control('reveal'));
    }
    assert.equal(t.draws.length,7);
    assert.match(t.panel.text,/2 из 5/);
    t.video.frame='c';
    await sample(t,1);
    assert.equal(t.control('title').text,'Фильм 1');
    await t.click('retry');
    for (const frame of ['a','b','c']) {
      t.video.frame=frame;
      await sample(t,1);
    }
    assert.equal(t.control('title').text,'Фильм 1');
  }
});

test('one repeated title frame cannot confirm a plot or create an optional suggestion',async()=>{
  const t=tab();
  t.video.frame='same';
  await t.click();
  const fields={target_id:'tt1111111',title_vote:'movie:tt1111111',title_still_agree:true};
  for (let i=0;i<5;i++) await sample(t,1,fields);
  assert.ok(!t.control('hit'));
  assert.ok(!t.control('reveal'));
  assert.match(t.panel.text,/1 из 5/);
  assert.equal(t.photos.length,0);
});

test('a repeating shot with changing JPEG bytes and slight pixel noise gets a single vote',async()=>{
  const t=tab();
  t.video.videoWidth=t.video.videoHeight=48;
  let pattern=0, exposure=0;
  t.video.pixels=(_x,_y,width,height)=>{
    const data=new Uint8ClampedArray(width*height*4);
    for(let i=0;i<width*height;i++) {
      const x=Math.floor(i%width/4), y=Math.floor(i/width/4);
      const stripe=[x,y,x+y][pattern]%2;
      const noise=(i+exposure)%3;
      // Four isolated blocks can change their edge signs after re-encoding.
      const artifacts=(exposure===3 && [2,8].includes(x) && [2,8].includes(y)) ? 122 : 0;
      const value=40+stripe*120+exposure+noise+artifacts;
      data.set([value,value,value,255],i*4);
    }
    return {data};
  };
  await t.click();
  for (const p of [0,1,0,1,0,1]) {
    pattern=p;
    ++exposure;
    await sample(t,2);
    assert.ok(!t.control('hit'));
    assert.ok(!t.control('reveal'));
  }
  assert.equal(new Set(t.draws.map(d=>d.jpeg)).size,6);
  assert.match(t.panel.text,/2 из 5/);
  pattern=2;
  await sample(t,2);
  assert.equal(t.control('title').text,'Фильм 2');
  assert.ok(t.searches.every(q=>!('fingerprint' in q)));
});

test('changing captions and backgrounds cannot cast several votes for a static embedded picture',async()=>{
  for(const mode of ['frame','jitter','old server','missing evidence','short','flipped','string','bad bounds','off centre']){
    const t=tab();
    t.video.videoWidth=144;t.video.videoHeight=256;
    let subject=0,caption=0;
    t.video.pixels=(_x,_y,width,height)=>{
      const data=new Uint8ClampedArray(width*height*4);
      for(let y=0;y<height;y++)for(let x=0;x<width;x++){
        const inner=y>=87&&y<169;
        const j=Math.floor(x/12),k=Math.floor(y/(inner?7:22));
        const pattern=inner?subject:caption;
        const value=40+130*([j,k,j+k][pattern]%2);
        const pos=(y*width+x)*4;
        data[pos]=data[pos+1]=data[pos+2]=value;data[pos+3]=255;
      }
      return {data};
    };
    const bands={'old server':undefined,short:[100],flipped:[660,340],string:['340',660],
      'bad bounds':[-2,1110],'off centre':[90,430]};
    const valid=mode==='frame'||mode==='jitter';
    await t.click();
    for(let i=0;i<5;i++){
      caption=i%3;
      const offset=mode==='jitter'&&i%2?7:0;
      const band=Object.hasOwn(bands,mode)?bands[mode]:[340+offset,660+offset];
      await sample(t,1,{target_id:'tt1111111',scene_evaluated:mode!=='missing evidence',
        picture_band:band,still_vote:'movie:tt1111111',clear_still:true});
    }
    assert.equal(t.draws.length,5);
    assert.equal(t.searches.length,5);
    assert.ok(t.searches.every(q=>!('picture_band' in q)&&!('fingerprint' in q)));
    if(!valid){assert.ok(t.control('hit'),mode);continue;}
    assert.ok(!t.control('hit')&&!t.control('reveal'),mode);
    assert.match(t.panel.text,/1 из 5/,mode);
    for(subject=1;subject<=2;subject++){
      await sample(t,1,{target_id:'tt1111111',scene_evaluated:true,picture_band:[340,660],
        still_vote:'movie:tt1111111',clear_still:true});
    }
    assert.equal(t.control('title').text,'Фильм 1');
  }
});

test('a portrait frame with no hits tolerates missing band metadata and keeps sampling',async()=>{
  const t=tab();
  t.video.pixels=(_x,_y,width,height)=>({data:new Uint8ClampedArray(width*height*4)});
  await t.click();
  t.pending.shift()({hits:[],local_visual:{frames:1},search_ms:1});
  await flush();
  await t.advance(1000);
  assert.equal(t.draws.length,2);
  assert.ok(!t.control('hit')&&!t.control('reveal'));
});

test('three fused winners with only ambiguous still matches stay optional',async()=>{
  for (const confirm of ['none','clear','aligned','near']) {
    const t=tab();
    await t.click();
    for (let i=0;i<5;i++) {
      const fields={target_id:'tt1111111',still_vote:'movie:tt1111111',title_vote:'movie:tt999999'+i};
      if(i===1 || i===2) Object.assign(fields,{target_id:'tt2222222',reference:false,still_vote:null});
      if(i===4) {
        fields.clear_still=confirm==='clear';
        fields.near_duplicate=confirm==='near';
        if(confirm==='aligned') Object.assign(fields,{title_vote:fields.still_vote,title_still_agree:true});
      }
      await sample(t,i,fields);
    }
    assert.equal(Boolean(t.control('hit')),confirm!=='none',confirm);
    assert.equal(Boolean(t.control('reveal')),confirm==='none',confirm);
  }
});

test('a rival clear winner blocks both uncorroborated paths until a fourth visual vote',async()=>{
  for (const fused of [false,true]) {
    const t=tab();
    await t.click();
    const lead={target_id:'tt1111111',still_vote:'movie:tt1111111',clear_still:true,title_vote:'movie:tt3333333'};
    const rival={target_id:'tt2222222',still_vote:'movie:tt2222222',clear_still:true,title_vote:'movie:tt4444444'};
    await sample(t,1,lead);
    await sample(t,2,{reference:false});
    await sample(t,3,rival);
    await sample(t,4,lead);
    await sample(t,5,fused?lead:{...lead,target_id:'tt8888888'});
    assert.ok(!t.control('hit'));
    assert.equal(t.photos.length,0);
    await sample(t,6,lead);
    assert.ok(!t.control('hit'));
    await sample(t,7,lead);
    assert.ok(t.control('hit'));
  }
});

test('manual guess prefers repeated visual hits validated by a title over an unsupported title majority',async()=>{
  for (const mode of ['supported','no title','two frames','tied']) {
    const t=tab();
    await t.click();
    const show={series_imdb_id:'tt2222222',series_title:'Первый сериал',target_scope:'episode',
      title:'Неподтверждённая серия',season:1,episode:2,target_id:'tt5555555',thumbnail:true,reference:true};
    const other={target_scope:'movie',target_id:'tt1111111',title:'Другой фильм',thumbnail:true,reference:true};
    for (let i=0;i<5;i++) {
      if(i) await t.advance(1000);
      const fields=i===1||i===3 ? {...show} : i===2 || (i===0 && mode==='tied') ?
        {...other} : {target_id:'tt999999'+i,reference:false};
      if(i>=1 && i<=3) Object.assign(fields,{title_vote:'movie:tt1111111',title_hint:other});
      if(i===4 && mode!=='no title') fields.title_vote='series:tt2222222';
      await t.reply('Кадр '+i,undefined,fields,i===2 && mode!=='two frames'?[show]:[]);
    }
    assert.ok(!t.control('hit'));
    assert.equal(t.photos.length,0);
    await t.click('reveal');
    assert.equal(t.control('title').text,mode==='supported'?'Первый сериал':'Другой фильм',mode);
    if(mode==='supported') {
      assert.match(t.panel.text,/Серия не определена/);
      assert.doesNotMatch(t.panel.text,/Неподтверждённая серия|Сезон 1/);
      assert.equal(t.messages.at(-1).targetId,show.target_id);
    }
  }
});

test('three distinct everyday frames suppress only unconfirmed guesses',async()=>{
  for (const mode of ['plot','title','two','still','duplicate','title+plot']) {
    const t=tab();
    await t.click();
    for(let i=1;i<=5;i++){
      const fields={reference:false, nonfilm_hint:i<=(mode==='two'?2:3)};
      if (mode==='title'||mode==='title+plot') {
        Object.assign(fields,{title_vote:'movie:tt3333333',
          title_hint:{title:'Только название',target_id:'tt3333333'}});
        if(mode==='title+plot' && i>=4) Object.assign(fields,{
          target_id:'tt3333333',title_plot_agree:i===5,title_in_plots:true});
      } else {
        fields.target_id='tt1111111';
        if(mode==='still')Object.assign(fields,{reference:true,still_vote:'movie:tt1111111',clear_still:true});
        if(mode==='duplicate')Object.assign(fields,{reference:true,near_duplicate:true});
      }
      await sample(t,i,fields);
    }
    assert.equal(Boolean(t.control('reveal')),mode==='two',mode);
    assert.equal(Boolean(t.control('hit')),['still','duplicate','title+plot'].includes(mode),mode);
    if(!t.control('hit'))assert.equal(t.photos.length,0);
  }
});

test('suppression expires with the window and cannot remove a manually opened guess',async()=>{
  const t=tab();
  await t.click();
  for(let n=0;n<3;n++)await sample(t,27,{reference:false,nonfilm_hint:true});
  assert.ok(!t.control('reveal'));
  for(let n=0;n<3;n++)await sample(t,55,{reference:false});
  assert.ok(t.control('reveal'));
  await t.click('reveal');
  for(let n=0;n<5;n++)await sample(t,99,{reference:false,nonfilm_hint:true});
  assert.equal(t.control('title').text,'Фильм 55');
  assert.match(t.panel.text,/без подтверждения/);
});

test('weak title majority needs a second check when the optional model is present',async()=>{
  for(const mode of ['unconfirmed','one agreement','two agreements','unavailable','visual','two plots']){
    const t=tab();
    await t.click();
    const key='movie:tt5555555',hint={title:'По названию',target_id:'tt5555555'};
    for(let i=1;i<=5;i++){
      const fields={reference:false,title_vote:i<5?key:null,title_hint:hint};
      if(mode!=='unavailable')fields.title_check={};
      if((mode==='one agreement'&&i===1)||(mode==='two agreements'&&i<=2))
        fields.title_check={key,hint};
      if(mode==='visual'&&i===3)Object.assign(fields,{target_id:hint.target_id,reference:true,title_still_agree:true});
      if(mode==='two plots'&&i<=2)fields.title_in_plots=true;
      await sample(t,i,fields);
    }
    assert.equal(Boolean(t.control('hit')),mode==='visual',mode);
    assert.equal(Boolean(t.control('reveal')),['two agreements','unavailable','two plots'].includes(mode),mode);
    if(mode!=='visual')assert.equal(t.photos.length,0);
  }
});

test('two title prompts on one image are one vote and never pin a result by themselves',async()=>{
  for(const mode of ['agree','four','weak','two','one model','unclear','wrong id','everyday','series']){
    const t=tab();
    await t.click();
    const isShow=mode==='series';
    const key=isShow?'series:tt5555555':'movie:tt5555555';
    const hint={title:'Проверяемая версия',year:1990,target_id:mode==='wrong id'?'tt7777777':'tt5555555'};
    if(isShow)Object.assign(hint,{series_imdb_id:'tt5555555',target_id:'tt6666666'});
    for(let i=1;i<=5;i++){
      const checks=mode==='two'?2:mode==='four'||mode==='unclear'?4:3;
      const title_check=i<=checks?{key,hint,clear:i===2 && !['weak','unclear'].includes(mode)}:{};
      const title_vote=i<=2 && !['one model','four','unclear'].includes(mode)?key:null;
      await sample(t,i,{title_check,title_vote,nonfilm_hint:mode==='everyday',reference:false});
      assert.ok(!t.control('hit'),mode);
      if(i<5)assert.ok(!t.control('reveal'),mode);
    }
    assert.equal(t.photos.length,0);
    const valid=['agree','four','series'].includes(mode);
    assert.equal(Boolean(t.control('reveal')),valid,mode);
    if(valid){
      await t.click('reveal');
      assert.equal(t.control('title').text,hint.title);
      assert.match(t.panel.text,/Догадка/);
      assert.equal(t.messages.at(-1).targetId,hint.target_id);
      if(isShow){
        assert.match(t.panel.text,/Серия не определена/);
        assert.doesNotMatch(t.panel.text,/1990|Сезон/);
      }
    }
  }
});

test('two repeated conflicts between clear stills and both title encoders defer a decision',async()=>{
  for(const mode of ['conflict','one','weak','different','near','same title']){
    const t=tab();
    await t.click();
    const seen='movie:tt1111111',other='movie:tt2222222';
    for(let i=1;i<=5;i++){
      const rival=mode==='different'?'movie:tt222222'+i:other;
      const title_check=i<=(mode==='one'?1:3)?
        {key:rival,clear:mode!=='weak',hint:{title:'Неподтверждённая версия',target_id:'tt2222222'}}:{};
      await sample(t,i,{target_id:seen.split(':')[1],still_vote:seen,clear_still:true,title_check,
        title_vote:mode==='same title'?seen:rival, near_duplicate:mode==='near'&&i===1});
      if(mode==='conflict') assert.ok(!t.control('hit')&&!t.control('reveal'));
    }
    assert.equal(Boolean(t.control('hit')),mode!=='conflict',mode);
  }
});

test('a printed name requires two other distinct frames in the top three and a public picture',async()=>{
  for(const mode of ['matched','missing','one','same frame','conflicting','no photo','unknown','negative','series']){
    const t=tab();
    await t.click();
    const isShow=mode==='series';
    const name=isShow?'series:tt5555555':'movie:ruwiki-train:72';
    const film={target_id:'ruwiki-train:72',target_scope:'movie',title:'Подсказка на экране',thumbnail:mode!=='no photo'};
    const show={target_id:'tt1111111',target_scope:'episode',title:'Эпизод',series_imdb_id:'tt5555555',
      series_title:'Сериал на экране',season:4,episode:7,thumbnail:true};
    for(let i=1;i<=5;i++){
      if(!t.pending.length) await t.advance(1000);
      const fields={target_id:'tt333333'+i,target_scope:'movie',reference:false,nonfilm_hint:mode==='negative'};
      if(i===1 && mode!=='missing')fields.printed_title=mode==='unknown'?'movie:ruwiki-train:73':name;
      if(i===2 && mode==='conflicting')fields.printed_title='movie:tt7777777';
      const secondary=isShow?{...show,target_id:'tt111111'+i}:film;
      const visible=i===2 || (mode==='same frame'?i===1:mode!=='one'&&i===3);
      await t.reply('Другое',undefined,fields,visible?[secondary,secondary]:[]);
      if(i<3)assert.ok(!t.control('hit'));
    }
    const shown=['matched','series'].includes(mode);
    assert.equal(Boolean(t.control('hit')),shown,mode);
    if(shown){
      assert.equal(t.control('title').text,isShow?show.series_title:film.title);
      assert.equal(t.photos.length,1);
      if(isShow){
        assert.match(t.panel.text,/Серия не определена/);
        assert.doesNotMatch(t.panel.text,/Эпизод|Сезон 4/);
      }else assert.match(t.panel.text,/Название в кадре/);
    }else assert.equal(t.photos.length,0);
  }
});

test('printed name cannot select a different film over a near duplicate or survive a clip change', async()=>{
  const t=tab();await t.click();
  const candidate={target_id:'tt5555555',target_scope:'movie',thumbnail:true,title:'Неверная подпись'};
  for(let i=1;i<=3;i++){
    if(!t.pending.length)await t.advance(1000);
    await t.reply('Точное изображение',undefined,{target_id:'tt2222222',near_duplicate:i===2,
      printed_title:i===1?'movie:tt5555555':null},[candidate]);
  }
  assert.equal(t.control('title').text,'Точное изображение');
  t.visit('new');await t.advance(1000);
  for(let i=1;i<=4;i++){
    if(!t.pending.length)await t.advance(1000);
    await t.reply('Другое',undefined,{target_id:'tt777777'+i},[candidate]);
  }
  assert.ok(!t.control('hit'));
});

test('a dated heading must repeat separately from a real pictured candidate',async()=>{
  for(const mode of ['dated','one date','no retrieval','same frame','no photo','unknown key',
                     'conflict','two frames','wrong flag','episode','nonfilm']){
    const t=tab();await t.click();
    const id=mode==='episode'?'series:tt5555555':'movie:tt5555555';
    const candidate={target_id:'tt5555555',target_scope:'movie',title:'Вечер',thumbnail:mode!=='no photo'};
    if(mode==='episode')Object.assign(candidate,{target_scope:'episode',series_title:'К вечеру',
      series_imdb_id:'tt5555555',target_id:'tt9876543'});
    for(let i=1;i<=(mode==='two frames'?2:5);i++){
      if(!t.pending.length)await t.advance(1000);
      const fields={target_id:'tt333333'+i,target_scope:'movie',nonfilm_hint:mode==='nonfilm'};
      if(i<3){
        fields.printed_title=mode==='unknown key'?'movie:tt9999999':id;
        if(mode==='conflict'&&i===2)fields.printed_title='movie:tt1111111';
        fields.printed_with_year=mode==='wrong flag'?'true':mode!=='one date'||i===1;
      }
      const present=mode==='same frame'?i===2:mode!=='no retrieval'&&i===3;
      await t.reply('Другое',undefined,fields,present?[candidate]:[]);
      if(i<3)assert.ok(!t.control('hit'));
    }
    assert.equal(Boolean(t.control('hit')),mode==='dated',mode);
    if(mode==='dated'){
      assert.equal(t.control('title').text,'Вечер');
      assert.match(t.panel.text,/Название и год в кадре/);
      assert.equal(t.photos.length,1);
    }
  }
});

test('documentary agreement can suppress a plot-only suggestion without blocking a supported card',async()=>{
  for(const mode of ['three','two','still','title','weak','secondary','one leader','missing']){
    const t=tab();await t.click();
    for(let i=1;i<=5;i++){
      const flag=mode==='missing'?undefined:mode==='weak'?'yes':i<=(mode==='two'?2:3);
      const fields={documentary_hint:flag,reference:mode==='still'};
      if(mode==='title')Object.assign(fields,{target_id:'tt0000044',title_vote:'movie:tt0000044'});
      const other = mode==='secondary'&&i===2 || mode==='one leader'&&i<=2;
      await sample(t,other?45:44,fields);
    }
    assert.equal(Boolean(t.control('hit')),mode==='still',mode);
    assert.equal(Boolean(t.control('reveal')),!['three','still','secondary'].includes(mode),mode);
  }
});

test('a documentary cannot fill a rejected plot guess with a different title-only guess',async()=>{
  for(const mode of ['title','secondary check','expires','supported']){
    const t=tab();await t.click();
    const key='movie:tt3333333',hint={title:'Кандидат',target_id:'tt3333333'};
    for(let i=1;i<=5;i++){
      const fields={reference:false,documentary_hint:i<5,title_check:{key,hint,clear:i===4}};
      if(mode!=='secondary check')Object.assign(fields,{title_vote:key,title_hint:hint});
      if(mode==='supported'&&i===5)Object.assign(fields,{target_id:hint.target_id,reference:true,title_still_agree:true});
      await sample(t,i%2?70:71,fields);
    }
    assert.ok(!t.control('reveal'),mode);
    assert.equal(Boolean(t.control('hit')),mode==='supported',mode);
    if(mode==='expires'){
      for(let n=0;n<5;n++)await sample(t,88,{reference:false});
      assert.ok(t.control('reveal'));
    }
  }
});

test('a series gallery waits for five frames and needs three checked titles and two pictured hits',async()=>{
  for(const mode of ['matched','missing','two','one retrieval','one title','two titles','unclear','other show',
                     'no photo','not a reference','nonfilm','documentary','film id','conflicting heading',
                     'frozen','near duplicate']){
    const t=tab();await t.click();
    const key='series:tt5555555';
    for(let i=1;i<=5;i++){
      if(!t.pending.length)await t.advance(1000);
      if(mode==='frozen')t.video.frame='same';
      const fields={target_id:'tt333333'+i,target_scope:'movie',reference:false,
        series_vote:mode==='missing'?null:mode==='film id'?'movie:tt5555555':key,
        nonfilm_hint:mode==='nonfilm',documentary_hint:mode==='documentary',
        near_duplicate:mode==='near duplicate'&&i===1};
      if(mode==='two'&&i>2)fields.series_vote='series:tt1234567';
      if(mode==='conflicting heading'&&i===1)fields.printed_title='movie:tt4444444';
      if(i<=(mode==='one title'?1:mode==='two titles'?2:3))fields.title_check={key,clear:i===1&&mode!=='unclear'};
      if(mode!=='one title'&&i===3)fields.title_vote=key;
      const ep={target_id:'tt666666'+i,target_scope:'episode',title:'Wrong episode',season:7,episode:5,
        series_title:'Сериал',series_imdb_id:mode==='other show'?'tt7777777':'tt5555555',
        thumbnail:mode!=='no photo',reference:mode!=='not a reference'};
      await t.reply('Другое',undefined,fields,i===1||i===3&&mode!=='one retrieval'?[ep,ep]:[]);
      if(i<5)assert.ok(!t.control('hit'),mode);
    }
    assert.equal(Boolean(t.control('hit')),mode==='matched',mode);
    if(mode==='matched'){
      assert.equal(t.control('title').text,'Сериал');
      assert.match(t.panel.text,/По кадрам сериала/);
      assert.match(t.panel.text,/Серия не определена/);
      assert.doesNotMatch(t.panel.text,/Wrong episode|Сезон 7/);
      assert.equal(t.photos.length,1);
    }
  }
});

test('agreement across several stills can override a single misleading series photo',async()=>{
  for(const mode of ['gallery','near duplicate','legacy']){
    const t=tab();await t.click();
    const key='series:tt5555555', rival='series:tt3333333';
    for(let i=1;i<=5;i++){
      if(!t.pending.length)await t.advance(1000);
      const fields=i===2||i===5?{target_id:'tt7777777'}:{
        target_scope:'episode',target_id:'tt3232323',series_title:'Похожий сериал',series_imdb_id:'tt3333333',
        reference:true,thumbnail:true,still_vote:rival,title_still_agree:i!==4,title_vote:i===4?key:rival,
        series_vote:mode==='legacy'?null:key,near_duplicate:mode==='near duplicate'&&i===3};
      if(i===1||i===4||i===5)fields.title_check={key,clear:i===4};
      const ep={target_id:'tt111111'+i,target_scope:'episode',title:'Серия',series_title:'Другой сериал',
        series_imdb_id:'tt5555555',reference:true,thumbnail:true};
      await t.reply('Один кадр',undefined,fields,i===1||i===3?[ep]:[]);
      if(mode==='gallery'&&i<5)assert.ok(!t.control('hit')&&!t.control('reveal'));
    }
    assert.equal(t.control('title').text,mode==='gallery'?'Другой сериал':
      mode==='legacy'?'Похожий сериал':'Похожий сериал · Один кадр',mode);
  }
});

test('two misleading cartoon close-ups cannot win before the other three frames arrive',async()=>{
  const t=tab();await t.click();
  const gallery='series:tt1111111',rival='series:tt2222222';
  for(let i=1;i<=5;i++){
    if(!t.pending.length)await t.advance(1000);
    const key=i===1||i===3?gallery:rival;
    const episode={target_id:'tt999999'+i,target_scope:'episode',title:'Эпизод',series_imdb_id:'tt1111111',
      series_title:'Второстепенный',thumbnail:true,reference:true};
    await t.reply('Серия',undefined,{...episode,series_title:key===rival?'Главный':'Второстепенный',
      series_imdb_id:key.split(':')[1],series_vote:i<5?gallery:null,still_vote:key,clear_still:true,
      title_vote:key,title_still_agree:true,title_check:{key,clear:true},
      series_check:key===rival?{key,clear:i===4}:null},[episode]);
    if(i<5)assert.ok(!t.control('hit'));
  }
  assert.equal(t.control('title').text,'Главный');
  assert.equal(t.photos.length,1);
});

test('a competing show in the wider list needs three independent votes and a clear margin',async()=>{
  for(const mode of ['conflict','two','unclear','same','invalid','wrong flag','near','mixed','no gallery']){
    const t=tab();await t.click();
    const key='series:tt1111111';
    const rival=mode==='same'?key:mode==='invalid'?'movie:tt2222222':'series:tt2222222';
    for(let i=1;i<=5;i++){
      const series_check=i>2&&mode==='two'?null:{key:mode==='mixed'?'series:tt222222'+i:rival,
        clear:mode==='wrong flag'?1:i===3&&mode!=='unclear'};
      await sample(t,i,{target_scope:'episode',target_id:'tt3333333',series_title:'Похожий сериал',
        series_imdb_id:'tt1111111',still_vote:key,clear_still:true,title_vote:key,series_check,
        series_vote:mode==='no gallery'?null:key,near_duplicate:mode==='near'&&i===1,
        title_check:{key,clear:true},thumbnail:true,reference:true,title_still_agree:true});
    }
    const veto=mode==='conflict'||mode==='no gallery';
    assert.equal(Boolean(t.control('hit')),!veto,mode);
    if(veto)assert.ok(!t.control('reveal'),mode);
  }
});

test('a toy of a character should not identify a film or show even with repeated title votes',async()=>{
  for(const mode of ['plot','visual','two','copy','same frame','title','weak','expired']){
    const t=tab();await t.click();
    const key='movie:tt1111111';
    const n=mode==='expired'?8:5;
    for(let i=1;i<=n;i++){
      if(mode==='same frame')t.video.frame='same';
      const object_hint=i<=(mode==='two'?2:3);
      const fields={target_id:'tt1111111',object_hint,reference:mode==='visual'||mode==='copy',
                    title_check:{key,clear:true},near_duplicate:mode==='copy'&&i===1};
      if(mode==='title'||mode==='plot')Object.assign(fields,{title_vote:key,
        title_in_plots:true,title_plot_agree:i===3&&mode==='plot'});
      if(mode==='visual')Object.assign(fields,{still_vote:key,clear_still:true,title_vote:key,title_still_agree:true});
      if(mode==='expired'&&i>3)Object.assign(fields,{reference:true,still_vote:key,clear_still:true});
      await sample(t,i,fields);
      if(i===3&&!['copy','two'].includes(mode))assert.ok(!t.control('hit')&&!t.control('reveal'),mode);
    }
    if(['copy','expired'].includes(mode))assert.ok(t.control('hit'),mode);
    else if(mode==='two')assert.ok(t.control('reveal'),mode);
    else assert.ok(!t.control('hit')&&!t.control('reveal'),mode);
  }
});

test('weak series guesses wait when the title repeatedly points elsewhere and no still supports them',async()=>{
  for(const mode of ['conflict','clear title','one rival','matching still','no check','no votes']){
    const t=tab();await t.click();
    const key='series:tt1111111';
    for(let i=1;i<=5;i++){
      const fields={target_scope:'episode',target_id:'tt2222222',series_imdb_id:'tt1111111',
        series_title:'Слабая версия',reference:true,thumbnail:true};
      if(mode!=='no check')fields.title_check={key,clear:mode==='clear title'&&i===2};
      if(mode!=='no votes'&&(mode!=='one rival'||i===1))fields.title_vote='series:tt4444444';
      if(mode==='matching still'&&i===1)fields.still_vote=key;
      await sample(t,i,fields);
    }
    assert.ok(!t.control('hit'),mode);
    assert.equal(Boolean(t.control('reveal')),mode!=='conflict',mode);
  }
});

test('a wider show needs a bound public poster, four title votes and two visual confirmations to pin',async()=>{
  for(const mode of ['match','three','two','one clear','unclear','one image','votes only','wrong photo',
                     'missing','no id','edited','conflict','nonfilm','documentary','toy','copy','same frame']){
    const t=tab();await t.click();
    const key='series:tt5555555';
    const hint={target_id:'tt5555555',series_imdb_id:'tt5555555',title:'Новый сериал',episode:2,season:3,
      imdb_url:'https://invalid.test/'};
    if(mode==='wrong photo')hint.target_id='tt4444444';
    if(mode==='no id')delete hint.series_imdb_id;
    for(let i=1;i<=5;i++){
      if(mode==='same frame')t.video.frame='same';
      const count=mode==='two'?2:mode==='three'?3:4;
      const clear=mode==='unclear'?0:mode==='one clear'?1:2;
      const shown=mode==='votes only'?0:mode==='one image'?1:2;
      const series_check=i<=count?{key,clear:i<=clear,poster:i<=shown}:null;
      if(series_check&&mode!=='missing')series_check.hint={...hint,title:mode==='edited'&&i===2?'Другой':hint.title};
      const fields={target_id:'tt444444'+i,reference:false,series_check,nonfilm_hint:mode==='nonfilm',
        object_hint:mode==='toy',documentary_hint:mode==='documentary',
        near_duplicate:mode==='copy'&&i===1};
      if(mode==='conflict'&&i===1)fields.printed_title='movie:tt3333333';
      await sample(t,i,fields);
      if(i<5)assert.ok(!t.control('reveal')&&!t.control('hit'),mode);
    }
    const manual=['three','one clear','one image','votes only'].includes(mode);
    assert.equal(Boolean(t.control('hit')),mode==='match',mode);
    assert.equal(Boolean(t.control('reveal')),manual,mode);
    if(manual)await t.click('reveal');
    if(manual||mode==='match'){
      assert.equal(t.control('title').text,'Новый сериал');
      assert.equal(t.control('title').href,'https://www.imdb.com/title/tt5555555/');
      assert.match(t.panel.text,/Серия не определена/);
      assert.doesNotMatch(t.panel.text,/Сезон 3|Серия 2/);
      assert.match(t.panel.text,manual?/Догадка/:/По названию и обложке/);
      assert.equal(t.photos.length,1);
      assert.equal(t.messages.at(-1).targetId,'tt5555555');
    }
  }
});

test('the scene gallery needs separate corroborated frames and a verified show poster',async()=>{
  for(const mode of ['supported','three','four clear','unnamed','no support','one frame','two strong',
                     'one strong','unclear','no poster','mismatch','photo mismatch','heading','rival',
                     'everyday','documentary','toy','copy','expired','manual','no id','dupes']){
    const t=tab();await t.click();
    const key='series:tt5555555';
    const hint={target_id:'tt5555555',series_imdb_id:'tt5555555',title:'Только сериал',year:1997,
      season:1,episode:5,imdb_url:'https://example.invalid/'};
    for(let i=1;i<=5;i++){
      if(mode==='dupes')t.video.frame='same';
      const count=mode==='one frame'?1:mode==='two strong'||mode==='one strong'?2:
        mode==='three'||mode==='manual'?3:4;
      const confirmed=mode==='no support'?0:mode==='manual'?1:4;
      const clear=mode==='unclear'?0:mode==='one strong'?1:mode==='four clear'?4:2;
      const scene_check={key,clear:i<=clear,named:i<=confirmed&&mode!=='unnamed',supported:i<=confirmed};
      if(mode!=='no poster')scene_check.hint={...hint};
      if(mode==='mismatch'&&i===2)scene_check.hint.title='Подмена';
      if(mode==='photo mismatch')scene_check.hint.target_id='tt8888888';
      if(mode==='no id')delete scene_check.hint.series_imdb_id;
      const fields={reference:false,documentary_hint:mode==='documentary',
        object_hint:mode==='toy',nonfilm_hint:mode==='everyday',
        near_duplicate:mode==='copy'&&i===1};
      if(mode==='rival')fields.series_check={key:'series:tt2222222',clear:true};
      if(mode==='heading'&&i===1)fields.printed_title='movie:tt3333333';
      if(i<=count)fields.scene_check=scene_check;
      if(mode==='expired'&&i>=3)delete fields.scene_check;
      await sample(t,i,fields);
      if(i<5&&!(mode==='four clear'&&i===4))assert.ok(!t.control('hit')&&!t.control('reveal'),mode);
    }
    const pinned=['supported','three','four clear'].includes(mode);
    const manual=['two strong','manual','unnamed','expired'].includes(mode);
    assert.equal(Boolean(t.control('hit')),pinned,mode);
    assert.equal(Boolean(t.control('reveal')),manual,mode);
    if(mode==='expired'){
      await sample(t,6,{reference:false});
      assert.ok(!t.control('hit')&&!t.control('reveal'));continue;
    }
    if(manual)await t.click('reveal');
    if(pinned||manual){
      assert.equal(t.control('title').text,'Только сериал');
      assert.equal(t.control('title').href,'https://www.imdb.com/title/tt5555555/');
      assert.equal(t.photos.length,1);
      assert.match(t.panel.text,/По кадрам сериала/);
      if(manual){
        assert.match(t.panel.text,/Догадка · сравните с фото/);
        assert.doesNotMatch(t.panel.text,/без подтверждения по фото/);
      }
      assert.match(t.panel.text,/Серия не определена/);
      assert.doesNotMatch(t.panel.text,/Серия 5|Сезон 1|1997/);
      await sample(t,8,{near_duplicate:true});
      assert.equal(t.control('title').text,'Только сериал');
      assert.equal(t.photos.length,1);
    }else assert.equal(t.photos.length,0);
  }
});

test('conflicting evidence in the wide gallery holds a premature narrow-series lead',async()=>{
  for(const mode of ['conflict','unavailable','wrong key','weak','one vote','same','duplicate']){
    const t=tab();await t.click();
    const key='series:tt5555555',other='series:tt7777777';
    for(let i=1;i<=5;i++){
      const fields={target_id:'tt6666666',target_scope:'episode',series_imdb_id:'tt5555555',
        series_title:'Сериал из пилота',title_vote:key,still_vote:key,reference:true,
        title_still_agree:true,near_duplicate:mode==='duplicate'&&i===1};
      if(mode!=='unavailable'&&i<=(mode==='one vote'?1:2)){
        const id=mode==='same'?'tt5555555':'tt7777777';
        fields.scene_check={key:mode==='same'?key:mode==='wrong key'?'movie:tt7777777':other,
          hint:{title:'Сосед',series_imdb_id:id,target_id:id},
          named:mode!=='weak',supported:false,clear:mode!=='weak'&&i===1};
      }
      await sample(t,i,fields);
      if(mode==='conflict')assert.ok(!t.control('hit')&&!t.control('reveal'));
    }
    assert.equal(Boolean(t.control('hit')),mode!=='conflict',mode);
  }
});

test('three large visual margins from both encoders can support a show with a generic title',async()=>{
  for (const mode of ['three','two','one model','no clear','competitor']){
    const t=tab();await t.click();
    const key='series:tt5555555',hint={title:'Окна',target_id:'tt5555555',series_imdb_id:'tt5555555'};
    for(let i=1;i<=5;i++){
      const fields={reference:false};
      if(i>=2&&i<=4)fields.scene_check={key,hint,clear:i===4&&mode!=='no clear',
        visual:mode!=='two'||i!==2,supported:mode!=='one model'||i!==3};
      if(mode==='competitor'&&[1,5].includes(i))fields.scene_check={key:'series:tt6666666',clear:true,named:true};
      await sample(t,i,fields);
      if(i<5)assert.ok(!t.control('hit'));
    }
    assert.equal(Boolean(t.control('hit')),mode==='three',mode);
    if(mode==='three')assert.equal(t.control('title').text,'Окна');
  }
});

test('a repeated series label needs an independent strong scene and its own verified cover',async()=>{
  for(const mode of ['valid','two','one','weak','wrong name','conflict','competing show',
                     'not a series','invalid poster','documentary','still','everyday','copy','disabled']){
    const t=tab();await t.click();
    const key='series:tt5555555',hint={title:'Второй сезон',target_id:'tt5555555',series_imdb_id:'tt5555555'};
    if(mode==='invalid poster')hint.series_imdb_id='tt3333333';
    for(let i=1;i<=5;i++){
      if(mode==='still')t.video.frame='same';
      const fields={reference:false,documentary_hint:mode==='documentary',nonfilm_hint:mode==='everyday',
        near_duplicate:mode==='copy'&&i===5};
      if(i<=(mode==='one'?1:mode==='two'?2:3))
        fields.series_strip=mode==='not a series'?'movie:tt5555555':key;
      if(mode==='conflict'&&i===4)fields.series_strip='series:tt6666666';
      if(mode==='competing show'&&i===4)fields.scene_check={key:'series:tt6666666',clear:true,named:true};
      if(i===2&&mode!=='disabled')fields.scene_check={key,hint,clear:mode!=='weak',named:mode!=='wrong name'};
      await sample(t,i,fields);
      if(i<5)assert.ok(!t.control('hit')&&!t.control('reveal'));
    }
    assert.equal(Boolean(t.control('hit')),mode==='valid',mode);
    if(mode==='valid'){
      assert.equal(t.control('title').text,hint.title);
      assert.match(t.panel.text,/Название и кадры сериала/);
      assert.match(t.panel.text,/Серия не определена/);
    }
  }
});

test('a show without a name check needs visual support on two distinct frames even for the button',async()=>{
  for(const mode of ['one','two','named','wrong type','other show','same frame','expired']){
    const t=tab();
    t.video.frame=mode==='same frame'?'same':'image 1';
    await t.click();
    const key='series:tt5555555',hint={title:'Парк',target_id:'tt5555555',series_imdb_id:'tt5555555'};
    for(let i=1;i<=5;i++){
      const fields={reference:false,scene_evaluated:true};
      if(i<=3)fields.scene_check={key,hint,clear:true,visual:i===1,named:mode==='named'&&i===1,
        supported:i===1||i===2&&['two','expired','same frame'].includes(mode)};
      if(i===2&&mode==='wrong type')fields.scene_check.supported='true';
      if(i===4&&mode==='other show')fields.scene_check={key:'series:tt2222222',supported:true};
      if(i===1)fields.series_check={key,hint,poster:true};
      if(mode==='same frame'&&i<=2)t.video.frame='same';
      else t.video.frame='image '+i;
      await sample(t,i,fields);
    }
    assert.ok(!t.control('hit'),mode);
    assert.equal(Boolean(t.control('reveal')),['two','named','expired'].includes(mode),mode);
    if(mode==='expired'){
      t.video.frame='new';await sample(t,6,{reference:false});
      assert.ok(!t.control('reveal')&&!t.control('hit'));
    }
  }
});

test('a narrow show guess cannot bypass an available second scene model on any fallback path',async()=>{
  for(const path of ['leader','still','title','plot']){
    for (const mode of ['none','one','same frame','disagree','confirmed','copy','legacy']){
      const t=tab();await t.click();
      const key='series:tt5555555', rival='series:tt7777777';
      for (let i=1;i<=5;i++){
        const lead=path==='leader'||i===2||path==='still'&&i===3;
        const named=(path==='title'||path==='plot')&&[1,2,4].includes(i);
        const fields={
          reference:lead&&path!=='plot', title_check:{},
          title_vote:named?key:'movie:tt333333'+i,
          title_still_agree:named&&lead&&path==='title',
          title_plot_agree:path==='plot'&&i===2,title_in_plots:path==='plot'&&named,
          title_hint:named?{series_imdb_id:'tt5555555',target_id:'tt5555555',title:'Пример'}:null,
          scene_evaluated:mode!=='legacy',
          near_duplicate:mode==='copy'&&i===2,
          still_vote:path==='leader'||path==='still'&&i<=3?key:undefined,clear_still:true
        };
        if(lead)Object.assign(fields,{target_id:'tt123456'+i,target_scope:'episode',
          series_imdb_id:'tt5555555',series_title:'Пример'});
        if(mode!=='none'&&i===2)fields.scene_check={key,clear:false,named:true};
        if(mode==='same frame'&&i===2||['confirmed','disagree'].includes(mode)&&i===4)
          fields.series_vote=mode==='disagree'?rival:key;
        await sample(t,i,fields);
        if(['none','one','same frame','disagree'].includes(mode))assert.ok(!t.control('hit')&&!t.control('reveal'),path+' '+mode);
      }
      if(['confirmed','legacy'].includes(mode)||mode==='copy'&&path==='leader')
        assert.equal(t.control('title').text,'Пример',path+' '+mode);
    }
  }
});

test('a weak film majority waits for independent titles and rejects a repeated clear alternative',async()=>{
  for(const mode of ['conflict','two','unclear','mixed','supported','near','unavailable','expires']){
    const t=tab();await t.click();
    const key='movie:tt1111111',rival='movie:tt6666666',other='movie:tt8888888';
    for(let i=1;i<=5;i++){
      const current=i===4?other:key;
      const ck=mode==='mixed'&&i===5?other:rival;
      const title_check=i===1||i===4||i===5&&mode!=='two'?{key:ck,clear:mode!=='unclear'&&i===4}:{};
      const fields={target_id:current.slice(6),target_scope:'movie',reference:true,
        still_vote:i!==1&&i!==4?key:null,title_vote:mode==='supported'&&i===2?key:other,
        near_duplicate:mode==='near'&&i===2};
      if(mode!=='unavailable')fields.title_check=title_check;
      await sample(t,i,fields);
      if(i<5&&!['supported','near','unavailable'].includes(mode))assert.ok(!t.control('reveal'),mode);
    }
    assert.equal(Boolean(t.control('hit')),mode==='near',mode);
    assert.equal(Boolean(t.control('reveal')),!['near','conflict','expires'].includes(mode),mode);
    if(mode==='expires'){
      await sample(t,6,{target_id:key.slice(6),target_scope:'movie',title_check:{},title_vote:key});
      assert.ok(t.control('reveal'));
    }
  }
});

test('one pilot still cannot overrule three coherent scene neighbours without independent film evidence',async()=>{
  for (const mode of ['small lead','only two','split','invalid','wrong type','old server','copy',
    'two pictures','wider film','other film','one printed','title only','secondary fallback','expires']) {
    const t=tab();await t.click();
    const key='movie:tt4444444',hint={target_id:'tt4444444',title:'Пример'};
    for(let i=1;i<=5;i++){
      const leader=i>=2&&i<=4&&mode!=='title only'&&mode!=='secondary fallback';
      const illustrated=i===4||mode==='two pictures'&&i===3;
      const fields={reference:leader,scene_evaluated:mode!=='old server',title_check:{},
        title_vote:i<5&&mode!=='secondary fallback'?key:null,title_hint:hint,
        title_in_plots:i>=2&&i<=4,title_plot_agree:i>=3&&i<=4};
      if(i<=4&&!(mode==='only two'&&i>2))fields.scene_context=mode==='invalid'?'series:tt12':
        mode==='wrong type'?'movie:tt5555555':mode==='split'&&i>=3?'series:tt6666666':'series:tt5555555';
      if(leader)Object.assign(fields,hint);
      if(illustrated&&leader)Object.assign(fields,{still_vote:key,clear_still:true,title_still_agree:true});
      if(i===3||i===4||mode==='secondary fallback')fields.title_check={key,hint,clear:i===3};
      if(mode==='title only'&&i===4)Object.assign(fields,hint,{reference:true,title_still_agree:true});
      if(mode==='copy'&&i===3)fields.near_duplicate=true;
      if(mode==='wider film'&&i===2)fields.movie_check={key,hint,named:true};
      if(mode==='other film'&&i===2)fields.movie_check={key:'movie:tt9999999',named:true};
      if(mode==='one printed'&&i===3)fields.printed_title=key;
      await sample(t,i,fields);
    }
    const ok=['only two','split','invalid','wrong type','old server','copy','two pictures','wider film','one printed'].includes(mode);
    assert.equal(Boolean(t.control('hit')),ok,mode);
    if(!ok) assert.ok(!t.control('reveal')&&!t.photos.length,mode);
    if(mode==='expires'){
      for(let i=6;i<=8;i++)await sample(t,i,{...hint,scene_evaluated:true,title_vote:key,
        still_vote:key,clear_still:true,reference:true});
      assert.equal(t.control('title').text,'Пример');
    }
  }
});

test('four named series matches across two encoders can be shown on request, never pinned from weak margins',async()=>{
  for (const mode of ['agree','short window','one title','other show','movie','three votes','two confirmations',
    'wrong owner','hint changes','documentary','no title support','no gallery','another label','duplicate','no context']){
    const t=tab();await t.click();
    const key='series:tt2222222';
    const hint={target_id:'tt2222222',series_imdb_id:'tt2222222',title:'Сериал'};
    for(let i=1;i<=(mode==='short window'?4:5);i++){
      if(mode==='duplicate')t.video.frame='same';
      const fields={reference:false,scene_evaluated:mode!=='no gallery',
        documentary_hint:mode==='documentary'};
      if(i<=4&&!(mode==='three votes'&&i===4)){
        fields.scene_check={key,clear:false,named:mode!=='one title'||i===1,
          supported:i<=(mode==='two confirmations'?2:3),hint:{...hint}};
        if(mode==='wrong owner'&&i===3)fields.scene_check.hint.target_id='tt5555555';
        if(mode==='hint changes'&&i===2)fields.scene_check.hint.title='Другое';
        if(mode!=='no context')fields.scene_context=key;
      }
      if(i===1&&mode!=='no title support')fields.scene_title=key;
      if(mode==='other show'&&i===5)fields.scene_check={key:'series:tt5555555',named:true};
      if(mode==='another label'&&i===4)fields.series_strip='series:tt5555555';
      if(i<=(mode==='movie'?3:2))fields.movie_check={key:'movie:tt7777777',named:true,clear:i>=2};
      await sample(t,i,fields);
      assert.ok(!t.control('hit'),mode);
      if(i<5)assert.ok(!t.control('reveal'),mode);
    }
    assert.equal(Boolean(t.control('reveal')),mode==='agree',mode);
    if(mode==='agree'){
      await t.click('reveal');
      assert.equal(t.control('title').text,hint.title);
      assert.match(t.panel.text,/Серия не определена/);
      assert.equal(t.messages.at(-1).targetId,hint.target_id);
    }
  }
});

test('a numbered part without independent picture evidence offers only the franchise by request',async()=>{
  for(const [name,stem,mode] of [
    ['The River: Episode IV - Crossing','The River','plot'],
    ['The River III: Crossing','The River','plot'],
    ['The River II — Escape','The River','weak'],
    ['The River IV: Crossing','The River','visual'],
    ['City 22: The First Step',null,'plot'],['The River X',null,'plot'],
    ['Summer Hills Part II','Summer Hills','weak'],
    ['Долгая дорога. Часть 2','Долгая дорога','plot'],
    ['Долгая дорога: Эпизод III — Возвращение','Долгая дорога','plot'],
    ['The River: Episode IV - Crossing','The River','visual'],
    ['Summer Hills Part II','Summer Hills','copy'],
    ['City 22',null,'plot'],['Episode 3',null,'plot'],['The River Part Threefold',null,'plot']
  ]) {
    const t=tab();await t.click();
    const key='movie:tt5555555';
    for(let i=1;i<=5;i++){
      const illustrated=mode==='visual'||mode==='copy';
      await sample(t,i,{title:name,year:2013,thumbnail:true,target_id:'tt5555555',target_scope:'movie',
        imdb_url:'https://www.imdb.com/title/tt5555555/',title_vote:key,
        near_duplicate:mode==='copy'&&i===1,reference:illustrated,
        still_vote:illustrated?key:null,clear_still:illustrated,title_still_agree:illustrated,
        title_in_plots:true,title_plot_agree:mode==='plot'&&i===1});
    }
    if(stem&&['plot','weak'].includes(mode)){
      assert.ok(!t.control('hit')&&t.control('reveal'),name);
      await t.click('reveal');
      assert.equal(t.control('title').text,stem);
      assert.ok(!t.control('title').href);
      assert.match(t.panel.text,/Франшиза/);
      assert.match(t.panel.text,/Постер для примера/);
      assert.doesNotMatch(t.panel.text,/2013|Episode IV|Часть 2|Эпизод III/);
    }else{
      assert.equal(t.control('title').text,name);
      assert.match(t.panel.text,/2013/);
    }
    assert.equal(t.photos.length,1);
  }
});

test('one close public still can combine with two separate title votes and another matching picture',async()=>{
  for(const mode of ['confirmed','only one','one picture','copy alone','single frame','no photo',
                     'unclear','two originals','competing still','weak','different title','conflicting heading',
                     'nonfilm','toy','series','poster']){
    const t=tab();await t.click();
    const series=mode==='series';
    const key=series?'series:tt5555555':'movie:tt5555555';
    for(let i=1;i<=5;i++){
      if(mode==='single frame')t.video.frame='same';
      const fields={target_id:'tt111111'+i,reference:false,nonfilm_hint:mode==='nonfilm',
                    object_hint:mode==='toy'};
      if(i===2){
        Object.assign(fields,{target_id:series?'tt3333333':'tt5555555',title:'Похожая сцена',
          reference:true,near_duplicate:mode!=='weak',still_vote:key,clear_still:mode!=='unclear',
          poster_copy:mode==='poster',thumbnail:mode!=='no photo',title_vote:key,title_reference:true});
        if(series)Object.assign(fields,{target_scope:'episode',series_title:'Название сериала',
          series_imdb_id:'tt5555555',season:7,episode:2});
      }
      if(i===1&&mode==='two originals')Object.assign(fields,{near_duplicate:true,reference:true});
      if(i===1&&mode==='competing still')Object.assign(fields,{title_vote:'movie:tt1111111',
        title_still_agree:true,reference:true,still_vote:'movie:tt1111111',clear_still:true});
      if(i===1&&mode==='conflicting heading')fields.printed_title='movie:tt1122334';
      if(i>=4&&mode!=='copy alone'&&!(mode==='only one'&&i===4)){
        fields.title_vote=mode==='different title'?'movie:tt4444444':key;
        fields.title_reference=mode!=='one picture'&&i===5;
      }
      await sample(t,i,fields);
      if(i<5)assert.ok(!t.control('hit'),mode);
    }
    assert.equal(Boolean(t.control('hit')),['confirmed','series'].includes(mode),mode);
    if(series){
      assert.equal(t.control('title').text,'Название сериала');
      assert.match(t.panel.text,/Серия не определена/);
      assert.doesNotMatch(t.panel.text,/Сезон 7/);
    }
  }
});

test('film artwork needs a full window and independent support, with one photo until navigation',async()=>{
  for(const mode of ['poster','title','wiki','one clear','two clear','no clear','not supported','no vote',
    'one frame','dupes','conflict','competing show','competing caption','unknown hint','changed title',
    'wrong id','wrong year','bad year','bad link','no hint','untagged','series','nonfilm','object',
    'documentary','copy','expired','sequel','roman']){
    const t=tab();await t.click();
    const target=mode==='wiki'?'ruwiki-train:3456':mode==='bad link'?'../../secret':'tt6000001';
    const key=(mode==='series'?'series:':'movie:')+target;
    const hint={target_id:target,title:mode==='sequel'?'Adventure: Episode III - Summer':
        mode==='roman'?'Space Show III: The Apprentice':'Кино',year:1990,
      series_imdb_id:'tt1234567',season:7,episode:2,imdb_url:'https://example.invalid/'};
    for(let i=1;i<=5;i++){
      if(mode==='dupes')t.video.frame='same';
      const fields={reference:false,near_duplicate:mode==='copy'&&i===5,
        documentary_hint:mode==='documentary',nonfilm_hint:mode==='nonfilm',object_hint:mode==='object'};
      const n=mode==='one frame'?1:['two clear','one clear','expired'].includes(mode)?2:3;
      const visual=['poster','not supported'].includes(mode);
      if(i<=n){
        const check={key,hint:{...hint},clear:mode!=='no clear'&&(mode!=='one clear'||i===1),
          named:!visual&&mode!=='no vote',visual,supported:mode!=='not supported'};
        if(mode==='title'&&i>1)check.clear=false;
        if(mode==='unknown hint')check.hint.title='  ';
        if(mode==='changed title'&&i===2)check.hint.title='Подмена';
        if(mode==='wrong id'&&i===2)check.hint.target_id='tt0000001';
        if(mode==='wrong year'&&i===1)check.hint.year=1991;
        if(mode==='bad year')check.hint.year='2000 · другое';
        if(mode==='no hint'&&i===2)delete check.hint;
        if(mode==='untagged')check.named='true';
        fields.movie_check=check;
      }
      if(mode==='conflict'&&i>=4)fields.movie_check={key:'movie:tt6666666',clear:true,named:true};
      if(mode==='competing show')fields.series_check={key:'series:tt1111111',clear:true};
      if(mode==='competing caption'&&i===1)fields.printed_title='movie:tt5555555';
      await sample(t,i,fields);
      if(i<5)assert.ok(!t.control('hit')&&!t.control('reveal'),mode);
    }
    const pin=['poster','title','wiki'].includes(mode);
    const manual=['two clear','expired','sequel','roman'].includes(mode);
    assert.equal(Boolean(t.control('hit')),pin,mode);
    assert.equal(Boolean(t.control('reveal')),manual,mode);
    if(mode==='expired'){
      await sample(t,6,{reference:false});
      assert.ok(!t.control('reveal')&&!t.control('hit'));continue;
    }
    if(manual)await t.click('reveal');
    if(!pin&&!manual){assert.equal(t.photos.length,0);continue;}
    const title=mode==='sequel'?'Adventure':mode==='roman'?'Space Show':'Кино';
    assert.equal(t.control('title').text,title);
    assert.equal(t.photos.length,1);
    assert.equal(t.messages.at(-1).targetId,target);
    if(['wiki','sequel','roman'].includes(mode))assert.ok(!t.control('title').href);
    else assert.equal(t.control('title').href,'https://www.imdb.com/title/tt6000001/');
    assert.doesNotMatch(t.panel.text,/Сезон|Серия 2/);
    if(['sequel','roman'].includes(mode))assert.doesNotMatch(t.panel.text,/1990|III/);
    else assert.match(t.panel.text,/1990 · По кадрам и постеру/);
    if(mode==='two clear')assert.match(t.panel.text,/Догадка · сравните с фото/);
    for(let i=0;i<5;i++)await sample(t,8,{near_duplicate:true,reference:true});
    assert.equal(t.control('title').text,title);
    assert.equal(t.photos.length,1);
    t.visit('second');await t.advance(1100);
    assert.ok(!t.control('hit'));
  }
});

test('only corroborated movie pictures can resolve two unnamed weak show matches',async()=>{
  for(const mode of ['unconfirmed show','name','broad','any title','card','one clear film','weak film','two films']){
    const t=tab();await t.click();
    const series='series:tt0000201',key='movie:tt0000101';
    const hint={target_id:'tt0000101',title:'Фильм из каталога',year:1997};
    for(let i=1;i<=5;i++){
      const fields={reference:false};
      if(i===2||i===4||mode==='card'&&i===1){
        fields.scene_check={key:series,hint:{title:'Телешоу',target_id:'tt0000201',series_imdb_id:'tt0000201'},
          clear:i===2,named:mode==='name'&&i===2,supported:true};
      }
      if(mode==='broad'&&i===3)fields.series_check={key:series,clear:false};
      if(mode==='any title'&&i===1)fields.title_vote=series;
      if(i%2===1&&(mode!=='two films'||i!==3))fields.movie_check={key,hint,
        clear:mode!=='one clear film'||i===1,named:true,supported:mode!=='weak film'};
      await sample(t,i,fields);
    }
    if(mode==='unconfirmed show')assert.equal(t.control('title').text,'Фильм из каталога');
    else assert.ok(!t.control('hit'),mode);
  }
});

test('street footage can match a film in every plot and title ranking without being a film',async()=>{
  for (const mode of ['traffic','city','gallery','two','mixed','bad flag','copy','expired','locked']) {
    const t=tab();await t.click();
    const key='movie:tt3333333',hint={title:'Пример',target_id:'tt3333333',year:1993};
    for(let i=1;i<=5;i++){
      const street=mode==='bad flag'?'true':mode!=='locked'&&i<=(['two','mixed'].includes(mode)?2:3);
      const leader=mode!=='city'||i===3||i===5;
      const fields={street_hint:street,object_hint:mode==='mixed'&&i>=4,
        reference:mode==='copy',near_duplicate:mode==='copy',
        title_vote:key,title_hint:hint,title_check:{key,hint,clear:true},title_in_plots:true,
        title_plot_agree:leader};
      if(leader)fields.target_id=hint.target_id;
      if(mode==='gallery')fields.movie_check={key,hint,clear:true,named:true,supported:true};
      await sample(t,i,fields);
    }
    if(['two','mixed','bad flag','copy','locked'].includes(mode))assert.ok(t.control('hit'),mode);
    else assert.ok(!t.control('hit')&&!t.control('reveal')&&!t.photos.length,mode);
    if(mode==='expired'){
      await sample(t,6,{reference:false,target_id:hint.target_id,title_vote:key,
        title_plot_agree:true,title_in_plots:true});
      assert.ok(t.control('hit'));
    }
    if(mode==='locked'){
      const card=t.control('hit');
      for(let i=6;i<=10;i++)await sample(t,i,{street_hint:true});
      assert.equal(t.control('hit'),card);
    }
  }
});

test('three contrary checks outweigh a single weak still in the title fallback',async()=>{
  for(const mode of ['rival','paired','one backer','two opponents','mixed','clear still','other still','legacy']){
    const t=tab();await t.click();
    const key='movie:tt4444444', rival='movie:tt8888888';
    const hint={target_id:'tt4444444',title:'Пример'};
    for(let i=1;i<=5;i++){
      const second=mode==='mixed'&&i===4?'movie:tt1234567':rival;
      const checked=i===1||i===2||i===4&&mode!=='two opponents'?second:mode==='one backer'&&i===3?key:null;
      const fields={reference:i===2,title_vote:key,title_hint:hint};
      if(mode!=='legacy')fields.title_check=checked?{key:checked}:{};
      if(i===2)Object.assign(fields,{target_id:hint.target_id,still_vote:key,title_still_agree:true,
        clear_still:mode==='clear still'});
      if(i===5&&mode==='paired')fields.still_vote=key;
      if(i===5&&mode==='other still')fields.still_vote='series:tt5555555';
      await sample(t,i,fields);
    }
    const allow=!['rival','other still'].includes(mode);
    assert.equal(Boolean(t.control('hit')),allow,mode);
    assert.ok(!t.control('reveal'),mode);
  }
});

test('a series title suggestion cannot rely on narrow title checks alone',async()=>{
  for(const mode of ['title','fallback','other','supported','legacy','one vote','bad hint']){
    const t=tab();await t.click();
    const key='series:tt4444444',hint={target_id:'tt6666666',series_imdb_id:'tt4444444',title:'Пример'};
    for(let i=1;i<=5;i++){
      const fields={reference:false,scene_evaluated:mode!=='legacy',
        title_check:i<=4?{key,hint,clear:i===2}:{},
        title_vote:mode!=='fallback'&&i!==2?key:null,title_hint:hint};
      if(i===2)Object.assign(fields,{reference:true,still_vote:key,clear_still:true,
        target_scope:'episode',series_title:hint.title,series_imdb_id:hint.series_imdb_id});
      if(i===5&&mode==='other')fields.series_check={key:'series:tt5555555'};
      if(i===3&&mode==='supported')fields.series_vote=key;
      if(mode==='one vote'&&i>1)fields.title_check={};
      if(mode==='bad hint')fields.series_vote='movie:tt4444444';
      await sample(t,i,fields);
    }
    assert.ok(!t.control('hit'),mode);
    assert.equal(Boolean(t.control('reveal')),['supported','legacy'].includes(mode),mode);
  }
});

test('a show-level title guess keeps its series gallery and attribution, never an episode number',async()=>{
  for(const mode of ['title','fallback','episode','wrong show']){
    const t=tab();await t.click();
    const id='tt4444444',key='series:'+id;
    const hint={target_id:mode==='episode'?'tt7777777':id,series_imdb_id:mode==='wrong show'?'tt7777777':id,
      title:'Лес',tvmaze_show_id:3871};
    for(let i=1;i<=5;i++){
      await sample(t,i,{reference:false,scene_evaluated:true,series_vote:i===2?key:null,
        title_check:{key,hint,clear:i===2},title_hint:hint,title_vote:mode==='fallback'?null:key});
    }
    assert.ok(!t.control('hit'),mode);
    if(mode==='wrong show'){assert.ok(!t.control('reveal'));continue;}
    await t.click('reveal');
    assert.equal(t.messages.at(-1).targetId,hint.target_id);
    assert.match(t.panel.text,/Серия не определена/);
    if(mode==='episode')assert.ok(!t.control('source'));
    else {
      assert.equal(t.control('source').href,'https://www.tvmaze.com/shows/3871');
      t.photos.shift()({dataUrl:samplePhoto,count:3});
      await flush();
      await t.click('next');
      assert.equal(t.messages.at(-1).number,2);
      assert.equal(t.messages.at(-1).targetId,id);
    }
  }
});

test('a visual series agreement with a matching broad poster can resolve four moderate leads',async()=>{
  for(const mode of ['agree','three','weak','no gallery','wrong poster','one poster','wrong name','one model',
    'competing film','heading','few names','not clear','bad flag']){
    const t=tab();await t.click();
    const key='series:tt5555555',hint={title:'Верный сериал',series_imdb_id:'tt5555555',target_id:'tt5555555'};
    for(let i=1;i<=5;i++){
      const fields={reference:false,scene_evaluated:true};
      if(i>1 && !(mode==='three'&&i===5))fields.scene_check={
        key,hint,clear:false,supported:i===3||i===4&&mode!=='one model',
        visual:mode==='bad flag'?'true':mode!=='weak'&&i===3,named:i!==5||mode!=='few names'};
      if(i<=3&&mode!=='no gallery')fields.series_check={key,hint:{...hint},
        clear:i===2&&mode!=='not clear',poster:i===1||i===3&&mode!=='one poster'};
      if(i===3&&mode==='wrong poster')fields.series_check.hint.target_id='tt5555556';
      if(mode==='wrong name'&&fields.series_check)fields.series_check.hint.title='Другая запись';
      if(mode==='competing film'&&i<=2)fields.movie_check={key:'movie:tt4545454',named:true,clear:true};
      if(mode==='heading'&&i===4)fields.printed_title='movie:tt4545454';
      await sample(t,i,fields);
      if(i<5)assert.ok(!t.control('hit'),mode);
    }
    assert.equal(Boolean(t.control('hit')),mode==='agree',mode);
    if(mode==='agree'){
      assert.equal(t.control('title').text,'Верный сериал');
      assert.match(t.panel.text,/Серия не определена/);
      assert.equal(t.messages.at(-1).targetId,hint.target_id);
    }
  }
});

test('five moderate movie votes need agreement on independent title checks and the same cover',async()=>{
  for(const mode of ['agree','four','two checks','two unsupported','visual','bad hint','no check','title conflict',
    'wrong id','no check model','street','competing show','copy','same frame','mixed film']){
    const t=tab();await t.click();
    const key='movie:tt8000001',hint={target_id:'tt8000001',title:'Проверенный фильм',year:1994};
    for(let i=1;i<=5;i++){
      if(mode==='same frame')t.video.frame='same';
      const fields={reference:false,scene_evaluated:true,street_hint:mode==='street',
        near_duplicate:mode==='copy'&&i===5};
      if(i!==5||mode!=='four')fields.movie_check={key,hint:{...hint},named:mode!=='visual'||i!==2,
        clear:false,supported:mode!=='two unsupported'||i>2};
      if(mode==='bad hint'&&i===1)fields.movie_check.hint.year=1991;
      if(mode==='mixed film'&&i===4)fields.movie_check.key='movie:tt8000002';
      if(mode!=='no check model')fields.title_check=i<=(mode==='two checks'?2:3)&&mode!=='no check'?
        {key:mode==='wrong id'?'movie:tt8000002':key,hint,clear:false}:{};
      if(mode==='title conflict'&&i===3)fields.printed_title='movie:tt2222222';
      if(mode==='competing show'&&i<=3)fields.series_check={key:'series:tt2222222',clear:true};
      await sample(t,i,fields);
      if(i<5)assert.ok(!t.control('hit'),mode);
    }
    assert.equal(Boolean(t.control('hit')),mode==='agree',mode);
    if(mode==='agree'){
      assert.equal(t.control('title').text,hint.title);
      assert.match(t.panel.text,/По кадрам и постеру/);
      assert.equal(t.messages.at(-1).targetId,hint.target_id);
      await sample(t,6,{reference:true,near_duplicate:true});
      assert.equal(t.control('title').text,hint.title);
    }
  }
});

test('a joint poster and title lead needs distinct frames, a confirmed year and second-encoder support',async()=>{
  for(const mode of ['pin','five','no independent film','one clear','one encoder','bad clear','two strong',
    'weak pair','two different','rival strong','other movie','other show','one support','two clear',
    'invalid ID','other poster','year changes','name changes','missing year','invalid year','unbound',
    'wiki','old server','duplicate','copy','printed','street','object','documentary','nonfilm','overlay','expires']){
    const t=tab();await t.click();
    const target=mode==='wiki'?'ruwiki-train:14':'tt5555555';
    const hint={target_id:target,title:'Дальний берег',year:1998,url:'https://invalid.example/'};
    const key='movie:'+target;
    for(let i=1;i<=5;i++){
      if(mode==='duplicate')t.video.frame='same';
      const fields={reference:false,scene_evaluated:mode!=='old server',near_duplicate:mode==='copy'&&i===5,
        street_hint:mode==='street',object_hint:mode==='object',documentary_hint:mode==='documentary',
        nonfilm_hint:mode==='nonfilm'};
      const few=['two strong','weak pair','two different','one support','two clear','expires'].includes(mode);
      if(i<=(few?2:mode==='five'?5:4)){
        const pair={key,hint:{...hint},strong:true,clear:i<=(['two strong','one clear'].includes(mode)?1:2),
          supported:mode!=='one encoder'&&!(mode==='one support'&&i===2)};
        if(mode==='five')pair.clear=i<=3;
        if(mode==='weak pair'&&i===2)pair.strong=false;
        if(mode==='invalid ID')pair.key='movie:bad';
        if(mode==='two different'&&i===2)pair.key='movie:tt3333333';
        if(mode==='bad clear')pair.clear='yes';
        if(mode==='other poster'&&i===2)pair.hint.target_id='tt6666666';
        if(mode==='year changes'&&i===2)pair.hint.year=2001;
        if(mode==='missing year')delete pair.hint.year;
        if(mode==='invalid year')pair.hint.year='1998';
        if(mode==='name changes'&&i===3)pair.hint.title='Другая часть';
        if(mode==='unbound'&&i===4)delete pair.hint;
        fields.movie_pair=pair;
      }
      if(mode==='rival strong'&&i===5)fields.movie_pair={key:'movie:tt6666666',strong:true,clear:true};
      if(['pin','one clear','wiki','one encoder','year changes','old server'].includes(mode)&&i===4)
        fields.movie_check={key,hint,named:true,supported:true};
      if(mode==='other movie'&&i===3)fields.movie_check={key:'movie:tt9999999',named:true,clear:true};
      if(mode==='other show'&&i<=2)fields.scene_check={key:'series:tt5555566',named:true,clear:true};
      if(mode==='printed'&&i===1)fields.printed_title='movie:tt4444444';
      if(mode==='overlay'&&i===1)fields.series_strip='series:tt1234567';
      await sample(t,i,fields);
      if(i<5) assert.ok(!t.control('hit')&&!t.control('reveal'),mode);
    }
    const pin=['pin','five','wiki'].includes(mode);
    const guess=['two strong','one clear','no independent film','two clear','expires'].includes(mode);
    assert.equal(Boolean(t.control('hit')),pin,mode);
    assert.equal(Boolean(t.control('reveal')),guess,mode);
    if(mode==='expires'){
      await sample(t,6,{reference:false});
      assert.ok(!t.control('reveal')&&!t.control('hit'));
      continue;
    }
    if(guess)await t.click('reveal');
    if(pin||guess){
      assert.equal(t.control('title').text,hint.title);
      assert.match(t.panel.text,/1998/);
      assert.match(t.panel.text,/По названию и постеру/);
      assert.equal(t.messages.at(-1).targetId,target);
      assert.equal(t.control('title').href,mode==='wiki'?undefined:'https://www.imdb.com/title/tt5555555/');
      const card=t.control('hit');
      for(let j=0;j<7;j++)await sample(t,19);
      assert.equal(t.control('hit'),card);
    }else assert.equal(t.photos.length,0);
  }
});

test('a repeated still of a similar object yields to two distinct contrary film checks without naming either',async()=>{
  for(const mode of ['pilot','same shot','single','split','weak','unbound','no gallery','title',
    'near','own film','printed','bad identity','wrong year','late','expires']){
    const t=tab();await t.click();
    const key='movie:tt3333333',target_id='tt4444444',other='movie:'+target_id;
    const hint={target_id,title:'Другой фильм',year:1995};
    const blocked=['pilot','title','late','expires'].includes(mode);
    for(let i=1;i<=5;i++){
      const fields={target_id:key.slice(6),reference:true,still_vote:key,clear_still:true,
        title_vote:mode==='title'&&i===3?key:other,title_still_agree:mode==='title'&&i===3,
        scene_evaluated:mode!=='no gallery',near_duplicate:mode==='near'&&i===1};
      const frame=mode==='late'?i===3:i===2;
      if(i===1||frame&&mode!=='single'){
        const pair={key:other,hint:{...hint},strong:mode!=='weak',clear:true,supported:true};
        if(mode==='split'&&frame){pair.key='movie:tt7777777';pair.hint.target_id='tt7777777';}
        if(mode==='unbound')delete pair.hint;
        if(mode==='bad identity'&&frame)pair.hint.target_id='tt1111111';
        if(mode==='wrong year'&&frame)pair.hint.year=1997;
        fields.movie_pair=pair;
        if(i===1&&mode!=='late'||frame&&mode==='late')
          fields.movie_check={key:other,hint,named:true,clear:true,supported:true};
      }
      if(mode==='same shot'&&i===2)delete fields.movie_pair;
      if(mode==='own film'&&i===3)fields.movie_check={key,named:true,clear:true};
      if(mode==='printed'&&i===3)fields.printed_title=key;
      await sample(t,i,fields);
      if(blocked)assert.ok(!t.control('hit')&&!t.control('reveal'),mode+' '+i);
    }
    assert.equal(Boolean(t.control('hit')),!blocked,mode);
    if(mode==='expires'){
      await sample(t,6,{target_id:key.slice(6),reference:true,still_vote:key,clear_still:true});
      assert.ok(t.control('hit'));
    }
  }
});

test('a joint film with no second-encoder poster agreement normally requires a user request',async()=>{
  for(const mode of ['aligned','two titles','two pairs','one title','unclear','wrong id','other name',
    'wrong year','absent year','bad type','tv','opposite','family','duplicate','no pair','ordinary']){
    const t=tab();await t.click();
    const target_id='tt7777777',key='movie:'+target_id,hint={target_id,title:'Песочные часы',year:2013};
    for(let i=1;i<=5;i++){
      const fields={reference:false,scene_evaluated:true,nonfilm_hint:mode==='ordinary'};
      if(i<=(mode==='two pairs'?2:4)&&mode!=='no pair'){
        fields.movie_pair={key,hint,strong:true,supported:false,clear:mode!=='unclear'||i===1};
        if(mode==='family')fields.movie_pair.family='movie:tt5555555';
      }
      if(i<=(mode==='one title'?1:mode==='two titles'?2:3)){
        const check={key,hint:{...hint},clear:false};
        if(mode==='wrong id')check.hint.target_id='tt1111111';
        if(mode==='other name')check.hint.title='Подмена';
        if(mode==='wrong year')check.hint.year=2012;
        if(mode==='absent year')delete check.hint.year;
        if(mode==='bad type')check.hint.year='2013';
        fields.title_check=check;
      }
      if(mode==='tv'&&i<=2)fields.scene_check={key:'series:tt5555566',named:true,clear:true};
      if(mode==='opposite'&&i===5)fields.movie_check={key:'movie:tt4444444',named:true,clear:true};
      if(mode==='duplicate')t.video.frame='same';
      await sample(t,i,fields);
      assert.ok(!t.control('hit'),mode);
      if(i<5) assert.ok(!t.control('reveal'),mode);
    }
    const offer=mode==='aligned'||mode==='two titles';
    assert.equal(Boolean(t.control('reveal')),offer,mode);
    if(offer){
      await t.click('reveal');
      assert.match(t.panel.text,/Догадка · сравните с фото/);
      assert.equal(t.messages.at(-1).targetId,target_id);
    }
  }
});

test('titles can support a repeated poster lead across both catalogues without promoting weaker guesses',async()=>{
  for(const mode of ['unanimous','two checks','no separation','one gap','other lead','not all strong',
    'single clear','one shared vote','no shared vote','one title','weak rival','documentary']){
    const t=tab();await t.click();
    const target_id='tt3333333',key='movie:'+target_id,hint={target_id,title:'Граница',year:1992};
    const one=['single clear','one shared vote','no shared vote'].includes(mode);
    for(let i=1;i<=5;i++){
      const fields={reference:false,scene_evaluated:true,documentary_hint:mode==='documentary'};
      if(i<=(one?4:5))fields.movie_pair={key,hint,strong:i!==4||mode!=='not all strong',
        clear:i<=(one?1:4),ahead:mode!=='other lead'||i!==5,
        separated:i<=(mode==='one gap'?1:mode==='no separation'||one?0:2)};
      if(i<=(mode==='one title'?1:mode==='two checks'?2:3))fields.title_check={key,hint};
      if(one&&mode!=='no shared vote'&&i===(mode==='single clear'?1:2))fields.title_vote=key;
      if(mode==='weak rival'&&i===5)fields.movie_pair={key:'movie:tt4444444',strong:false};
      await sample(t,i,fields);
      if(i<5)assert.ok(!t.control('hit')&&!t.control('reveal'));
    }
    assert.equal(Boolean(t.control('hit')),mode==='unanimous',mode);
    assert.equal(Boolean(t.control('reveal')),
      !['unanimous','one shared vote','no shared vote','one title','documentary'].includes(mode),mode);
  }
});

test('a unanimous movie with its backdrop can beat two weak votes for a third title, never a clear one',async()=>{
  for(const mode of ['unanimous','rival still','clear pilot','third vote','no backdrop','show named',
    'one model','old server','other year','wrong owner','family','caption','nonfilm','few gaps',
    'clear poster','poster match','poster support','poster majority']){
    const t=tab();await t.click();
    const key='movie:tt3333333',hint={title:'Берег',target_id:'tt3333333',year:1993};
    const show='series:tt5555555',s={title:'Остров',target_id:'tt5555555',series_imdb_id:'tt5555555'};
    for(let i=1;i<=5;i++){
      const fields={reference:false,scene_evaluated:mode!=='old server',nonfilm_hint:mode==='nonfilm',
        movie_pair:{key,hint,strong:true,clear:true,ahead:true,separated:i<=(mode==='few gaps'?2:4),supported:true},
        movie_check:{key,hint,named:true,clear:true,supported:true,visual:mode!=='no backdrop'}};
      if(i===1||i>=4)fields.scene_check={key:show,hint:s,named:mode==='show named'&&i===1,
        clear:i>=4,supported:i>=4,visual:i>=4};
      if(i>=4||mode==='poster majority'&&i===2){
        fields.series_check={key:mode==='poster match'?show:'series:tt8888888',
          clear:mode==='clear poster',poster:mode==='poster support'};
      }
      if(i===1||i===4||mode==='third vote'&&i===3){
        const id=mode==='rival still'?s.target_id:'tt7777777';
        Object.assign(fields,{target_scope:'episode',series_title:'Короткий список',series_imdb_id:id,
          title_vote:'series:'+id,still_vote:'series:'+id,title_still_agree:true,reference:true,
          clear_still:mode==='clear pilot'&&i===4});
      }
      if(i===3&&mode==='one model')fields.movie_pair.supported=false;
      if(i===5&&mode==='other year')fields.movie_pair.hint={...hint,year:1994};
      if(i===1&&mode==='wrong owner')fields.movie_check.hint={...hint,target_id:s.target_id};
      if(i===3&&mode==='family')fields.movie_pair.family=key;
      if(i===3&&mode==='caption')fields.series_strip=show;
      await sample(t,i,fields);
      if(i<5)assert.notEqual(t.control('title')?.text,hint.title);
    }
    if(mode==='unanimous'){
      assert.equal(t.control('title')?.text,hint.title);
      assert.match(t.panel.text,/Версия до конца ролика.*1993/s);
      assert.equal(t.messages.at(-1).targetId,hint.target_id);
      await sample(t,6,{reference:false});
      assert.equal(t.control('title')?.text,hint.title);
    }else{
      if(t.control('reveal'))await t.click('reveal');
      assert.notEqual(t.control('title')?.text,hint.title,mode);
    }
  }
});

test('a name-only TV lead yields to a supported film only on request, never to an unverified hint',async()=>{
  for(const mode of ['guess','same shot','wrong year','weak','one check','other film','no advantage',
    'different pair','name votes','show art','show support','show still','family','heading','copy','expired']){
    const t=tab();await t.click();
    const key='movie:tt3333333',hint={title:'Озеро',target_id:'tt3333333',year:1998};
    const show='series:tt5555555',s={title:'Парк',target_id:'tt5555555',series_imdb_id:'tt5555555'};
    for(let i=1;i<=5;i++){
      const fields={reference:false,scene_evaluated:true};
      if(i!==3){
        fields.scene_check={key:show,hint:s,clear:i===2,named:true,
          supported:mode==='show support'&&i===1,visual:mode==='show still'&&i===2};
        fields.movie_pair={key,hint,strong:true,clear:i!==4,supported:i!==4,ahead:i===2&&mode!=='no advantage'};
      }
      if(i===1||i===2&&mode!=='one check')fields.movie_check={key,hint,clear:true,named:true,supported:true};
      if(i===5||mode==='name votes'&&i===1)fields.scene_title=show;
      if(i===2&&mode==='wrong year')fields.movie_check.hint={...hint,year:2001};
      if(i===5&&mode==='weak')fields.movie_pair.strong=false;
      if(i===2&&mode==='family')fields.movie_pair.franchise='Цикл';
      if(i===5&&mode==='different pair')fields.movie_pair.key='movie:tt4444444';
      if(i===3&&mode==='other film')fields.movie_check={key:'movie:tt4444444',named:true};
      if(i===4&&mode==='show art')fields.series_check={key:show,hint:s};
      if(i===4&&mode==='heading')fields.series_strip=show;
      if(i===3&&mode==='copy')fields.near_duplicate=true;
      if(mode==='same shot')t.video.frame='same';
      await sample(t,i,fields);
    }
    if(mode==='expired'){
      assert.ok(t.control('reveal')&&!t.control('hit'));
      t.visit('other');await t.advance(420);
      assert.ok(!t.control('reveal')&&!t.control('hit'));
      continue;
    }
    if(mode==='guess')assert.ok(t.control('reveal')&&!t.control('hit'));
    if(t.control('reveal'))await t.click('reveal');
    assert.equal(t.control('title')?.text===hint.title,mode==='guess',mode);
    if(mode==='guess'){
      assert.match(t.panel.text,/Догадка.*1998/s);
      assert.equal(t.messages.at(-1).targetId,hint.target_id);
    }
  }
});

test('only cross-gallery leads with two confirmed photos can resolve a visual film and TV collision',async()=>{
  for(const mode of ['film','close','two','tied','one backdrop','rival','different year','no date','show posters',
    'show title','caption','legacy','family','no separation','weak conflicts','one encoder']){
    const t=tab();await t.click();
    const key='movie:tt3333333',hint={title:'Весна',target_id:'tt3333333',year:1993};
    const show='series:tt5555555',s={title:'Апрель',target_id:'tt5555555',series_imdb_id:'tt5555555'};
    for(let i=1;i<=5;i++){
      const fields={reference:false,scene_evaluated:mode!=='legacy',
        scene_check:{key:show,hint:s,named:true,clear:i!==4,supported:i!==3,visual:i===1||i===5},
        scene_context:show,scene_title:show};
      if(i%2===1){
        fields.movie_pair={key,hint:{...hint},strong:true,clear:true,ahead:true,separated:i===1,supported:i!==3};
        const pair=fields.movie_pair;
        if(mode==='close'&&i===5)pair.clear=false;
        if(mode==='two'&&i===3)delete fields.movie_pair;
        if(mode==='tied'&&i===3)pair.ahead=false;
        if(mode==='different year'&&i===3)pair.hint.year=2001;
        if(mode==='no date'&&i===3)delete pair.hint.year;
        if(mode==='one encoder')pair.supported=false;
        if(mode==='no separation')pair.separated=false;
        if(mode==='family')pair.family=key;
        if(i!==3)fields.movie_check={key,hint,clear:true,supported:true,named:true,visual:mode!=='one backdrop'||i===5};
      }
      if(i===2&&['rival','weak conflicts'].includes(mode))
        fields.movie_pair={key:'movie:tt9999999',strong:mode==='rival'};
      if(i===2&&mode==='caption')fields.series_strip=show;
      if(mode==='show posters'&&i>=4)fields.series_check={key:show,hint:s};
      if(mode==='show title'&&i===4)fields.title_vote=show;
      await sample(t,i,fields);
      if(i<5)assert.ok(!t.control('hit'),mode);
    }
    const win=mode==='film'||mode==='weak conflicts';
    assert.equal(t.control('title').text,win?hint.title:s.title,mode);
    assert.equal(t.messages.at(-1).targetId,win?hint.target_id:s.target_id,mode);
    if(win)assert.match(t.panel.text,/1993.*По названию и постеру/s);
  }
});

test('a visual series neighbour without title evidence yields only to a full cross-encoder movie lead',async()=>{
  for(const mode of ['unanimous','pilot series','one named show','title evidence','four only','narrow','unconfirmed','two checks',
    'one clear','inconsistent','object','nonfilm','film rival']){
    const t=tab();await t.click();
    const key='movie:tt3333333',hint={title:'Весна',target_id:'tt3333333',year:1993};
    const show='series:tt5555555',s={title:'Апрель',target_id:'tt5555555',series_imdb_id:'tt5555555'};
    for(let i=1;i<=5;i++){
      const fields={reference:false,scene_evaluated:true,object_hint:mode==='object',nonfilm_hint:mode==='nonfilm',
        scene_check:{key:show,hint:s,named:mode==='one named show'&&i===5,clear:true,supported:i===1||i>=4,visual:i>=4},
        movie_pair:{key,hint,strong:true,clear:true,ahead:true,separated:mode!=='narrow'||i!==2,
          supported:mode!=='unconfirmed'||i!==3}};
      if(i===1||i===4||i===5&&mode!=='two checks')
        fields.movie_check={key,hint,named:true,supported:true,clear:i===1||i===4&&mode!=='one clear'};
      if(i===2&&mode==='title evidence')fields.scene_title=show;
      if(mode==='pilot series')Object.assign(fields,{series_imdb_id:'tt9999999',series_title:'Не тот сериал',
        target_scope:'episode',clear_still:true,reference:true,still_vote:'series:tt9999999'});
      if(i===2&&mode==='four only')delete fields.movie_pair;
      if(i===5&&mode==='inconsistent')fields.movie_pair.hint={...hint,year:1994};
      if(i===2&&mode==='film rival')fields.movie_check={key:'movie:tt5555444',clear:true,named:true};
      await sample(t,i,fields);
      if(i<5)assert.ok(!t.control('hit'),mode);
    }
    if(mode==='unanimous'||mode==='pilot series'){
      assert.equal(t.control('title').text,hint.title);
      assert.equal(t.messages.at(-1).targetId,hint.target_id);
      assert.match(t.panel.text,/Версия до конца ролика/);
    }else{
      assert.notEqual(t.control('title')?.text,hint.title,mode);
      if(t.control('reveal')){
        await t.click('reveal');
        assert.notEqual(t.control('title')?.text,hint.title,mode);
      }
    }
  }
});

test('two related title leaders and three consistent frames allow an undated family example on request',async()=>{
  for(const mode of ['base','mixed','only two','rival family','rival film','rival show','bad base','bad year',
    'weak neighbours','two scenes','two posters','same show',
    'missing base','name changes','old server','printed','street','stale','repeat']){
    const t=tab();await t.click();
    const key='movie:ruwiki-train:71',base={title:'Берег',target_id:'ruwiki-train:71',year:1990};
    for(let i=1;i<=5;i++){
      if(mode==='repeat')t.video.frame='same';
      const fields={scene_evaluated:mode!=='old server',reference:false,street_hint:mode==='street'};
      if(i<=(mode==='only two'?2:3)){
        const later=i===2&&['mixed','bad year'].includes(mode);
        const hint=later?{title:'Берег II',target_id:'tt4321432',year:mode==='bad year'?1982:1992}:{...base};
        const pair={key:'movie:'+hint.target_id,hint,family:key,base:{...base},strong:i===1};
        if(mode==='rival family'&&i===3)pair.family='movie:tt7654321';
        if(mode==='bad base'&&i===3)pair.base.target_id='tt1234567';
        if(mode==='missing base'&&i===1)delete pair.base;
        if(mode==='name changes'&&i===2)pair.base.title='Другая часть';
        fields.movie_pair=pair;
      }
      if(mode==='rival film'&&i===5)fields.movie_pair={key:'movie:tt1111111',strong:true};
      if(mode==='rival show'&&i===2)fields.scene_check={key:'series:tt9876543',named:true};
      if(mode==='two scenes'&&i<3||['weak neighbours','same show'].includes(mode)&&i===1)
        fields.scene_check={key:'series:tt9876543'};
      if(mode==='two posters'&&i<3||['weak neighbours','same show'].includes(mode)&&i===2)
        fields.series_check={key:mode==='weak neighbours'?'series:tt1234567':'series:tt9876543'};
      if(mode==='printed'&&i===4)fields.printed_title='movie:tt7654321';
      await sample(t,i,fields);
      assert.ok(!t.control('hit'),mode);
      if(i<5)assert.ok(!t.control('reveal'),mode);
    }
    assert.equal(Boolean(t.control('reveal')),['base','mixed','stale','weak neighbours'].includes(mode),mode);
    if(mode==='stale'){
      await sample(t,6,{reference:false});
      assert.ok(!t.control('reveal'));
    }else if(t.control('reveal')){
      await t.click('reveal');
      assert.equal(t.control('title').text,base.title);
      assert.equal(t.messages.at(-1).targetId,base.target_id);
      assert.match(t.panel.text,/Франшиза/);
      assert.doesNotMatch(t.panel.text,/1990|1992|Берег II/);
      assert.ok(!t.control('title').href);
    }
  }
});

test('a weak pilot film does not defeat a conflicting repeated movie name or promote it without support',async()=>{
  for(const mode of ['split','two titles','lead still','lead name','legacy','verified','expires']){
    const t=tab();await t.click();
    const lead='movie:tt1111111',other='movie:tt2222222';
    for(let i=1;i<=5;i++){
      const fields={target_id:i===4?'tt2222222':'tt1111111',scene_evaluated:mode!=='legacy',
        title_check:i<=2?{key:'series:tt4444444'}:{},
        title_vote:i>=(mode==='two titles'?4:3)?other:'series:tt4444444'};
      if(i===1&&mode==='lead still')fields.still_vote=lead;
      if(i===1&&mode==='lead name')fields.title_vote=lead;
      if(i===5&&mode==='verified')fields.movie_check={key:lead};
      await sample(t,i,fields);
    }
    assert.ok(!t.control('hit'),mode);
    assert.equal(Boolean(t.control('reveal')),!['split','expires'].includes(mode),mode);
    if(mode==='expires'){
      await sample(t,6,{target_id:'tt1111111',title_vote:lead,scene_evaluated:true});
      assert.ok(t.control('reveal'));
    }
  }
});

test('a coherent film family can be suggested, but never overrides a confirmed series or asserts the part',async()=>{
  for(const mode of ['agree','ambiguous scene','verified series','missing check','no broad film','three shots','competitor']){
    const t=tab();await t.click();
    const hint={title:'Far Away: Episode IV - Summer',target_id:'tt9876543',year:1973};
    const key='movie:'+hint.target_id, series='series:tt2222222';
    for(let i=1;i<=5;i++){
      const fields={reference:false,scene_evaluated:true};
      if(i<=(mode==='three shots'?3:5))fields.movie_pair={key,hint,clear:i>=4,strong:i>=2,supported:i===4};
      if(i===4){
        fields.title_vote=key;
        if(mode!=='missing check')fields.title_check={key,hint};
        if(mode!=='no broad film')fields.movie_check={key,hint,clear:true,named:true,supported:true};
      }
      if(mode==='competitor'&&i<4)fields.series_check={key:series,clear:true};
      if(mode==='verified series'||mode==='ambiguous scene'&&[2,4].includes(i))
        fields.scene_check={key:series,clear:i===4,named:true,
          hint:{target_id:'tt2222222',series_imdb_id:'tt2222222',title:'Другой сериал'}};
      await sample(t,i,fields);
    }
    if(mode==='verified series'){
      assert.equal(t.control('title').text,'Другой сериал');
      continue;
    }
    assert.ok(!t.control('hit'),mode);
    assert.equal(Boolean(t.control('reveal')),['agree','ambiguous scene'].includes(mode),mode);
    if(t.control('reveal')){
      await t.click('reveal');
      assert.equal(t.control('title').text,'Far Away');
      assert.match(t.panel.text,/Франшиза/);
      assert.doesNotMatch(t.panel.text,/1973|Episode/);
      assert.ok(!t.control('title').href);
    }
  }
});

test('a pictured plot is still a weak guess when the wider galleries have no visual support',async()=>{
  for(const mode of ['absent','other','agree','legacy','two checks','still']){
    const t=tab();await t.click();
    const key='movie:ruwiki-train:15';
    for(let i=1;i<=5;i++){
      const fields={reference:mode==='still'&&i===3,
        scene_evaluated:mode!=='legacy'&&(mode!=='two checks'||i<3)};
      if(i===2&&mode==='agree')fields.movie_check={key,named:true};
      if(i===2&&mode==='other')fields.movie_check={key:'movie:tt9999999',named:true};
      await sample(t,i<=3?15:i,fields);
    }
    assert.ok(!t.control('hit'),mode);
    assert.equal(Boolean(t.control('reveal')),!['absent','other'].includes(mode),mode);
  }
});

test('a scene-only TV match waits when the smaller encoder consistently favours a film',async()=>{
  for(const mode of ['split','two','unclear','no overlap','two visual','broad','expired','another film','unchecked']){
    const t=tab();await t.click();
    const key='series:tt5555555',movie='movie:tt3333333';
    const hint={target_id:'tt5555555',series_imdb_id:'tt5555555',title:'Сериал из той же вселенной'};
    for(let i=1;i<=5;i++){
      const fields={reference:false,scene_evaluated:mode!=='unchecked',scene_title:key,
        scene_check:{key,named:true,clear:true,supported:i===1||mode==='two visual'&&i===3,hint}};
      if(i<=(mode==='two'?2:3)){
        fields.title_check={key:mode==='another film'&&i===2?'movie:tt4444444':movie,clear:i===1&&mode!=='unclear'};
        if(i<=2&&mode!=='no overlap')fields.title_vote=movie;
      }
      if(mode==='broad'&&i===2)fields.series_check={key,clear:true};
      await sample(t,i,fields);
      if(i<4)assert.ok(!t.control('hit'),mode);
    }
    assert.equal(Boolean(t.control('hit')),!['split','expired'].includes(mode),mode);
    assert.ok(!t.control('reveal'),mode);
    if(mode==='expired'){
      await sample(t,6,{reference:false,scene_evaluated:true,scene_title:key,
        scene_check:{key,named:true,clear:true,hint}});
      assert.equal(t.control('title').text,hint.title);
    }
  }
});

test('an optional show guess cannot ignore three matching titles and stills for a competing series',async()=>{
  for(const mode of ['split','two','corroborated','no still','legacy','different rivals','no title']){
    const t=tab();await t.click();
    const key='series:tt2222222',rival='series:tt3333333';
    const hint={target_id:'tt2222222',series_imdb_id:'tt2222222',title:'Сериал'};
    for(let i=1;i<=5;i++){
      const fields={reference:false,scene_evaluated:mode!=='legacy',series_vote:key,
        title_check:{key:i===2?rival:key,clear:i===5,hint}};
      if(i<=(mode==='two'?2:3)){
        const other=mode==='different rivals'&&i===1?'series:tt4444444':rival;
        if(mode!=='no still')fields.still_vote=other;
        if(mode!=='no title')fields.title_vote=other;
      }else fields.title_vote=key;
      if(mode==='corroborated'&&i===3)fields.series_check={key,clear:true};
      await sample(t,i,fields);
    }
    assert.ok(!t.control('hit'),mode);
    assert.equal(Boolean(t.control('reveal')),mode!=='split',mode);
  }
});

test('a shared series title needs four clear scene matches plus independent still and name evidence',async()=>{
  for(const mode of ['match','three','one visual','one title','other gallery','film','weak','one check',
                     'one strong film','no image','same frame','other title','wrong kind','no gallery']){
    const t=tab();await t.click();
    const key='series:tt5555555',hint={target_id:'tt5555555',series_imdb_id:'tt5555555',title:'Комедия'};
    for(let i=1;i<=4;i++){
      if(mode==='same frame')t.video.frame='same';
      const visual=i===1||i===2&&mode!=='one visual';
      const fields={reference:false,scene_evaluated:mode!=='no gallery',
        scene_check:{key,clear:i!==3||mode!=='weak',supported:visual,visual,hint:mode==='no image'?null:hint}};
      if(i!==3){
        fields.series_vote=mode==='other gallery'&&i===4?'series:tt1111111':key;
        fields.title_vote=mode==='one title'&&i!==1?null:key;
        fields.title_check={key:mode==='wrong kind'?'movie:tt5555555':key,clear:i===2||i===4&&mode!=='one check'};
      }
      if(mode==='three'&&i===4)delete fields.scene_check;
      if(mode==='film'&&i===3)fields.movie_check={key:'movie:tt4444444',clear:true};
      if(mode==='one strong film'&&i===4)fields.movie_pair={key:'movie:tt4444444',strong:true};
      if(mode==='other title'&&i===1)fields.series_strip='series:tt3333333';
      await sample(t,i,fields);
      if(i<4)assert.ok(!t.control('hit'),mode);
    }
    assert.equal(Boolean(t.control('hit')),['match','one strong film'].includes(mode),mode);
    if(t.control('hit'))assert.match(t.panel.text,/Серия не определена/);
  }
});

test('a disputed named spin-off can only suggest its verified franchise with an example poster',async()=>{
  for(const mode of ['family','missing','disagree','weak','one short','same','url','film','caption','wrong owner','legacy']){
    const t=tab();await t.click();
    const key='series:tt5555555',movie='movie:tt3333333';
    const hint={target_id:'tt5555555',series_imdb_id:'tt5555555',title:'Другой рассказ',tvmaze_show_id:21};
    for(let i=1;i<=5;i++){
      const scene={key,hint,franchise:'Книга',named:true,clear:i<=(mode==='weak'?2:4)};
      const fields={reference:false,scene_evaluated:mode!=='legacy',
        scene_title:mode==='one short'&&i>3?null:key,scene_check:scene,
        title_check:{key:movie,clear:true},title_vote:movie};
      if(mode==='missing'&&i===5)delete scene.franchise;
      if(mode==='disagree'&&i===4)scene.franchise='Иная история';
      if(mode==='same')scene.franchise=hint.title;
      if(mode==='url')scene.franchise='https://invalid.test';
      if(mode==='film'&&i===5)fields.movie_check={key:movie,clear:true};
      if(mode==='caption'&&i===1)fields.printed_title=movie;
      if(mode==='wrong owner'&&i===2)scene.hint={...hint,target_id:'tt7777777'};
      await sample(t,i,fields);
      if(i<5&&mode!=='legacy')assert.ok(!t.control('hit')&&!t.control('reveal'),mode);
    }
    if(mode==='legacy')continue;
    assert.ok(!t.control('hit'),mode);
    assert.equal(Boolean(t.control('reveal')),mode==='family',mode);
    if(mode==='family'){
      await t.click('reveal');
      assert.equal(t.control('title').text,'Книга');
      assert.equal(t.control('title').href,undefined);
      assert.equal(t.control('source').href,'https://www.tvmaze.com/shows/21');
      assert.equal(t.messages.at(-1).targetId,hint.target_id);
      assert.match(t.panel.text,/Франшиза.*пример.*Другой рассказ/i);
      assert.doesNotMatch(t.panel.text,/Серия не определена/);
      t.photos.shift()({dataUrl:samplePhoto,count:3});
      await flush();
      assert.match(t.control('photo').alt,/Другой рассказ/);
      assert.ok(!t.control('gallery'));
    }
  }
});

test('a consistently pictured film family can displace an unnamed cartoon guess without asserting a sequel',async()=>{
  for(const mode of ['family','no metadata','conflict','one pair','no margin','weak','named','mismatched',
      'one photo','wrong year','conflicting caption','another film','same','documentary',
      'one narrow rival','clear rival','matching still','two narrow rivals']){
    const t=tab();await t.click();
    const key='movie:tt5555555',show='series:tt1111111';
    const hint={title:'Выдумка. Возвращение',target_id:'tt5555555',year:1997};
    const art={title:'Мультсериал',target_id:'tt1111111',series_imdb_id:'tt1111111'};
    for(let i=1;i<=5;i++){
      const family=mode==='same'?hint.title:mode==='no metadata'?undefined:'Выдумка';
      const fields={reference:false,scene_evaluated:true,documentary_hint:mode==='documentary',
        movie_pair:{key,hint,franchise:family,strong:i===1||i===3&&mode!=='one pair',clear:i===3,
          supported:mode!=='one photo'||i===2,ahead:i%2===1,separated:i%2===1&&mode!=='no margin'}};
      if(i>=2)fields.scene_check={key:show,hint:art,clear:i!==3,named:mode==='named',supported:true,visual:i===2||i===5};
      if(i%2===1)fields.movie_check={key,hint,named:true,supported:true,clear:i>1&&mode!=='weak',franchise:family};
      if(i===5&&mode==='conflict')fields.movie_check.franchise='Другое';
      if(i===4&&mode==='wrong year')fields.movie_pair.hint={...hint,year:1998};
      if(i===1&&mode==='mismatched')fields.movie_check.hint={...hint,target_id:'tt2222222'};
      if(i===2&&mode==='conflicting caption')fields.series_strip='series:tt3333333';
      if(i===3&&mode==='another film')fields.movie_pair.key='movie:tt3333333';
      if(i===2&&['one narrow rival','clear rival','matching still','two narrow rivals'].includes(mode)||
          mode==='two narrow rivals'&&i===4){
        const id=mode==='matching still'?'tt1111111':'tt9999999';
        Object.assign(fields,{target_scope:'episode',series_title:'Короткий список',series_imdb_id:id,
          title_vote:'series:'+id,still_vote:'series:'+id,title_still_agree:true,reference:true,
          clear_still:mode==='clear rival'});
      }
      await sample(t,i,fields);
    }
    if(t.control('reveal'))await t.click('reveal');
    assert.equal(t.control('title')?.text==='Выдумка',['family','one narrow rival'].includes(mode),mode);
    if(['family','no metadata','conflict','same'].includes(mode))assert.doesNotMatch(t.panel.text,/Мультсериал/,mode);
    assert.doesNotMatch(t.panel.text,/1997/,mode);
    if(mode==='family'){
      assert.match(t.panel.text,/Догадка.*Франшиза.*пример.*Выдумка. Возвращение/i);
      assert.equal(t.control('title').href,undefined);
      assert.equal(t.messages.at(-1).targetId,hint.target_id);
    }
  }
});

test('four unique frames can offer a named show on request when a fifth exposure was a duplicate',async()=>{
  for(const mode of ['yes','weak','two','one name','no gallery','no visual','no margin','caption','other scene',
    'other title','wrong key','legacy','movie','copy','same frame','nonfilm']){
    const t=tab();t.video.frame='same';await t.click();
    const key='series:tt5555555',hint={title:'Переезд',target_id:'tt5555555',series_imdb_id:'tt5555555'};
    for(let i=1;i<=5;i++){
      t.video.frame=mode==='same frame'||i===1||i===5?'same':String(i);
      const fields={reference:false,scene_evaluated:mode!=='legacy',
        near_duplicate:mode==='copy'&&i===2,nonfilm_hint:mode==='nonfilm'};
      if(i<=(mode==='two'?2:3)){
        fields.scene_check={key,hint,clear:i===1||i===3&&mode!=='weak',named:i===2||mode!=='one name',
          supported:i===1,visual:mode!=='no visual'&&i===1};
        fields.title_check={key,clear:i===1&&mode!=='no margin'};
        if(mode!=='no gallery'&&i!==2)fields.series_vote=key;
        fields.scene_title=mode==='wrong key'&&i===2?'series:tt3333333':key;
      }
      if(i===4){
        if(mode==='movie')fields.movie_check={key:'movie:tt2222222',clear:true};
        if(mode==='other scene')fields.scene_check={key:'series:tt3333333',clear:true};
        if(mode==='other title')fields.series_check={key:'series:tt3333333'};
        if(mode==='caption')fields.printed_title='movie:tt1111111';
      }
      await sample(t,i,fields);
      if(i<4)assert.ok(!t.control('reveal')&&!t.control('hit'),mode);
    }
    assert.ok(!t.control('hit'),mode);
    assert.equal(Boolean(t.control('reveal')),mode==='yes',mode);
    if(mode==='yes'){
      await t.click('reveal');
      assert.equal(t.control('title').text,'Переезд');
      assert.match(t.panel.text,/Догадка.*Серия не определена/);
    }
  }
});

test('a show poster links to the catalogue only with one consistent integer owner',async()=>{
  for(const id of [42,0,-1,'42',1.25,1e30,'//example.invalid/',undefined,'conflict']){
    const t=tab();await t.click();
    const key='series:tt5555555';
    for(let i=1;i<=5;i++){
      const hint={title:'Проверка',target_id:'tt5555555',series_imdb_id:'tt5555555',
        tvmaze_show_id:id==='conflict'?(i===2?43:42):id,url:'https://example.invalid/'};
      await sample(t,i,{reference:false,scene_check:{key,named:true,hint,clear:i===2}});
    }
    assert.equal(t.control('title').text,'Проверка');
    assert.match(t.panel.text,/Серия не определена/);
    if(id===42){
      assert.equal(t.control('source').href,'https://www.tvmaze.com/shows/42');
      assert.equal(t.control('source').target,'_blank');
      assert.equal(t.control('source').rel,'noopener noreferrer');
      assert.match(t.control('source').text,/TVmaze/);
    }else assert.ok(!t.control('source'),String(id));
  }
});

test('a repeated small-list winner must survive the wider scene and title check',async()=>{
  for(const mode of ['only narrow','one gallery','split scenes','strong scene','broad','two gallery',
    'one scene','two narrow','copy','legacy','conflicting strip','competing show']){
    const t=tab();await t.click();
    const key='series:tt2222222',rival='series:tt3333333';
    const title_hint={target_id:'tt5555555',series_imdb_id:'tt2222222',title:'Старый сериал'};
    for(let i=1;i<=5;i++){
      const fields={...title_hint,target_scope:'episode',series_title:title_hint.title,
        thumbnail:true,reference:true,still_vote:key,clear_still:true,title_vote:key,
        title_check:{key,clear:true,hint:title_hint},title_hint,title_still_agree:true,
        scene_evaluated:mode!=='legacy',near_duplicate:mode==='copy'&&i===1};
      if(i===1&&['one gallery','two gallery','conflicting strip'].includes(mode)||
          mode==='two gallery'&&i===3)fields.series_vote=key;
      if(mode==='broad'&&i===2)fields.series_check={key};
      if(mode==='two narrow'&&i>2)fields.title_check={};
      if(mode==='one scene'&&i===3)fields.scene_check={key,named:true};
      if(['split scenes','strong scene'].includes(mode)){
        if(i<=2)fields.scene_check={key:rival,supported:true};
        if(i>=4)fields.scene_check={key,named:true,clear:mode==='strong scene'&&i===4};
      }
      if(mode==='competing show'&&i<3)fields.scene_check={key:rival,named:true};
      if(mode==='conflicting strip'&&i>=2)fields.series_strip=rival;
      await sample(t,i,fields);
      if(mode==='one gallery')assert.ok(!t.control('hit'),mode);
      if(['only narrow','split scenes','conflicting strip','competing show'].includes(mode))
        assert.ok(!t.control('hit')&&!t.control('reveal'),mode);
    }
    const ok=['strong scene','broad','two gallery','one scene','copy','legacy'].includes(mode);
    assert.equal(Boolean(t.control('hit')),ok,mode);
    if(mode==='one gallery')assert.ok(t.control('reveal'),mode);
  }
});

test('a repeated printed show with three consistent named scenes needs both visual encoders',async()=>{
  for(const mode of ['both','one model','no visual lead','no name','few shots','two labels',
    'wrong label','strong film','wrong poster','different show','same frame','nonfilm']){
    const t=tab();await t.click();
    const key='series:tt5555555',hint={title:'New Adventure',target_id:'tt5555555',series_imdb_id:'tt5555555'};
    for(let i=1;i<=5;i++){
      if(mode==='same frame')t.video.frame='same';
      const fields={reference:false,scene_evaluated:true,nonfilm_hint:mode==='nonfilm'};
      if(i>=(mode==='two labels'?4:2))fields.series_strip=mode==='wrong label'&&i===5?'series:tt9999999':key;
      if(i<3||i===5&&mode!=='few shots')fields.scene_check={
        key,hint:mode==='wrong poster'&&i===2?{...hint,target_id:'tt1111111'}:hint,
        named:i!==1||mode!=='no name',visual:mode!=='no visual lead'&&i===2,
        supported:mode!=='one model'&&i===2};
      if(mode==='strong film'&&i>=4)fields.movie_check={key:'movie:tt3333333',named:true,clear:true};
      if(mode==='different show'&&i===4)fields.scene_check={key:'series:tt3333333',named:true,clear:true};
      await sample(t,i,fields);
      if(i<5)assert.ok(!t.control('hit'),mode);
    }
    assert.equal(Boolean(t.control('hit')),mode==='both',mode);
    if(mode==='both')assert.match(t.panel.text,/Название и кадры сериала/);
  }
});

test('two clear and one further matching scene from both encoders can identify an unnamed show',async()=>{
  for(const mode of ['confirmed','no visual','single clear','single model','other clear',
    'other name','other film','no image','same frame','wrong flag']){
    const t=tab();await t.click();
    const key='series:tt5555555',hint={title:'Окна',target_id:'tt5555555',series_imdb_id:'tt5555555'};
    for(let i=1;i<=5;i++){
      if(mode==='same frame')t.video.frame='same';
      const fields={reference:false,scene_evaluated:true};
      if(i%2===1)fields.scene_check={key,hint:mode==='no image'?null:hint,
          clear:i===1||i===5&&mode!=='single clear',supported:i!==3||mode!=='single model',
          visual:mode==='wrong flag'?'true':mode!=='no visual'&&i===1};
      if(i===2)fields.scene_check={key:'series:tt1111111',clear:mode==='other clear',named:mode==='other name'};
      if(mode==='other film'&&i===4)fields.movie_check={key:'movie:tt3333333',named:true,clear:true};
      await sample(t,i,fields);
      if(i<5)assert.ok(!t.control('hit'));
    }
    assert.equal(Boolean(t.control('hit')),mode==='confirmed',mode);
  }
});

test('a repeated wider title can support an independent image but can never suggest a show alone',async()=>{
  for(const mode of ['one scene','two strong','rival weak','rival clear','rival named','no votes',
    'no name','weak','two titles','bad key','nonfilm','without gallery','mixed names','conflicting title',
    'competing film','no hint','heading','same frame','one rival','wrong owner','bad type']){
    const t=tab();await t.click();
    const key='series:tt5555555',hint={title:'Другое шоу',target_id:'tt5555555',series_imdb_id:'tt5555555'};
    const other='series:tt8888888';
    for(let i=1;i<=5;i++){
      if(mode==='same frame')t.video.frame='same';
      const fields={reference:false,scene_evaluated:mode!=='without gallery',nonfilm_hint:mode==='nonfilm'};
      const doubled=['two strong','rival weak','rival clear','rival named','wrong owner'].includes(mode);
      if(i<= (mode==='two titles'?2:doubled?4:3))fields.scene_title=mode==='bad key'?'movie:tt5555555':key;
      if(mode==='mixed names'&&i===3||mode==='one rival'&&i===4)fields.scene_title=other;
      if(mode==='conflicting title'&&i<3)fields.series_check={key:other};
      if(mode==='competing film'&&i===4)fields.movie_check={key:'movie:tt3333333',clear:true,named:true};
      if(mode==='heading'&&i===4)fields.series_strip=other;
      if(mode!=='no votes'&&(i===1||i===2&&doubled))fields.scene_check={
        key,hint:mode==='no hint'?null:mode==='wrong owner'&&i===2?{...hint,series_imdb_id:'tt2222222'}:hint,
        clear:mode==='bad type'?'true':mode!=='weak',named:mode!=='no name',
        supported:doubled,visual:doubled};
      if(doubled&&mode!=='two strong'&&i>=4)fields.scene_check={key:other,
        supported:i===4,clear:mode==='rival clear'&&i===5,named:mode==='rival named'};
      await sample(t,i,fields);
      if(i<5)assert.ok(!t.control('hit')&&!t.control('reveal'),mode);
    }
    const pin=['two strong','rival weak'].includes(mode);
    const manual=['one scene','rival clear'].includes(mode);
    assert.equal(Boolean(t.control('hit')),pin,mode);
    assert.equal(Boolean(t.control('reveal')),manual,mode);
    if(manual)await t.click('reveal');
    if(pin||manual){
      assert.equal(t.control('title').text,hint.title);
      assert.equal(t.photos.length,1);
      assert.match(t.panel.text,/Серия не определена/);
    }
  }
});

test('five coherent titles with three moderate scenes can offer a photo only on demand',async()=>{
  for(const mode of ['consistent','four names','two scenes','another scene','movie','mismatch','ambiguous',
    'other label','no scene names','wrong kind','unverified','dupes','expired']){
    const t=tab();await t.click();
    const key='series:tt5555555',hint={title:'Пример',target_id:'tt5555555',series_imdb_id:'tt5555555'};
    for(let i=1;i<=5;i++){
      if(mode==='dupes')t.video.frame='same';
      const fields={reference:false,scene_evaluated:true,scene_title:key};
      if(i<=3&&!(mode==='two scenes'&&i===3))fields.scene_check={
        key,hint:mode==='unverified'&&i===2?null:mode==='mismatch'&&i===1?{...hint,title:'Другое'}:hint,
        named:mode!=='no scene names',supported:false,clear:false};
      if(mode==='another scene'&&i===4)fields.scene_check={key:'series:tt4444444'};
      if(mode==='movie'&&i===4)fields.movie_check={key:'movie:tt3333333',named:true};
      if(mode==='four names'&&i===4)fields.scene_title=null;
      if(mode==='ambiguous'&&i===4)fields.scene_title='series:tt3333333';
      if(mode==='other label'&&i===5)fields.series_strip='series:tt9999999';
      if(mode==='wrong kind'&&i===5)fields.scene_title='movie:tt5555555';
      await sample(t,i,fields);
      assert.ok(!t.control('hit')&&!t.photos.length,mode);
      if(i<5)assert.ok(!t.control('reveal'),mode);
    }
    assert.equal(Boolean(t.control('reveal')),['consistent','expired'].includes(mode),mode);
    if(mode==='expired'){
      await sample(t,6,{reference:false,scene_evaluated:true});
      assert.ok(!t.control('reveal')&&!t.control('hit'));
    }
    if(mode==='consistent'){
      await t.click('reveal');
      assert.equal(t.control('title').text,hint.title);
      assert.match(t.panel.text,/Догадка/);
      assert.equal(t.photos.length,1);
    }
  }
});

test('a different pictured show on a second frame can make the narrow gallery abstain',async()=>{
  for(const mode of ['conflict','one','other','same frame','same show','invalid','copy']){
    const t=tab();await t.click();
    const key='series:tt1111111';
    const other=mode==='same show'?key:'series:tt2222222';
    for(let i=1;i<=5;i++){
      const fields={target_scope:'episode',target_id:'tt333333'+i,series_imdb_id:'tt1111111',
        series_title:'Сериал пилота',series_vote:key,reference:true,thumbnail:true,
        title_vote:key,title_check:{key,clear:true},still_vote:key,title_still_agree:true,
        near_duplicate:mode==='copy'&&i===1};
      if(i===1)fields.series_check={key:other,clear:false};
      if(i===(mode==='same frame'?1:2)&&mode!=='one'){
        fields.series_caution=mode==='other'?'series:tt4444444':mode==='invalid'?'movie:tt2222222':other;
      }
      await sample(t,i,fields);
    }
    assert.equal(Boolean(t.control('hit')),mode!=='conflict',mode);
    assert.ok(!t.control('reveal'));
  }
});
