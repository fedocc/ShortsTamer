'use strict';

const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {runInNewContext} = require('node:vm');
const source = readFileSync('extension-quick/description.js','utf8');
const empty = {text:'', title:'', hints:[]};

function fixture() {
  const title = [], description = [], canonical = [], metadata = {};
  const scope = {
    querySelectorAll: selector => selector.includes('#video-title') ? title : description,
    getAttribute: name => name === 'video-id' ? 'first' : null
  };
  const clip = {key:'youtube:first', video:{closest:() => scope}, scope, source:'blob:first'};
  const api = {current:() => clip};
  const head = {
    querySelectorAll:() => canonical.map(href => ({href})),
    querySelector:selector => ({content:metadata[selector.includes('og:title') ? 'title' : 'description']})
  };
  function element(innerText, flags={}) {
    return {innerText, ...flags,
      getBoundingClientRect:() => ({left:10, top:10, right:250, bottom:65, ...flags.box}),
      querySelector:() => flags.hasComment,
      closest:selector => {
        if (selector.includes('ytd-comments')) return flags.excluded;
        if (selector.includes('ytd-reel-video-renderer')) return flags.otherReel ? {} : scope;
        if (selector.includes('[video-id]')) return flags.wrongId ? {getAttribute:() => 'second'} : scope;
        throw Error('Unexpected parent lookup');
      }};
  }
  const env = {ShortsCapture:api, innerWidth:1183, innerHeight:920, URL, document:{head},
    getComputedStyle:el => ({display:el.hidden ? 'none' : 'block',visibility:'visible',opacity:'1'})};
  const reader = runInNewContext(source + '\nShortsDescription', env);
  return {api, clip, title, description, canonical, metadata, element, read:() => structuredClone(reader.read(clip))};
}

test('extracts the current title, Russian and English film names and useful tags without promotional text', () => {
  const t = fixture();
  t.title.push(t.element('🎥 Погоня за ключом! #кино #фильмы #shorts @SomeChannel'));
  t.description.push(t.element('Название фильма: Матрица / The Matrix (1999)\n#TheMatrix #action #фильм\nПодпишись на мой канал https://example.org/hello'));
  const r = t.read();
  assert.equal(r.title, 'Погоня за ключом!');
  assert.deepEqual(r.hints, ['Матрица','The Matrix']);
  assert.match(r.text,/Погоня за ключом! Название фильма: Матрица/);
  assert.doesNotMatch(r.text,/https|example|SomeChannel|#|фильмы|Подпишись|shorts|action/iu);
});

test('marked, quoted, bilingual and hashtag titles can be used without the surrounding description', () => {
  for (const [line, expected] of [
    ['Сериал — Во все тяжкие | #рекомендации', ['Во все тяжкие']],
    ['Фильм «Игры разума» / “A Beautiful Mind”', ['Игры разума','A Beautiful Mind']],
    ['Movie: Spider-Man: No Way Home (2021)', ['Spider-Man: No Way Home']],
    ['TV show: Rick and Morty Season 1', ['Rick and Morty']],
    ['Arrival (2016)', ['Arrival']],
    ['The Lord of the Rings #cinema', ['The Lord of the Rings']],
    ['Симпсоны #мультфильм', ['Симпсоны']],
    ['#ОстрыеКозырьки #The_Office #симпсоны #shorts #рек #мультсериал', ['Острые Козырьки','The Office','симпсоны']]
  ]) {
    const t = fixture();
    t.title.push(t.element(line));
    const r = t.read();
    assert.deepEqual(r.hints, expected);
    assert.ok(r.text.includes(expected[0]));
  }
});

test('never uses comments, channel links, neighbouring Shorts, offscreen text or stale clip identities', () => {
  const t = fixture();
  for (const flags of [{excluded:true},{hasComment:true},{hidden:true},{box:{top:1000, bottom:1080}},
    {box:{left:-230,right:-15}}, {wrongId:true}, {otherReel:true}]) {
    t.description.push(t.element('Movie: Wrong',flags));
  }
  assert.deepEqual(t.read(),empty);
  t.description.push(t.element('Movie: Right'));
  assert.deepEqual(t.read().hints, ['Right']);
  for (const change of [{key:'youtube:second'}, {source:'blob:next'}, {scope:{}}, {video:{}}]) {
    t.api.current = () => ({...t.clip, ...change});
    assert.deepEqual(t.read(),empty);
  }
  t.api.current = () => null;
  assert.deepEqual(t.read(),empty);
});

test('canonical metadata requires matching YouTube ID and no conflicting identity', () => {
  const t = fixture();
  t.metadata.title = 'Фильм: Начало';
  t.metadata.description = 'Поиск в чужом сне';
  assert.deepEqual(t.read(),empty);
  for (const url of ['https://www.youtube.com/shorts/second','https://youtube.com/watch?v=first-extra',
      'https://other.invalid/shorts/first', 'garbage']) {
    t.canonical[0] = url;
    assert.deepEqual(t.read(),empty);
  }
  t.canonical[0] = 'https://www.youtube.com/watch?v=first';
  t.canonical.push('https://m.youtube.com/shorts/first');
  assert.equal(t.read().text,'Фильм: Начало Поиск в чужом сне');
  t.canonical.push('https://www.youtube.com/shorts/second');
  assert.deepEqual(t.read(),empty);
});

test('deduplicates title, strips generic tags, links and mentions and limits text length', () => {
  const t = fixture();
  t.title.push(t.element('#shorts #fyp #фильмы #кино #shortsfeed @channel https://example.com/abc'));
  assert.deepEqual(t.read(),empty);
  t.title[0] = t.element('«Симпсоны» #Симпсоны');
  t.description.push(t.element('«Симпсоны»'));
  assert.equal(t.read().text, '«Симпсоны»');
  t.description[0] = t.element('Длинное описание '.repeat(80));
  assert.ok(t.read().text.length <= 400);
});

test('ambiguous shared Shorts container never provides text for either player', () => {
  const t = fixture();
  t.clip.video.closest = () => null;
  t.clip.scope.querySelectorAll = selector => selector === 'video' ?
    [t.clip.video, {}] : [t.element('Movie: Another Short', {otherReel:true})];
  assert.deepEqual(t.read(),empty);
  t.canonical.push('https://www.youtube.com/shorts/first/');
  t.metadata.title = 'Movie: The Office';
  assert.deepEqual(t.read().hints,['The Office']);
});

test('a late explicit title survives the text cap and outranks quotes or hashtags', () => {
  const t = fixture();
  t.title.push(t.element('«Подожди меня» #НазваниеКанала'));
  t.description.push(t.element('Описание сцены '.repeat(60) + '\nНазвание фильма: Дюна (2021)'));
  const r = t.read();
  assert.ok(r.text.length <= 400);
  assert.match(r.text,/Дюна/);
  assert.equal(r.hints[0],'Дюна');
  assert.doesNotMatch(r.text,/Канала/);
});

test('title and year can precede a cast name, late hashtag context is retained without polluting search',()=>{
  const t = fixture();
  t.title.push(t.element('Пчеловод (2024) Джейсон Стейтэм Экшен'));
  assert.equal(t.read().hints[0],'Пчеловод');
  t.title[0] = t.element('Пила всё предвидел | #edit #shorts #пила');
  t.description.push(t.element('#johnkramer #фильм #sawx #пиласпираль'));
  assert.ok(t.read().tags.includes('edit') && t.read().tags.includes('фильм'));
  assert.doesNotMatch(t.read().text,/edit|shorts|фильм/iu);
});

test('a clearly labelled name can be shown even outside the catalog; promotion is ignored',()=>{
  const t=fixture();
  t.description.push(t.element('Название фильма: «Новая река» (2026)'));
  assert.equal(t.read().mentioned,'Новая река');
  for (const value of ['Ссылка в профиле','Смотри полностью','В закрепе','В комментариях','Не знаю']) {
    t.description[0]=t.element('Название фильма: '+value);
    assert.equal(t.read().mentioned,undefined);
  }
});
