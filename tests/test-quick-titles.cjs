'use strict';

const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {execFileSync} = require('node:child_process');
const {runInNewContext} = require('node:vm');

const rows = JSON.parse(execFileSync('python3', ['-B', '-c',
  'from scripts.quick_titles import build; import json; print(json.dumps(build()))'], {encoding:'utf8'}));
const source = readFileSync('extension-quick/titles.js', 'utf8');
const {match} = runInNewContext(source + '\nShortsTitles', {shortsTitles:rows});
const ids = input => Array.from(match(input), hit => hit.target_id);

test('title catalog uses distinct IDs and maps episode data to the parent series', () => {
  assert.ok(rows.length > 2000);
  assert.equal(new Set(rows.map(r => r[0])).size, rows.length);
  assert.ok(rows.every(([id,name,year]) => /^tt\d{7,12}$/.test(id) && name && (year === null || Number.isInteger(year))));
  const [hit] = match({hints:['Симсоны','The Simpsons','Simpsons']});
  assert.equal(hit.target_scope,'series');
  assert.equal(hit.series_title,'Симпсоны');
  assert.equal(hit.series_imdb_id,'tt0096697');
  assert.equal(hit.imdb_url,'https://www.imdb.com/title/tt0096697/');
  assert.equal(hit.explicit,true);
  assert.equal(hit.year,undefined);
});

test('recognizes exact title aliases and joined hashtags and caps distinct results', () => {
  for (const [hint,id] of [['Грифины','tt0182576'],['Рик_и_Морти','tt2861424'],
    ['#breakingbad','tt0903747'],['Во все тяжкие','tt0903747'],['#ОстрыеКозырьки','tt2442560'],
    ['Интерстелар','tt0816692'],['The Matrix','tt0133093'],['Побег из Шоушенка','tt0111161']]) {
    assert.deepEqual(ids({hints:[hint]}),[id],hint);
  }
  assert.deepEqual(ids({hints:['Симпсоны','Гриффины','Симпсоны','Рик и Морти','Интерстеллар']}),
    ['tt0096697','tt0182576','tt2861424']);
  assert.deepEqual(ids({text:'Название фильма: Матрица / The Matrix (1999)',hints:['Гриффины']}),['tt0133093']);
});

test('chooses a remake only with an attached year, never an unrelated year', () => {
  for (const text of ['Дюна', 'Фильм: Дюна', 'Дюна в рейтинге 2021', 'Дюна (2024)', 'The Office']) {
    assert.deepEqual(ids({text,hints:[text.split(' ')[0]]}),[],text);
  }
  assert.deepEqual(ids({text:'О фильме Дюна (2021) в обзоре',hints:['Дюна']}),['tt1160419']);
  assert.deepEqual(ids({title:'Dune (1984)'}),['tt0087182']);
  assert.deepEqual(ids({text:'The Office (2005)'}),['tt0386676']);
  assert.deepEqual(ids({hints:['The Office','Офис','Doctor Who']}),[]);
});

test('ordinary words alone, partial names and unrelated captions do not become film links', () => {
  for (const hint of ['Friends','Пила','пчеловод','Брат','House','Начало','Office','The','film','Mom','Saw',
    'Симпсонов','@TheSimpsons','Интерстеллар 2','The Simpsons Movie','Сериал про друзей']) {
    assert.deepEqual(ids({hints:[hint],text:hint}),[],hint);
  }
  assert.deepEqual(ids({title:'Вчера я пила чай',text:'А сегодня пила кофе',tags:['пила']}),[]);
  assert.deepEqual(ids({text:'Пчеловод на пасеке собирает мёд',tags:['пчеловод','мёд']}),[]);
  assert.deepEqual(ids({title:'Мой брат купил дом',hints:['Брат','Дом']}),[]);
  assert.deepEqual(ids(null),[]);
});

test('Saw and The Beekeeper accept title markers, years, and movie tags', () => {
  for (const [name, id, year] of [['Пила','tt0387564',2004], ['Пчеловод','tt15314262',2024]]) {
    for (const input of [{title:name},{text:'Фильм «'+name+'»'},{text:'Название: '+name},
      {text:name + ' (' + year + ')',hints:[name]},{tags:[name.toLowerCase(),'кино']}]) {
      assert.deepEqual(ids(input),[id],JSON.stringify(input));
      assert.equal(match(input)[0].year,year);
    }
    assert.deepEqual(ids({text:name+' (2018)',hints:[name]}),[]);
  }
  assert.deepEqual(ids({title:'Пила: Игра на выживание'}),['tt0387564']);
  assert.deepEqual(ids({hints:['The Beekeeper']}),['tt15314262']);
  assert.deepEqual(ids({text:'Пчеловод Стэтхэм',hints:['пчеловод']}),['tt15314262']);
});

test('a title with a date can precede cast names, and a franchise mention cannot select an installment', () => {
  const title = 'Пчеловод (2024) Джейсон Стейтэм Экшен';
  assert.deepEqual(ids({title}),['tt15314262']);
  assert.deepEqual(ids({title, text:title, hints:['Пчеловод'], tags:['Пчеловод','Джейсон_Стэйтем']}),['tt15314262']);
  for (const desc of [
    {title:'Пила всё предвидел | #edit #shorts #пила'},
    {title:'Пила всё предвидел',hints:['пила'],tags:['edit','пила']},
    {title:'Пила всё предвидел',hints:['пила'],tags:['sawx','пиласпираль','джонкрамер','johnkramer','tobinbell','пила']}
  ]) {
    const [hit] = match(desc);
    assert.equal(hit.franchise,true);
    assert.equal(hit.title,'Пила');
    assert.equal(hit.year,undefined);
    assert.equal(hit.target_id,undefined);
    assert.equal(hit.imdb_url,undefined);
  }
  assert.deepEqual(ids({title:'Фильм: Пила (2004)',tags:['пила','джонкрамер']}),['tt0387564']);
});
