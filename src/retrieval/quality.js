'use strict';

const byId = id => document.getElementById(id);
const number = (value, digits=0) => value.toLocaleString('ru-RU',
  {minimumFractionDigits:digits,maximumFractionDigits:digits});
const pct = value => number(value * 100,1) + '%';
const method = {base:'Лексический поиск',trees:'+ LambdaMART',full:'+ Поиск по префиксам',
  v3:'V3 · 42 207 статей',hybrid:'Гибрид · 223 044 статьи',proposal:'Отбор кандидатов',v4:'V4 · LambdaMART'};
const create = (tag, text) => {
  const item = document.createElement(tag);
  item.textContent = text;
  return item;
};
let data, dataset = 'speech', metric = 'hit1';

function chart(title, rows, methods) {
  const score = row => metric==='ndcg10' ? row[metric] : row[metric]/row.n;
  const delta = score(rows[methods.at(-1)]) - score(rows[methods[0]]);
  const label = metric==='ndcg10' ? number(delta,3) : number(delta*100,1)+' п. п.';
  const group = byId('chart');
  const heading = create('h2',title);
  const change = create('span',(delta>0?'+':'')+label);
  if (delta<0) change.className='loss';
  heading.append(change);
  group.append(heading);
  for (const key of methods) {
    const row = rows[key], value = score(row);
    const line = create('div','');
    line.className = 'row';
    const bar = document.createElement('progress');
    bar.setAttribute('aria-label',method[key]);
    bar.max=1;
    bar.value=value;
    bar.className=key;
    const caption = metric==='ndcg10' ? number(value,3) : number(row[metric])+' · '+pct(value);
    line.append(create('span',method[key]),bar,create('strong',caption));
    group.append(line);
  }
}

function render() {
  byId('chart').replaceChildren();
  const speech = dataset==='speech';
  byId('panel').hidden = !speech;
  let note;
  if (speech) {
    const {short,more} = data.speech;
    const first = data.budget.short, last = data.budget.more;
    byId('context').textContent = 'Для каждого из '+short.full.n+
      ' фрагментов ищем сначала по шести словам, затем по пятнадцати. Для сериалов засчитываем только правильный эпизод.';
    chart('Первые 6 слов',short,['base','trees','full']);
    chart('После 15 слов',more,['base','trees','full']);
    note = 'Это поиск по субтитрам без интерфейса и распознавания звука. '+
      'Из '+more.confirmed+' сильных совпадений по тексту ошибочных — '+more.wrong_confirmation+'.';
    const panel = data.panel;
    byId('titles').textContent = 'Верное название на первой карточке — '+panel.short+' из '+panel.n+
      ' в начале и '+panel.more+' после уточнения. Исправлено '+panel.improved+
      ' ответов, потеряно '+panel.lost+'. Повторный прогон без подключения к YouTube.';
    byId('episodes').textContent = 'В наборе '+panel.episodes+' фрагментов сериалов. Из '+panel.shown+
      ' показанных номеров серий совпало с разметкой '+panel.correct+
      '. Учитываем и предположительные номера. Проверка источников оставила '+panel.confirmed+
      ' уверенных названий, из них ошибочных — '+panel.wrongConfirmation+'.';
    byId('pool').textContent = 'При лимите в '+first.limit+' кандидатов поиск по началу слов изменил число найденных ответов с '+
      first.lexical+' до '+first.expanded+' по короткой фразе и с '+last.lexical+' до '+last.expanded+
      ' по длинной. Если ответа в списке нет, переранжирование его не вернёт.';
    byId('source').textContent = 'OpenSubtitles · другие версии субтитров · ' + data.speech.independent_groups+' фильмов и сериалов';
  } else {
    const rows = data[dataset];
    const {n,additional,common,paired} = rows;
    byId('context').textContent = n+' вопросов. Ответ есть в старом каталоге для '+common+
      ' вопросов, в расширенном — для '+(common+additional)+'. Пропуски учитываем как нули.';
    chart('Поиск по описанию',rows,['v3','hybrid','proposal','v4']);
    note = 'Гибрид объединяет BM25 и BGE. Последние три строки используют один и тот же расширенный каталог. '+
      '95%-й интервал разницы nDCG@10 между V4 и V3 — от '+
      number(paired.ci95[0],3)+' до '+number(paired.ci95[1],3)+'.';
    byId('pool').textContent = 'В первых 256 кандидатах гибрида нашлось '+rows.hybrid.hit256+
      ' ответов. После объединения нескольких списков — '+rows.proposal.hit256+
      '. LambdaMART меняет порядок этих кандидатов.';
    byId('source').textContent = 'TREC 2025 · '+(dataset==='community' ? 'MS-ToT' : 'NIST elicited');
  }
  byId('explain').textContent = (metric==='ndcg10' ?
    'nDCG@10 даёт 1 за первое место. Чем ниже ответ, тем меньше балл. За пределами десятки он равен нулю. ' :
    'Изменение указано относительно первой строки. ') + note;
}

async function start() {
  const local = byId('evidence');
  data = local ? JSON.parse(local.textContent) : await (await fetch('/quality.json')).json();
  if (local) {
    document.querySelector('nav').remove();
    document.querySelector('.brand').removeAttribute('href');
  }
  for (const id of ['datasets','metrics']) {
    const buttons = byId(id).querySelectorAll('button');
    for (const button of buttons) button.onclick = () => {
      for (const b of buttons) b.setAttribute('aria-pressed',String(b===button));
      if (id==='datasets') dataset=button.value;
      else metric=button.value;
      render();
    };
  }
  render();
}

start().catch(()=>{byId('context').textContent='Не удалось открыть сохранённые результаты.';});
