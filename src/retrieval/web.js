'use strict';

// V4 reuses the site's layout. The archived V3 interface is still served by --v3-demo.
const byId = id => document.getElementById(id);
const query = byId('query');
const count = n => Number(n).toLocaleString('ru-RU');
const methods = {final:'LambdaMART', hybrid:'BM25 + BGE', bm25:'BM25', dense:'BGE',
  dialogue:'Реплики', episodes:'Эпизоды'};
const kinds = {movie:'Фильм', episode:'Эпизод', series:'Сериал', episode_group:'Несколько серий',
  tv_article:'Телевидение', article:'Статья'};
const clock = ms => [Math.floor(ms/3600000), Math.floor(ms/60000)%60, Math.floor(ms/1000)%60]
  .map(v => String(v).padStart(2,'0')).join(':');
// Narrative details for the three illustrative prompts. They are never used
// as model inputs until the viewer explicitly adds one to the query.
const details = [
  'Каждое утро второго февраля репортёра будит одна и та же песня по радио.',
  'His family rushed to the airport and left for Paris without him.',
  'Действие происходит летом на острове. Шериф и океанограф нанимают рыбака и отправляются в море.'
];
const suggestions = new Map();
let active, last;

function node(tag, name='', text='') {
  const item = document.createElement(tag);
  item.className = name;
  item.textContent = text;
  return item;
}

function card(hit, index, input, final) {
  const item = node('article');
  const body = node('div');
  item.append(node('span','index',String(index+1).padStart(2,'0')));
  if (hit.thumbnail && /^(wiki:\d{1,10}|tt\d{7,12})$/.test(hit.target_id)) {
    const image = node('img','reference');
    image.alt = '';
    image.onerror = () => image.remove();
    image.src = '/thumb/' + hit.target_id + '.jpg';
    item.append(image);
  }
  item.append(body);
  const tentative = index === 0 && hit.dialogue?.possible_episode;
  const uncertain = hit.series_title && !hit.dialogue?.verified && !hit.episode_evidence?.specific && !tentative;
  const title = uncertain ? hit.series_title : [...new Set([hit.series_title,hit.title].filter(Boolean))].join(' · ');
  const info = [uncertain ? 'Сериал' : kinds[hit.target_scope],uncertain ? null : hit.year,hit.origin];
  if (uncertain) info.push('Серия не определена');
  if (hit.dialogue?.verified) info.push('Совпала реплика');
  if (hit.target_scope === 'episode' && !uncertain && hit.series_title) {
    if (Number.isInteger(hit.season) && Number.isInteger(hit.episode))
      info.push((tentative || hit.episode_evidence ? 'Возможно · ' : '') + 'Сезон ' + hit.season + ', серия ' + hit.episode);
  }
  if (hit.subtitle_interval_ms && hit.dialogue?.verified) info.push(hit.subtitle_interval_ms.map(clock).join(' – '));
  if (final && hit.initial_rank) info.push('До переранжирования №' + hit.initial_rank);
  const meta = node('div','metadata');
  for (const label of info.filter(Boolean)) meta.append(node('span','',label));
  const snippet = node('p','excerpt');
  const words = new Set((input.toLowerCase().match(/[\p{L}\d]{4,}/gu) || []));
  for (const token of (hit.text || '').split(/([\p{L}\d]+)/gu)) {
    snippet.append(words.has(token.toLowerCase()) ? node('mark','',token) : token);
  }
  body.append(node('h3','',title),meta,snippet);
  const links = node('div','links');
  const linksTo = uncertain ? ['https://www.imdb.com/title/' + hit.series_imdb_id + '/'] :
    [hit.imdb_url, hit.source_url];
  for (const url of linksTo) {
    const valid = /^https:\/\/(?:www\.imdb\.com\/title\/tt\d+\/|(?:en|ru)\.wikipedia\.org\/\S+|www\.tvmaze\.com\/episodes\/\d+\/\S+)$/.test(url);
    if (!valid) continue;
    const link = node('a','',url.includes('tvmaze') ? 'TVmaze ↗' : url.includes('imdb') ? 'IMDb ↗' : 'Википедия ↗');
    link.href=url;
    link.target='_blank';
    link.rel='noopener noreferrer';
    links.append(link);
  }
  body.append(links);
  return item;
}

function show(data, input, earlier) {
  const info = data.retrieval;
  const panel = byId('compare');
  byId('timer').textContent = Math.round(data.search_ms) + ' мс';
  const options = Object.entries({final:data.hits,...(earlier ? {previous:earlier.hits} : {}), ...data.comparison});
  panel.hidden = options.length <= 1;
  for (const [name, hits] of options) {
    const button = node('button','',name==='dialogue' && hits[0]?.record_type==='plot_chunk' ? 'Сюжеты' :
      name==='final' && data.comparison?.articles ? 'Итог' :
      name==='previous' ? 'До уточнения' : name==='articles' ? methods.final : methods[name] || name);
    button.type = 'button';
    button.onclick = () => {
      for (const b of panel.children) b.setAttribute('aria-pressed',String(b===button));
      const final = name === 'final';
      const first = hits[0];
      byId('status').textContent = first?.dialogue?.verified ? 'Совпала реплика' :
        first ? 'Возможные варианты' : 'Совпадений нет';
      let message = '';
      if (final) {
        if (first?.dialogue?.source_ambiguous)
          message = 'У нескольких записей похожие субтитры. Проверьте название по описанию или кадру.';
        else if (info.route === 'conflict') message = 'Реплики указывают на разные сцены. Оставьте одну из них.';
        else if (info.route === 'episode') message = first?.episode_evidence?.specific ?
          'Серия определена по краткому описанию. Проверьте её сюжет.' : 'Для уточнения серии добавьте реплику.';
        else if (first?.dialogue?.verified) message = 'В базе субтитров нашёлся совпадающий фрагмент.';
        else if (info.route === 'local_candidate') message = first?.record_type === 'plot_chunk' ?
          'В локальной базе есть похожее описание сюжета. Сравните с поиском по статьям.' :
          'Нашлась похожая реплика. Чтобы проверить догадку, добавьте следующую фразу.';
        else message = 'Кандидатов на втором этапе — ' + info.candidates + '.' +
          (info.needs_more ? ' Лидер неочевиден. Добавьте ещё одну деталь.' : '');
        if (earlier && first) {
          const previousTitle = earlier.hits[0]?.series_title || earlier.hits[0]?.title;
          const currentTitle = first.series_title || first.title;
          message = (previousTitle && previousTitle !== currentTitle ?
            'До уточнения лидировал ' + previousTitle + '. ' : 'Запрос уточнён. ') + message;
        }
      } else if (name === 'previous') {
        message = earlier.input;
      } else if (name === 'articles') {
        message = 'Переранжирование кандидатов по статьям без подсказок из субтитров и описаний серий.';
      } else if (name === 'hybrid') {
        message = 'Среднее нормированных оценок BM25 и BGE по тому же каталогу.';
      } else if (name === 'episodes') {
        message = 'Описания эпизодов из TVmaze. Нумерация может отличаться в другой редакции.';
      } else if (data.translation && name !== 'dialogue') {
        message = 'Перевод запроса · ' + data.translation;
      }
      byId('message').textContent = message;
      if (final && suggestions.has(input)) {
        const add = node('button','erase','+ Добавить деталь');
        add.type = 'button';
        add.id = 'addDetail';
        add.onclick = () => {
          query.value = input + ' ' + suggestions.get(input);
          byId('search').requestSubmit();
        };
        byId('message').append(' ',add);
      }
      const highlight = name === 'previous' ? earlier.input : input + ' ' + data.translation;
      byId('cards').replaceChildren(...hits.map((h,i) => card(h,i,highlight,final)));
    };
    panel.append(button);
  }
  panel.firstElementChild.click();
}

function fitQuery() {
  query.style.height = 'auto';
  query.style.height = query.scrollHeight + 'px';
}

function reset() {
  active?.abort();
  fitQuery();
  active = null;
  byId('send').disabled = !query.value.trim();
  byId('clear').hidden = !query.value;
  byId('examples').hidden = !byId('samples').childElementCount;
  byId('compare').hidden = true;
  for (const id of ['compare','cards','timer','message','status']) byId(id).replaceChildren();
}

async function submit(event) {
  event.preventDefault();
  reset();
  const text = query.value.trim();
  if (!text) return;
  const job = active = new AbortController();
  const earlier = last && text.startsWith(last.input + ' ') ? last : null;
  const body = {text,source:'manual'};
  if (earlier || byId('spoken')?.checked) body.dialogue = text.slice(-500).trim();
  if (earlier) body.refine = true;
  byId('examples').hidden = true;
  byId('send').disabled = true;
  byId('status').textContent = 'Ищу сцену…';
  try {
    const response = await fetch('/search',{method:'POST',signal:job.signal,
      headers:{'Content-Type':'application/json','X-ShortsTamer':'1'},
      body:JSON.stringify(body)});
    if (!response.ok) throw Error('search');
    const data = await response.json();
    if (job === active) {
      show(data,text,earlier);
      last = {hits:data.hits,input:text};
    }
  } catch {
    if (job === active) byId('status').textContent = 'Не удалось выполнить поиск. Проверьте локальный сервер.';
  } finally {
    if (job === active) byId('send').disabled = false;
  }
}

async function start() {
  query.maxLength = 2000;
  query.addEventListener('input',reset);
  window.addEventListener('resize',fitQuery);
  query.addEventListener('keydown',event => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      if (!byId('send').disabled) byId('search').requestSubmit();
    }
  });
  byId('clear').onclick = () => { last = null; query.value = ''; reset(); query.focus(); };
  byId('search').onsubmit = submit;
  reset();
  const health = await (await fetch('/health')).json();
  byId('state').textContent = 'Поиск работает';
  byId('state').parentElement.classList.add('online');
  document.querySelector('header nav').hidden = !health.movie_pictures;
  const prompt = health.dialogue_windows ? 'Опишите сцену или введите реплику.' :
    'Опишите сцену своими словами. База субтитров не подключена.';
  document.querySelector('.lead').textContent = prompt +
    (health.episode_count ? ' Для поиска серии добавьте название сериала.' : '');
  if (health.dialogue_windows && health.dialogue_ranker === 'LambdaMART') {
    const label = node('label','spoken-mode');
    const toggle = node('input');
    toggle.type = 'checkbox';
    toggle.id = 'spoken';
    label.append(toggle, 'Это реплика');
    toggle.onchange = () => {
      query.placeholder = toggle.checked ? 'Что сказали в кадре?' : 'Что происходит в кадре?';
      last = null;
      reset();
      query.focus();
    };
    document.querySelector('.actions').prepend(label);
  }
  byId('version').textContent = 'ShortsTamer V4';
  byId('rank').textContent = health.episode_count ? count(health.episode_count) + ' эпизодов' : health.ranking;
  byId('count').textContent = count(health.catalog_count) + ' статей' +
    (health.dialogue_windows ? ' · Субтитры — ' + count(health.dialogue_windows) + ' окон' : '');
  byId('resultsLink').hidden = false;
  byId('resultsLink').textContent = 'Качество поиска ↗';
  byId('resultsLink').href = '/quality';
  document.querySelector('#examples h2').textContent = 'Примеры запросов';
  for (const [i,text] of health.samples.entries()) {
    if (details[i]) suggestions.set(text, details[i]);
    const button = node('button','',text);
    button.onclick = () => {
      if (byId('spoken')?.checked) {
        byId('spoken').checked=false;
        query.placeholder='Что происходит в кадре?';
      }
      last=null;
      query.value=text;
      reset();
      byId('search').requestSubmit();
    };
    byId('samples').append(button);
  }
  byId('examples').hidden = Boolean(active);
}

start().catch(() => { byId('state').textContent='Нет связи с сервером'; });
