'use strict';

const $ = id => document.getElementById(id);
const query = $('query');
const thumbnailId = /^(?:tt[0-9]{7,12}|wiki:[0-9]{1,10}|ruwiki-train:[0-9]{1,8}|episode-group:tt0386676:classy-christmas)$/;
const names = {bm25: 'BM25', hybrid: 'BM25 + Dense · RRF', final: 'BM25 + Dense · RRF + Cross-encoder'};
Object.assign(names, {dense:'MiniLM', rrf:'BM25 + MiniLM', four_rrf:'RRF по четырём признакам',
  ltr:'Обученное ранжирование', cross:'RRF + кросс-энкодер', movie_ltr:'BM25 + E5', no_prior:'BM25 + E5',
  joint:'Гибридный поиск', compact:'BM25 + BGE', content:'Поиск по содержанию',
  half_bge:'BM25 + BGE', windows:'BM25 по фрагментам', balanced:'BM25 + E5', rank_fusion:'BM25 + E5 · RRF', original:'Без перевода'});
const scopes = {movie: 'Фильм', episode: 'Эпизод', series: 'Сериал', episode_group: 'Группа эпизодов'};
const create = (tag, cls, value) => {
  const element = document.createElement(tag);
  element.className = cls;
  if (value != null) element.textContent = value;
  return element;
};
const clock = ms => [Math.floor(ms / 3600000), Math.floor(ms / 60000) % 60, Math.floor(ms / 1000) % 60]
  .map(v => String(v).padStart(2, '0')).join(':');

function addLink(group, value, caption, pattern) {
  if (typeof value !== 'string' || !pattern.test(value)) return;
  const link = create('a', '', caption + ' ↗');
  link.href = value;
  link.rel = 'noopener noreferrer';
  link.target = '_blank';
  group.append(link);
}

function explanation(signals, position) {
  const details = create('details', 'explanation');
  details.append(create('summary', '', 'Почему этот фильм на ' + position + '-м месте?'));
  const table = create('table', '');
  const score = n => (Math.abs(n) < .0005 ? 0 : n).toLocaleString('ru-RU', {
    minimumFractionDigits: 3, maximumFractionDigits: 3
  });
  const place = n => n == null ? 'Все равны' : n.toLocaleString('ru-RU');
  const rows = [
    ['Метод', 'Место', 'Балл'],
    ['BM25 · слова', place(signals.bm25.place), score(signals.bm25.value)],
    ['BGE · смысл', place(signals.bge.place), score(signals.bge.value)],
    ['Среднее', place(position), score(signals.value)]
  ];
  for (const [i, values] of rows.entries()) {
    const row = table.insertRow();
    for (const [j, value] of values.entries()) {
      const cell = create(i && j ? 'td' : 'th', '', value);
      if (!i || !j) cell.scope = i ? 'row' : 'col';
      row.append(cell);
    }
  }
  details.append(table);
  const note = 'Сравнили ' + signals.movies.toLocaleString('ru-RU') + ' фильмов. ' +
    'Для каждого метода 0 означает средний балл, 1 — лучший, отрицательные значения ниже среднего. ' +
    'Оба метода дают по половине итогового балла. Баллы округлены и не выражают вероятность.';
  details.append(create('p', '', note));
  if (signals.parts > 1) details.append(create('p', '', 'Частей запроса — ' + signals.parts +
    '. Для каждой BGE выбирает самый похожий фрагмент сюжета. Затем усредняем оценки.'));
  return details;
}

function card(hit, index, input) {
  const article = create('article', '');
  const body = create('div', '');
  const title = [...new Set([hit.series_title, hit.title].filter(Boolean))].join(' · ') || hit.target_id;
  article.append(create('span', 'index', String(index + 1).padStart(2,'0')));
  if (hit.thumbnail === true && typeof hit.target_id === 'string' && thumbnailId.test(hit.target_id)) {
    const still = create('img', 'reference');
    still.alt = 'Иллюстрация из каталога · ' + title;
    still.onerror = () => still.remove();
    still.src = '/thumb/' + hit.target_id + '.jpg';
    article.append(still);
  }
  article.append(body);
  body.append(create('h3', '', title));
  const meta = create('div', 'metadata');
  const subtitle = hit.record_type === 'subtitle_fragment';
  const info = [scopes[hit.target_scope], hit.year, hit.origin, hit.season != null && 'Сезон ' + hit.season,
    hit.episode != null && 'Серия ' + hit.episode, subtitle ? 'Субтитры' : 'Сюжет', hit.language];
  if (subtitle && hit.subtitle_interval_ms) info.push(hit.subtitle_interval_ms.map(clock).join(' – '));
  info.filter(Boolean).forEach(item => meta.append(create('span', '', item)));
  const excerpt = create('p', 'excerpt');
  const normalize = word => word.toLowerCase().replaceAll('ё', 'е');
  const words = new Set((input.match(/[\p{L}\p{N}]{3,}/gu) || []).map(normalize));
  for (const word of hit.text.split(/([\p{L}\p{N}]+)/gu)) {
    excerpt.append(words.has(normalize(word)) ? create('mark', '', word) : word);
  }
  const links = create('div', 'links');
  addLink(links, hit.imdb_url, 'IMDb', /^https:\/\/www\.imdb\.com\/title\/tt\d+\/$/);
  addLink(links, hit.source_url, 'Источник', /^https:\/\/[a-z\d.-]+\/[^\s]*$/i);
  body.append(meta, excerpt, links);
  if (hit.fusion) body.append(explanation(hit.fusion, index + 1));
  return article;
}

let attempt = 0;
function reset() {
  attempt++;
  $('compare').hidden = true;
  $('compare').replaceChildren();
  $('status').textContent = $('timer').textContent = $('message').textContent = '';
  $('cards').replaceChildren();
  $('examples').hidden = !$('samples').childElementCount;
  $('clear').hidden = !query.value;
  $('send').disabled = !query.value.trim();
}

async function run() {
  reset();
  const id = attempt;
  const input = query.value.trim();
  if (!input) return;
  $('send').disabled = true;
  $('examples').hidden = true;
  $('status').textContent = 'Ищем фрагменты…';
  try {
    const response = await fetch('/search', {
      method: 'POST', headers: {'Content-Type':'application/json','X-ShortsTamer':'1'},
      body: JSON.stringify({text:input, source:'manual'})
    });
    if (!response.ok) throw Error();
    const result = await response.json();
    if (attempt !== id) return;
    const count = result.hits.length;
    $('timer').textContent = 'Поиск · ' + result.search_ms.toLocaleString('ru-RU') + ' мс';
    $('status').textContent = result.match ? 'Вероятное совпадение' : count ? 'Возможные варианты' : 'Совпадений нет';
    $('message').textContent = result.match ? 'Первый вариант прошёл проверку по словам запроса.' :
      'Недостаточно данных для уверенного ответа. Добавьте деталь сцены или ещё одну реплику.';
    if (result.comparison) {
      const options = [[result.ranking, result.hits], ...Object.entries(result.comparison)];
      const dense = ['joint','compact','content','half_bge'].includes(result.ranking) ? 'BGE' : 'E5';
      const panel = $('compare');
      panel.hidden = false;
      const buttons = options.map(([name, hits], index) => {
        const label = result.articles && name === 'dense' ? dense :
          result.articles && name === 'bm25' ? 'BM25 по статьям' : names[name] || name;
        const button = create('button', '', label);
        button.type = 'button';
        button.onclick = () => {
          buttons.forEach(b => b.setAttribute('aria-pressed', String(b === button)));
          $('status').textContent = hits.length ? 'Похожие сцены' : 'Совпадений нет';
          $('timer').textContent = index ? '' : 'Поиск · ' + result.search_ms.toLocaleString('ru-RU') + ' мс';
          $('message').textContent = !hits.length ? 'Поиск по словам не нашёл совпадений. Попробуйте запрос на английском.' :
            name === 'original' ? 'Показан поиск по исходному запросу, без перевода на английский.' :
            name === 'windows' ? 'Исходный BM25 сравнивает запрос с 581 809 фрагментами до 40 слов. Для каждого фильма остаётся лучший фрагмент.' :
            index === 1 && result.articles ? 'BM25 учитывает слова в сюжетах, описаниях и списках актёров.' :
            index === 2 && result.articles ? dense + ' ищет подходящие части сюжета по смыслу. Длинный запрос делится на отрывки.' :
            index === 1 ? 'BM25 ищет совпадения слов в англоязычных фрагментах.' :
            index === 2 ? 'MiniLM сравнивает смысл запроса с каждым фрагментом сюжета.' :
            'Сверьте детали сцены с отрывком. В выдаче каждый фильм встречается один раз.';
          const expanded = (index === 0 || name === 'bm25' || name === 'windows' || name === 'dense' && dense === 'BGE') && result.translation;
          if (expanded) $('message').textContent += ' Локальный перевод «' + result.translation + '»';
          $('cards').replaceChildren(...hits.map((hit, i) => card(hit, i, expanded ? input + ' ' + expanded : input)));
        };
        panel.append(button);
        return button;
      });
      buttons[0].click();
    } else {
      $('cards').replaceChildren(...result.hits.map((hit, i) => card(hit, i, input)));
    }
  } catch {
    if (attempt !== id) return;
    $('status').textContent = 'Поиск недоступен';
    $('message').textContent = 'Проверьте локальный сервер и повторите запрос.';
  } finally {
    if (attempt === id) $('send').disabled = false;
  }
}

$('search').addEventListener('submit', event => {event.preventDefault();run()});
$('clear').onclick = () => {query.value = '';reset();query.focus()};
query.addEventListener('input', reset);
query.addEventListener('keydown', event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!$('send').disabled) run();
  }
});

async function init() {
  try {
    const response = await fetch('/health');
    if (!response.ok) throw Error();
    const data = await response.json();
    $('state').textContent = data.corpus_mode === 'pilot' ? 'Пилотная база' : 'Локальная база';
    $('resultsLink').hidden = data.article_version !== 3;
    $('state').parentElement.classList.add('online');
    $('count').textContent = 'Фрагментов · ' + data.documents.toLocaleString('ru-RU');
    $('rank').textContent = names[data.ranking] || data.ranking;
    $('version').textContent = data.release_id;
    const demo = data.release_id.startsWith('plot-pilot-');
    if (data.corpus_mode === 'cmu') {
      document.querySelector('header nav').hidden = !data.movie_pictures;
      document.querySelector('.lead').textContent = 'Опишите сцену по-русски или по-английски. В базе ' +
        data.movie_count.toLocaleString('ru-RU') + ' фильмов с сюжетами на английском языке.';
      document.querySelector('#examples h2').textContent = 'Попробуйте на знакомой сцене';
      $('state').textContent = 'Кинобаза CMU';
      $('version').textContent = 'Снимок сюжетов 2012 года';
      if (data.article_sections) {
        $('count').textContent = data.documents.toLocaleString('ru-RU') + ' фрагментов · ' +
          data.article_sections.toLocaleString('ru-RU') + ' разделов';
        $('version').textContent = 'CMU 2012 и статьи TREC 2023';
      }
    }
    const examples = demo ? [
      'Учёный превращается в огурец, чтобы избежать семейного разговора с психотерапевтом, и оказывается в канализации.',
      'Сотрудник обнаруживает свой степлер внутри желе и жалуется начальнику на коллегу-шутника.',
      'Девушка говорит, что хочет спать.'
    ] : data.samples;
    if (demo) document.querySelector('#examples h2').textContent = 'Примеры из проверки · синтетические запросы';
    for (const quote of examples) {
      const button = create('button', '', quote);
      button.onclick = () => {query.value = quote;run()};
      $('samples').append(button);
    }
    $('examples').hidden = !examples.length || Boolean($('status').textContent);
  } catch {
    $('state').textContent = 'Ошибка соединения';
  }
}
init();
