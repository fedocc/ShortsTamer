'use strict';
const methods = {
  half_bge:'V3 · BM25 + BGE', movie_ltr:'V2 · BM25 + E5', enriched:'BM25 по статьям',
  ltr:'V1 · BM25 + MiniLM', plot_bm25:'BM25 по сюжету', bge_parts:'BGE по частям',
  sections:'E5 по частям', bm25:'BM25 по окнам', content:'Без популярности'
};
const indexNames = {ivf_1:'IVF, 1 список',ivf_4:'IVF, 4 списка',ivf_16:'IVF, 16 списков',
  ivf_64:'IVF, 64 списка',int8:'Квантизация в 8 бит',pq:'PQ',ivfpq_16:'IVF с PQ, 16 списков',
  ivfpq_16_rescore:'IVF с PQ и пересчётом 100 кандидатов'};
const number = (v, d = 0) => v.toLocaleString('ru-RU',{minimumFractionDigits:d, maximumFractionDigits:d});
const pct = v => number(v * 100, 1) + '%';
const ndcg = rank => rank == null ? 0 : 1 / Math.log2(rank + 1);
const result = (row, final) => {
  const delta = ndcg(row.ranks[final]) - ndcg(row.ranks.enriched);
  return delta > 0 ? 'wins' : delta < 0 ? 'losses' : 'ties';
};
function summarize(group, depth, all) {
  const n = group.rows.length;
  const total = n + (all ? group.outside : 0);
  const stats = {};
  const paired = {wins:0,losses:0,ties:0};
  for (const key of group.methods) {
    const ranks = group.rows.map(r => r.ranks[key]);
    const hits = ranks.filter(r => r != null && r <= depth).length;
    stats[key] = {hits, value:ranks.reduce((a,r) => a + ndcg(r),0) / n};
  }
  for (const row of group.rows) paired[result(row, group.final)]++;
  return {total,stats,paired};
}

const $ = id => document.getElementById(id);
const show = (id, value) => { $(id).textContent = String(value); };
function node(kind, value = '', css = '') {
  const el = document.createElement(kind);
  el.textContent = value;
  if (css) el.className = css;
  return el;
}
function toggle(id, value) {
  for (const button of $(id).querySelectorAll('button')) button.setAttribute('aria-pressed',String(button.value === value));
}
function switches(id, onChange) {
  for (const button of $(id).querySelectorAll('button')) {
    button.addEventListener('click',() => {
      toggle(id, button.value);
      onChange(button.value);
    });
  }
}
function header(parent, label, count, metric) {
  const row = node('div','','row header');
  for (const name of [label,'',count,metric]) row.append(node('span',name));
  parent.append(row);
}
function bar(parent, label, value, max, primary, secondary, css = '') {
  const row = node('div','','row ' + css);
  const line = document.createElement('progress');
  line.max = max;
  line.value = value;
  line.setAttribute('aria-hidden','true');
  row.append(node('span',label),line,node('strong',primary));
  if (secondary != null) row.append(node('span',secondary));
  parent.append(row);
}
function setOptions(el, choices) {
  el.replaceChildren(...choices.map(([key,label]) => new Option(label, key)));
}
function textPanel(data) {
  let group = data.sets.community, depth = 10;
  const rank = v => v == null ? 'вне десятки' : 'место ' + v;
  const filters = $('subset');
  const select = $('question');
  function explain() {
    const row = group.rows.find(r => r.id === select.value);
    const target = $('one');
    target.replaceChildren();
    if (!row) {
      target.append(node('p','В выбранной группе нет таких вопросов.'));
      return;
    }
    const a = row.ranks[group.final], b = row.ranks.enriched;
    const link = node('a', 'Цель по ключу TREC · ' + row.target + ' ↗');
    if (/^wiki:\d+$/.test(row.target)) {
      link.href = 'https://en.wikipedia.org/?curid=' + row.target.slice(5);
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
    }
    target.append(link,node('p',methods[group.final] + ' — ' + rank(a) + '. BM25 по статьям — ' + rank(b) + '.'),
      node('p','Разница по этому вопросу равна ' + number(ndcg(a),3) + ' − ' + number(ndcg(b),3) +
        ' ≈ ' + number(ndcg(a)-ndcg(b),3) + '.'));
  }
  function options() {
    const subset = group.rows.filter(row => filters.value === 'all' || result(row, group.final) === filters.value);
    setOptions(select, subset.map(row => [row.id, row.id]));
    select.disabled = !subset.length;
    explain();
  }
  function draw() {
    const all = $('include').checked;
    const {total,stats,paired} = summarize(group,depth,all);
    const n = group.rows.length;
    const {hits,value} = stats[group.final];
    const base = stats.enriched;
    const area = $('hits');
    show('scope','Вопросов после исключений — ' + number(n + group.outside) +
      '. Для ' + number(n) + ' из них фильм есть в базе. За пределами базы — ' + number(group.outside) + '.');
    area.replaceChildren();
    header(area,'Метод','Топ-' + depth,'nDCG@10');
    for (const method of group.methods) {
      const row = stats[method];
      bar(area,methods[method],row.hits,total,row.hits,number(row.value,3),
        method === group.final ? 'highlight' : method === 'enriched' ? 'reference' : method === 'content' ? 'alternative' : '');
    }
    const choice = data.choice;
    show('choice',group.final === 'half_bge' ?
      'Почему показываем V3? На вопросах 2024 года она набрала ' + number(choice.half_bge,3) +
      ' по nDCG@10. Обученная модель без признаков популярности получила ' + number(choice.content,3) +
      '. Выбор зафиксировали до проверки на вопросах 2025 года.' :
      'Вопросы 2024 года были независимым тестом для V2. Позже мы использовали их для выбора V3, поэтому проверяли её уже на следующем годе.');
    show('focus',methods[group.final] + ' · ' + ({1:'на первом месте',3:'в тройке',10:'в десятке'})[depth]);
    show('score',hits);
    show('outof','из ' + number(total));
    show('versus',pct(hits / total) + ' вопросов. У BM25 по тем же статьям — ' + base.hits +
      ' из ' + number(total) + ' (' + pct(base.hits / total) + ').');
    show('effect',all ? 'Отсутствующие фильмы дают ноль попаданий. Для nDCG@10 в таблице по-прежнему учитываются только вопросы с ответом.' :
      'Разница nDCG@10 составляет ' + number(value - base.value,3) + '. Парный тест дал p ≈ ' +
      number(group.p,group.p < .001 ? 5 : 3) + (group.p > .05 ? '. Преимущество не подтвердилось.' : '.'));
    show('pairing','По nDCG@10 у гибрида побед — ' + paired.wins + ', поражений — ' + paired.losses +
      ', ничьих — ' + paired.ties + '. Интервал 95% для средней разницы от ' + number(group.interval[0],3) +
      ' до ' + number(group.interval[1],3) + '. Это дополнительное сравнение с BM25 по статьям без поправки на множественные проверки.');
  }
  $('set').addEventListener('change',() => {group = data.sets[$('set').value];draw();options();});
  switches('depth',key => {depth = Number(key);draw();});
  $('include').addEventListener('change',draw);
  filters.addEventListener('change',options);
  select.addEventListener('change',explain);
  group = data.sets[$('set').value];
  draw();
  options();
}
function indexPanel(data) {
  let model = 'BGE';
  const selector = $('method');
  setOptions(selector,Object.entries(indexNames));
  selector.value = 'ivfpq_16';
  function draw() {
    const block = data.indexes[model], chosen = block.methods[selector.value], exact = block.methods.exact;
    const area = $('indexChart');
    area.replaceChildren();
    show('work',model + ' · ' + number(block.fragments) + ' векторов длины ' + block.width +
      '. Сравнение на ' + block.n + ' вопросах 2023 года, CPU Apple M4 Pro.');
    header(area,'Показатель','Вариант','Точный');
    for (const [label,field,scale,digits] of [
      ['Медиана, мс','p50_ms',1,2],['p95, мс','p95_ms',1,2],
      ['Индекс, МБ','vector_index_bytes',1e6,1],['Строк за запрос','mean_scanned',1,0]]) {
      const a = chosen[field]/scale, b = exact[field]/scale;
      const row = node('div','','row');
      const pair = node('div','','pair');
      pair.setAttribute('aria-hidden','true');
      for (const value of [a,b]) {
        const progress = document.createElement('progress');
        progress.max = Math.max(a,b);
        progress.value = value;
        pair.append(progress);
      }
      row.append(node('span',label),pair,node('strong',number(a,digits)),node('span',number(b,digits)));
      area.append(row);
    }
    area.append(node('p','Сверху выбранный индекс, снизу точный поиск. В каждой строке своя шкала.','hint'));
    show('recall',pct(chosen.recall_at_10));
    show('space','Просматриваем ' + pct(chosen.mean_scanned / exact.mean_scanned) + ' векторов. ' +
      'Размер индекса составляет ' + pct(chosen.vector_index_bytes/exact.vector_index_bytes) + ' от исходного.');
    const extra = [];
    if (chosen.coarse_comparisons) extra.push('сравнение с ' + chosen.coarse_comparisons + ' центрами');
    if (chosen.exact_rescore_cap) extra.push('уточнение до ' + chosen.exact_rescore_cap + ' расстояний');
    show('cost',extra.length ? 'Дополнительно выполняем ' + extra.join(' и ') + '.' :
      'Проверяем все строки в сжатом виде. На CPU распаковка может занять больше времени, чем прямое сравнение.');
  }
  switches('models',key => {model = key;draw();});
  selector.addEventListener('change',draw);
  draw();
}
function videoPanel({clips:c}) {
  const area = $('clips');
  function draw(key) {
    area.replaceChildren();
    const repeat = key === 'repeat', other = key === 'other';
    show('videoTotal','из ' + c.n);
    if (repeat) {
      area.append(node('h2','Когда появилась первая подтверждённая карточка'));
      for (const [frame,n] of Object.entries(c.frames)) {
        bar(area,'После кадра №' + frame,n,c.n,n,null,Number(frame) === 3 ? 'highlight' : '');
      }
      area.append(node('p','Число записей, на которых расширение впервые закрепило карточку после указанного кадра.','hint'));
      show('videoLabel','Правильных закреплений с фото');
      show('videoScore',c.photos);
      show('videoReason','Ложных закреплений на посторонних роликах — ' + c.wrong + ' из ' + c.outside + '.');
      show('videoLimit','Здесь в базе есть та же запись. Результат нельзя переносить на всю ленту Shorts.');
    } else if (other) {
      area.append(node('h2','Верный фильм на первом месте'));
      bar(area,'Исходный формат',c.landscape,c.n,c.landscape,null,'reference');
      bar(area,'Вырезка 9:16',c.other,c.n,c.other,null,'highlight');
      show('videoLabel','Верных после вертикальной обрезки');
      show('videoScore',c.other);
      show('videoReason','Убрали проверяемый интервал с запасом 5 секунд и оставили 24 эталонных кадра на каждый фильм.');
      show('videoLimit','В галерее 26 трейлеров. У модели могли остаться подсказки по стилю той же записи.');
    } else {
      area.append(node('h2','Верный фильм на первом месте'));
      for (const [k,label] of [['captions','Субтитры'],['speech','Речь'],['frames','Кадры и названия'],['rrf','Речь и кадры, RRF']]) {
        bar(area,label,c.full[k][0],c.n,c.full[k][0],null,k === 'captions' ? 'highlight' : '');
      }
      show('videoLabel','Верных по готовым субтитрам');
      show('videoScore',c.full.captions[0]);
      show('videoReason','По расшифровкам Whisper верный фильм оказался первым в ' + c.full.speech[0] + ' случаях.');
      show('videoLimit','Галерея кадров отключена. CLIP сравнивает изображение с текстовыми представлениями названий.');
    }
  }
  switches('types',draw);
  draw('repeat');
}
function comparisonTable(id, title, labels, rows) {
  const table = node('table');
  table.append(node('caption',title,'sr'));
  const head = table.createTHead().insertRow();
  for (const label of labels) {
    const header = node('th', label);
    header.scope = 'col';
    head.append(header);
  }
  const body = table.createTBody();
  for (const [label,...values] of rows) {
    const row = body.insertRow();
    const header = node('th',label);
    header.scope = 'row';
    row.append(header);
    for (const value of values) row.append(node('td',value));
  }
  $(id).replaceChildren(table);
}
function compressionRows({compression, memory}) {
  const names = {exact:'Точный', sq8:'INT8', pca:'PCA', pq:'PCA + PQ', pq100:'PQ и пересчёт'};
  return Object.entries(names).map(([key,label]) => {
    const row = compression.results[key];
    return [label,number(memory[key]/1e6,1),row.same_first,Math.round(row.hit_at_10 * compression.questions),
      number(row.ndcg_at_10,3)];
  });
}
function montageRows({results}) {
  const names = {original:'Исходный',jpeg:'Повтор JPEG',drop:'Раз в 2 секунды',speed:'Скорость ×2',
    mirror:'Отражение',zoom:'Масштаб 125%',bar:'Полоса поверх'};
  return Object.entries(names).map(([key,label]) => {
    const row = results[key];
    return [label,row.correct,row.abstained,row.median_frame ?? '—',row.seconds_from_first ?? '—'];
  });
}
function diagnostics(extra) {
  if (!extra) return;
  const {compression, montage} = extra;
  const {exact, sq8} = compression.results;
  show('compressionScope','На ' + compression.questions +
    ' вопросах 2024 года сравнили варианты V3. Считаем, сколько раз первое место совпало с точным поиском и сколько раз верный фильм попал в десятку. Первое место может остаться прежним и при ошибке.');
  comparisonTable('compressionTable','Результаты гибрида BM25 и BGE на вопросах разработки',
    ['Индекс','МБ','Тот же лидер','Топ‑10','nDCG@10'],compressionRows(extra));
  show('compressionCost','В демо оставили точную матрицу. Медиана поиска с ней составила ' +
    number(exact.p50_ms,1) + ' мс, с INT8 — ' + number(sq8.p50_ms,1) +
    ' мс. Замер под нагрузкой включает слияние результатов и исключает кодирование вопроса и расчёт BM25.');
  $('compression').hidden = false;
  const v = montage.results;
  const tests = Object.values(v).filter(r => r.known);
  show('montageScope','Сколько из ' + v.original.known +
    ' знакомых трейлеров удалось подтвердить по вертикальному отрывку? На исходных кадрах решение и момент закрепления совпали с расширением на ' +
    montage.extension_id_and_frame_agree + ' из ' + (v.original.known + v.original.negative) + ' записей, включая посторонние.');
  comparisonTable('montageTable','Первое подтверждение после изменения записи',
    ['Вход','Верно','Отказ','Кадр','Секунд'],montageRows(montage));
  const mistakes = tests.some(r => r.incorrect || r.false);
  const outcome = mistakes ? 'При некоторых изменениях ролика система подтвердила неверный ответ.' :
    'Если знакомый трейлер не удавалось узнать, система воздерживалась от ответа. Ни в одном из вариантов она не закрепила название на посторонних роликах (' + v.original.negative + ' в каждой проверке).';
  show('montageFailures',outcome + ' Ложные закрепления на стоп-кадрах — ' + v.still.false + ' из ' +
    v.still.negative + ', на сборных нарезках — ' + v.montage.false + ' из ' + v.montage.negative + '.');
  $('montage').hidden = false;
}
async function start() {
  const snapshot = $('snapshot');
  const data = snapshot ? JSON.parse(snapshot.textContent) :
    await fetch('/results.json').then(response => {
      if (!response.ok) throw Error('Snapshot missing');
      return response.json();
    });
  textPanel(data);
  indexPanel(data);
  videoPanel(data);
  diagnostics(data.extra);
  show('hash','SHA-256 · ' + data.manifest.slice(0,12));
  $('hash').title = [data.manifest,data.extra?.sha256].filter(Boolean).join('\n');
  function open(section) {
    for (const item of document.querySelectorAll('main > section')) item.hidden = item.id !== section;
    toggle('sections',section);
  }
  switches('sections',open);
  $('loading').hidden = true;
  open('text');
}
if (typeof document === 'undefined') {
  module.exports = {summarize,ndcg,result,compressionRows,montageRows};
} else {
  start().catch(() => {
    show('loading','Не удалось прочитать результаты. Проверьте копию командой python3 -S run.py --audit.');
    $('loading').hidden = false;
  });
}
