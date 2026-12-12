'use strict';
const byId = id => document.getElementById(id);
const refresh = byId('refresh');
const demo = byId('demo');
const textTest = byId('text-test');
const version = chrome.runtime.getManifest().version;
byId('version').textContent = 'v' + version;
let samples = [];
let cursor = 0;
let connected = false;
let busy = false;

function line(id, value) {
  byId(id).textContent = value;
  byId(id).hidden = !value;
}

function count(n) {
  return Number.isSafeInteger(n) && n >= 0 ? n.toLocaleString('ru-RU') : null;
}

function controls(value) {
  busy = value;
  refresh.disabled = busy;
  demo.disabled = busy || !samples.length;
  textTest.disabled = busy || !connected;
}

function showLinks(online, local) {
  byId('links').hidden = !online;
  byId('local-link').hidden = !online;
  byId('photo-link').hidden = !local;
  byId('guide').hidden = !local;
}

function clearDemo() {
  byId('photo').hidden = true;
  byId('photo').removeAttribute('src');
  byId('report').hidden = true;
  line('outcome', '');
  line('match', '');
}

function describe(data) {
  const local = data.local_clip === true;
  const galleries = count(data.gallery_count);
  const pictures = count(data.photo_count);
  const cards = count(data.thumbnail_count);
  const current = typeof data.server_version === 'string' &&
    /^\d{1,4}(?:\.\d{1,5}){1,3}$/.test(data.server_version) ? data.server_version : '';
  const old = local && !galleries && Boolean(cards && data.thumbnail_count);
  const ready = local && !old;
  byId('connection').dataset.state = ready ? 'ready' : 'limited';
  line('status', !local ? 'Поиск по кадру отключён' : 'Поиск по кадру доступен');
  const facts = [];
  if (local && count(data.series_scene_shows) && data.series_scene_shows > 0) {
    facts.push('Сериалы со сценами · ' + count(data.series_scene_shows));
  }
  if (local && pictures && data.photo_count > 0) facts.push('Фото · ' + pictures);
  else if (local && cards && data.thumbnail_count > 0) facts.push('Карточки с фото · ' + cards);
  if (!local) facts.push('Текстовый поиск подключён');
  line('features', facts.join(' / '));
  let note = '';
  if (!local) {
    note = 'Нужна локальная модель CLIP. Запустите поиск в режиме с медиа через Open-ShortsTamer.command.';
  } else if (old) {
    note = 'Сервер отдаёт по одному фото. После обновления файлов перезапустите поиск на Mac и обновите вкладку Shorts.';
  } else if (cards === '0') {
    note = 'Каталог фотографий не подключён. Можно искать по кадру без фото.';
  } else if (galleries === '0' && cards) {
    note = 'Сейчас доступны только одиночные фото. Для листания нужны дополнительные иллюстрации.';
  } else if (data.movie_pair === false && data.film_poster_count > 0) {
    note = 'Совместная проверка постера и названия недоступна на этом сервере.';
  }
  if (local && Array.isArray(data.image_samples)) {
    data.image_samples.slice(0, 3).forEach((item, index) => {
      if (typeof item?.target_id === 'string' && /^tt[0-9]{7,12}$/.test(item.target_id)) samples.push(index);
    });
  }
  if (local && !samples.length && !note) note = 'В базе нет примера. Попробуйте свою картинку.';
  line('notice', note);
  const details = [current ? 'Сервер ' + current : 'Версия сервера неизвестна',
    data.corpus_mode === 'pilot' && 'Пилотная база',
    count(data.documents) && count(data.documents) + ' фрагментов',
    galleries && data.gallery_count > 0 && 'Галереи · ' + galleries,
    local && data.movie_pair === true && 'Постер и название',
    data.local_ocr === true && 'Надпись в кадре', data.audio === true && 'Речь'];
  line('model', details.filter(Boolean).join(' / '));
}

async function check() {
  if (busy) return;
  connected = false;
  samples = [];
  cursor = 0;
  controls(true);
  demo.hidden = true;
  showLinks(false, false);
  clearDemo();
  for (const id of ['features', 'notice', 'answer', 'model']) line(id, '');
  byId('connection').dataset.state = 'loading';
  line('status', 'Проверяю связь с Mac…');
  try {
    const data = await chrome.runtime.sendMessage({type:'health'});
    if (data?.status !== 'ok') throw Error();
    describe(data);
    connected = true;
    showLinks(true, data.local_clip === true);
    demo.hidden = !samples.length;
    demo.textContent = 'Проверить на кадре из базы';
  } catch {
    byId('connection').dataset.state = 'offline';
    line('status', 'Нет связи с поиском');
    line('notice', 'Откройте Open-ShortsTamer.command на Mac. Дождитесь запуска и нажмите ↻.');
  } finally { controls(false); }
}

async function testFrame(event) {
  if (!event.isTrusted || busy || !samples.length) return;
  controls(true);
  clearDemo();
  demo.textContent = 'Сравниваю кадр…';
  try {
    const result = await chrome.runtime.sendMessage({type:'frame-demo', index:samples[cursor]});
    if (typeof result?.dataUrl !== 'string' || result.dataUrl.length > 246000 ||
        !/^data:image\/jpeg;base64,\/9j\/[a-z0-9+/=]+$/i.test(result.dataUrl) ||
        typeof result.label !== 'string' || typeof result.matched !== 'boolean') throw Error();
    const photo = byId('photo');
    photo.onerror = () => { photo.hidden = true; };
    photo.src = result.dataUrl;
    photo.hidden = false;
    line('outcome', result.matched && result.label ? 'Кадр из базы узнан' :
      result.label ? 'Ответ отличается от примера' : 'Кадр из базы не узнан');
    line('match', result.label.slice(0, 140));
  } catch {
    line('outcome', 'Не удалось проверить кадр. Проверьте подключение кнопкой ↻.');
  } finally {
    byId('report').hidden = false;
    cursor = (cursor + 1) % samples.length;
    demo.textContent = samples.length > 1 ? 'Проверить другой кадр' : 'Повторить проверку';
    controls(false);
  }
}

async function testText(event) {
  if (!event.isTrusted || busy || !connected) return;
  controls(true);
  line('answer', 'Ищу пример по тексту…');
  try {
    const result = await chrome.runtime.sendMessage({type:'search', source:'manual',
      text:'Учёный превращается в огурец, чтобы избежать семейного разговора с психотерапевтом, и оказывается в канализации.'});
    if (!Array.isArray(result?.hits)) throw Error();
    const hit = result.hits[0];
    const label = [hit?.series_title, hit?.title].filter(v => typeof v === 'string').join(' · ');
    line('answer', label ? 'Первым найден ' + label.slice(0, 150) : 'Нет кандидатов.');
  } catch {
    line('answer', 'Не удалось проверить поиск по тексту.');
  } finally { controls(false); }
}

refresh.onclick = check;
demo.onclick = testFrame;
textTest.onclick = testText;
check();
