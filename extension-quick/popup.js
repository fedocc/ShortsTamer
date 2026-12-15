'use strict';
const key = 'shortsTamerLiveV2';
const button = document.getElementById('allow');
const info = document.getElementById('info');
const captions = document.getElementById('captions');
const ccKey = 'shortsTamerAutoCC';

async function showDatabase() {
  const status = document.getElementById('database');
  try {
    const response = await fetch('http://127.0.0.1:7344/health', {
      credentials:'omit', cache:'no-store', redirect:'error', referrerPolicy:'no-referrer',
      signal:AbortSignal.timeout(3000)
    });
    if (!response.ok) throw Error();
    const health = await response.json();
    if (health.status !== 'ok' || health.corpus_mode !== 'cmu') throw Error();
    if (health.retrieval_version !== 4) {
      status.textContent = 'Запущен старый сервер. Перезапустите ShortsTamer V4.';
    } else if (health.dialogue_windows > 0) {
      status.dataset.state = 'ready';
      status.textContent = health.episode_count ? 'Статьи, реплики и серии подключены' :
        'Статьи и реплики подключены';
    } else {
      status.textContent = health.episode_count ? 'Статьи и серии подключены. Базы реплик нет.' :
        'Работает поиск по статьям. Базы реплик нет.';
    }
  } catch {
    status.textContent = 'Нет связи с V4. Запустите ShortsTamer на компьютере.';
  } finally {
    if (!status.dataset.state) status.dataset.state = 'limited';
  }
}

showDatabase();
async function render() {
  try {
    const settings = await chrome.storage.local.get([key,ccKey]);
    const allowed = settings[key] === true;
    captions.checked = settings[ccKey] !== false;
    captions.disabled = false;
    button.textContent = allowed ? 'Отозвать разрешение' : 'Разрешить поиск';
    button.setAttribute('aria-pressed',String(allowed));
    info.textContent = allowed ? 'Нажмите «Что за фильм?» рядом с роликом. До трёх вариантов будут уточняться по ходу видео. Стоп или Escape завершает поиск.' :
      'Одно нажатие запускает поиск до смены ролика или остановки. На этом компьютере обрабатываются заголовок, описание, субтитры, кадры и короткие фрагменты звука плеера по мере просмотра. Микрофон не используется. Доступ можно отозвать в меню расширения.';
    button.disabled = false;
  } catch { info.textContent = 'Не удалось прочитать разрешение. Откройте расширение ещё раз.'; }
}
button.addEventListener('click',async e => {
  if (!e.isTrusted || button.disabled) return;
  button.disabled = true;
  try {
    if (button.getAttribute('aria-pressed') === 'true') await chrome.storage.local.remove(key);
    else await chrome.storage.local.set({[key]:true});
    await render();
  } catch { info.textContent = 'Не удалось изменить доступ. Попробуйте ещё раз.'; button.disabled = false; }
});
captions.addEventListener('change',async event => {
  if (!event.isTrusted) return;
  captions.disabled = true;
  try { await chrome.storage.local.set({[ccKey]:captions.checked}); }
  catch { captions.checked = !captions.checked; info.textContent = 'Не удалось сохранить настройку.'; }
  finally { captions.disabled = false; }
});
chrome.storage.onChanged.addListener((changes,area) => {
  if (area === 'local' && (changes[key] || changes[ccKey])) render();
});
render();
