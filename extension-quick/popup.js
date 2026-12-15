'use strict';
const key = 'shortsTamerLiveV2';
const button = document.getElementById('allow');
const info = document.getElementById('info');
async function render() {
  try {
    const allowed = (await chrome.storage.local.get(key))[key] === true;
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
chrome.storage.onChanged.addListener((changes,area) => { if (area === 'local' && changes[key]) render(); });
render();
