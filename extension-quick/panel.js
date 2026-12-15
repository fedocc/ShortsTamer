(() => {
  'use strict';
  if (window !== window.top || document.getElementById('shortstamer-quick')) return;
  const consentKey = 'shortsTamerLiveV2';
  const ccKey = 'shortsTamerAutoCC';
  const host = document.createElement('div');
  host.id = 'shortstamer-quick';
  host.hidden = true;
  const root = host.attachShadow({mode:'closed'});
  const sheet = new CSSStyleSheet();
  sheet.replaceSync(shortsStyle);
  root.adoptedStyleSheets = [sheet];
  function el(tag, name, text) {
    const node = document.createElement(tag);
    node.className = name;
    if (text) node.textContent = text;
    return node;
  }
  function button(name, text, label, action) {
    const node = el('button',name,text);
    node.type = 'button';
    node.setAttribute('aria-label',label);
    node.addEventListener('click', event => {
      if (event.isTrusted && document.visibilityState === 'visible' && !host.hidden) action();
    });
    return node;
  }
  const panel = el('aside','panel');
  panel.lang = 'ru';
  panel.setAttribute('aria-label','ShortsTamer');
  const dock = el('div','dock');
  const main = button('ask','','Что за фильм?', () => view === 'consent' ? stop() : ask());
  const mark = el('span','mark');
  mark.setAttribute('aria-hidden','true');
  mark.append(el('i','stub'));
  const label = el('span','label','Что за фильм?');
  main.append(mark,label);
  const options = button('options','','Настройки ShortsTamer', () => {
    if (job?.busy) return stop();
    if (view === 'settings') return stop();
    showSettings();
  });
  options.setAttribute('aria-expanded','false');
  const region = el('div','region');
  region.setAttribute('aria-live','polite');
  const close = button('close','','Закрыть', () => stop());
  const tray = el('div','tray');
  tray.hidden = true;
  tray.append(region,close);
  dock.append(main,options);
  panel.append(dock,tray);
  root.append(panel);
  document.documentElement.append(host);
  let page = '', job = null, view = '', hiddenFor = '', revision = 0;
  let previousPosition = '';
  const route = () => location.pathname.match(/^\/shorts\/([\w-]{1,95})\/?$/)?.[1] || '';

  function phase(text = 'Что за фильм?') {
    const busy = Boolean(job?.busy);
    dock.dataset.busy = String(busy);
    label.textContent = text;
    main.setAttribute('aria-label', busy ? text + ' Нажмите для отмены' : text);
    main.title = busy ? 'Остановить поиск' : 'Найти фильм по текущему ролику';
    label.setAttribute('aria-live','polite');
    options.setAttribute('aria-label', busy ? 'Остановить поиск' : 'Настройки ShortsTamer');
    options.title = busy ? 'Остановить поиск' : 'Настройки ShortsTamer';
  }

  function display(type, ...children) {
    view = type;
    tray.hidden = !type;
    tray.dataset.kind = type;
    options.setAttribute('aria-expanded',String(type === 'settings'));
    region.replaceChildren(...children);
    region.scrollTop = 0;
  }

  function stop(focus = true) {
    ++revision;
    job?.controller.abort();
    job = null;
    phase();
    display('');
    if (focus && !host.hidden) main.focus({preventScroll:true});
  }

  function box(title, detail, ...actions) {
    const node = el('section','notice');
    node.append(el('h3','',title),el('p','',detail),...actions);
    return node;
  }
  const consentText = 'Одно нажатие запускает поиск до смены ролика или остановки. На этом компьютере обрабатываются заголовок, описание, субтитры, кадры и короткие фрагменты звука плеера по мере просмотра. Если доступны субтитры, включу их на время поиска. Автовключение и доступ можно отключить в меню расширения. Микрофон не используется.';
  function consent() {
    const accept = button('primary','Разрешить и найти','Разрешить и найти', async () => {
      const current = revision;
      accept.disabled = true;
      try {
        await chrome.storage.local.set({[consentKey]:true});
        if (current === revision && view === 'consent') ask();
      } catch {
        if (current === revision) failure('permission');
      }
    });
    display('consent',box('Узнать фильм?',consentText,accept,
      button('subtle','Не сейчас','Не сейчас', () => stop())));
    accept.focus({preventScroll:true});
  }
  async function showSettings() {
    stop(false);
    const current = revision;
    try {
      const allowed = (await chrome.storage.local.get(consentKey))[consentKey] === true;
      if (current !== revision) return;
      const name = allowed ? 'Отозвать разрешение' : 'Настроить доступ';
      const permission = button('secondary', name,name, async () => {
        if (!allowed) return consent();
        try {
          await chrome.storage.local.remove(consentKey);
          if (current === revision) stop();
        } catch { failure('permission'); }
      });
      const hide = button('subtle','Скрыть до следующего ролика','Скрыть до следующего ролика', () => {
        hiddenFor = page;
        stop(false);
        host.hidden = true;
      });
      display('settings',box('ShortsTamer',allowed ?
        'Доступ разрешён. Поиск работает только по нажатию и обрабатывает данные на этом компьютере.' :
        'Для поиска потребуется ваше разрешение.', permission,hide));
      permission.focus({preventScroll:true});
    } catch { if (current === revision) failure('permission'); }
  }

  function failure(code) {
    stop(false);
    const messages = {
      offline:['Нет связи с ShortsTamer','Запустите Open-ShortsTamer-Live.command на Mac.'],
      permission:['Не удалось сохранить доступ','Проверьте, включено ли расширение, и обновите вкладку.'],
      empty:['Не удалось прочитать ролик','Воспроизведите видео или включите субтитры и попробуйте ещё раз.'],
      none:['Совпадений пока нет','Попробуйте ещё раз на другой сцене или реплике.'],
      search:['Поиск прервался','Попробуйте другой момент ролика.']
    };
    display('error',box(...messages[code],button('secondary','Попробовать снова','Повторить поиск',ask)));
  }

  function card(item, reply, task) {
    const article = el('article','card');
    article.dataset.key = item.key;
    const art = el('div','art');
    art.setAttribute('aria-hidden','true');
    const fallback = el('span','initial', Array.from(item.title)[0].toUpperCase());
    art.append(fallback);
    if (item.photo) {
      reply.photo(item.photo,item.cmu).then(src => {
        if (!src || job !== task) return;
        const img = el('img','poster');
        img.alt = '';
        img.onload = () => { if (job === task) art.replaceChildren(img); };
        img.src = src;
      }).catch(() => {}); // The film is still useful if its poster is missing.
    }
    const info = el('div','info');
    info.append(el('span','caption',item.reason));
    const title = el('h3','title',item.title);
    info.append(title);
    if (item.meta) info.append(el('p','meta',item.meta));
    if (item.url) {
      const link = el('a','external',item.link);
      link.href = item.url;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      link.setAttribute('aria-label',item.title + ' · ' + item.link);
      info.append(link);
    }
    article.append(art,info);
    return article;
  }

  function present(reply, task) {
    if (job !== task || !task.busy) return;
    if (reply.restart) {
      task.pending = null;
      task.shown = '';
      phase('Ищу фильм…');
      display('');
      return;
    }
    if (reply.error) {
      if (view !== 'results') phase('Жду подсказку…');
      return;
    }
    if (view === 'results' && region.matches(':hover, :focus-within')) {
      task.pending = reply;
      return;
    }
    task.pending = null;
    const signature = JSON.stringify(reply.items.map(i => [i.key,i.title,i.meta,i.url,i.reason]));
    phase(reply.more ? 'Слушаю дальше…' : 'Уточняю…');
    if (task.shown === signature) return;
    task.shown = signature;
    if (view !== 'results') display('results');
    const before = new Map(Array.from(region.children, node => [node,node.getBoundingClientRect().top]));
    const ordered = reply.items.map((item,index) => {
      const current = Array.from(before.keys()).find(n => n.dataset.key === item.key &&
        n.querySelector('.title').textContent === item.title && n.querySelector('a')?.href === item.url &&
        (n.querySelector('.meta')?.textContent || '') === item.meta);
      const node = current || card(item,reply,task);
      const badge = node.querySelector('.caption');
      if (badge.textContent !== item.reason) badge.textContent = item.reason;
      badge.hidden = index !== 0;
      return node;
    });
    const top = region.scrollTop;
    for (const old of before.keys()) if (!ordered.includes(old)) old.remove();
    ordered.forEach((node,i) => {
      if (region.children[i] !== node) region.insertBefore(node,region.children[i] || null);
    });
    region.scrollTop = top;
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    for (const node of ordered) {
      if (!before.has(node)) continue;
      const delta = before.get(node) - node.getBoundingClientRect().top;
      if (Math.abs(delta) > 1) node.animate([{transform:'translateY('+delta+'px)'},{transform:'none'}],
        {duration:420,easing:'cubic-bezier(.22,.75,.22,1)'});
    }
  }

  function flush() { if (job?.pending) present(job.pending,job); }
  region.addEventListener('pointerleave',() => requestAnimationFrame(flush));
  region.addEventListener('focusout',() => requestAnimationFrame(flush));

  async function ask() {
    if (job?.busy) return stop();
    stop(false);
    const token = revision;
    let settings;
    try { settings = await chrome.storage.local.get([consentKey,ccKey]); }
    catch { if (token === revision) failure('permission'); return; }
    if (token !== revision || route() !== page || host.hidden) return;
    if (settings[consentKey] !== true) return consent();
    const clip = ShortsCapture.current();
    if (!clip || clip.key !== 'youtube:' + page) return failure('empty');
    const task = job = {busy:true,clip,controller:new AbortController()};
    if (settings[ccKey] !== false) task.closeCC = ShortsCapture.enableCaptions(clip,task.controller.signal);
    phase('Ищу фильм…');
    display('');
    main.focus({preventScroll:true});
    task.live = ShortsSession.start(clip,task.controller,reply => present(reply,task),code => {
      if (job !== task) return;
      if (view !== 'results') return failure(code);
      task.controller.abort();
      task.busy = false;
      phase();
    });
  }

  // Follow the player, allowing space for the reaction rail and page arrows.
  // Narrow windows get a short, scrollable sheet and no invisible click target.
  function position() {
    if (host.hidden) return;
    const rect = ShortsCapture.current()?.video.getBoundingClientRect();
    if (!rect && previousPosition) return;
    const w = innerWidth, h = innerHeight;
    const right = rect ? w - rect.right - 90 : w / 2 - 100;
    const left = rect ? rect.left - 28 : 0;
    const side = right >= 274 ? 'right' : left >= 274 ? 'left' : 'overlay';
    const width = Math.min(328,w - 24,side === 'overlay' ? 314 : side === 'right' ? right : left);
    const x = side === 'right' ? (rect ? rect.right + 78 : w - width - 18) :
      side === 'left' ? rect.left - width - 16 : 12;
    const y = Math.max(12, Math.min(h - 74, side === 'overlay' ? (h < 480 ? 60 : 94) :
      Math.max(72, Math.min((rect?.top || 0) + (rect?.height || h) * .12,h * .23))));
    const key = [x,y,width,h,side].join('/');
    if (key === previousPosition) return;
    previousPosition = key;
    panel.dataset.side = side;
    panel.style.left = Math.round(x) + 'px';
    panel.style.top = Math.round(y) + 'px';
    panel.style.width = Math.floor(width) + 'px';
    panel.style.setProperty('--room', Math.max(54,Math.floor(h - y - 78)) + 'px');
  }
  function sync() {
    const id = route();
    const playing = job?.busy && id === page && ShortsCapture.current();
    const previous = job?.clip;
    if (id !== page || (playing && previous && (previous.video !== playing.video ||
        previous.source !== playing.source || previous.scope !== playing.scope))) {
      stop(false);
      hiddenFor = '';
      page = id;
      previousPosition = '';
    }
    host.hidden = !id || hiddenFor === id || (!document.hasFocus() && !previousPosition);
    if (!host.hidden && document.visibilityState === 'visible' && document.hasFocus()) position();
  }
  function interrupt() { job?.live?.suspend(); }
  root.addEventListener('keydown', e => {
    e.stopPropagation();
    if (e.key === 'Escape' && (view || job?.busy)) { e.preventDefault(); stop(); }
  });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && (view || job?.busy) && !document.fullscreenElement) stop(false);
  });
  document.addEventListener('yt-navigate-start', () => stop(false));
  document.addEventListener('yt-navigate-finish',sync);
  document.addEventListener('visibilitychange',() => document.hidden ? interrupt() : sync());
  window.addEventListener('blur',interrupt);
  window.addEventListener('pagehide',() => stop(false));
  for (const event of ['resize','pageshow','popstate','focus']) window.addEventListener(event,sync);
  chrome.storage.onChanged.addListener((changes,area) => {
    if (area !== 'local') return;
    if (changes[consentKey] && changes[consentKey].newValue !== true) stop(false);
    if (changes[ccKey]?.newValue === false) job?.closeCC?.();
  });
  phase();
  setInterval(sync,500);
  sync();
})();
