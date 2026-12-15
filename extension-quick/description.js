'use strict';

// Called only for a user-initiated lookup. Never opens a description, reads
// comments or consults the page-wide title (which can lag Shorts navigation).
const ShortsDescription = (() => {
  const reels = 'ytd-reel-video-renderer, ytm-reel-video-renderer, ytd-reel-video-renderer-view-model';
  const skip = 'nav, [contenteditable=true], #comments, ytd-comments, ' +
    'ytd-comment-thread-renderer, ytm-comment-thread-renderer, #channel-name, ytd-channel-name, ' +
    'yt-shorts-channel-bar-view-model, a[href^="/@"], a[href^="/channel/"], #actions';
  const titles = 'yt-shorts-video-title-view-model, .ytShortsVideoTitleViewModelShortsVideoTitle, ' +
    '#video-title, [data-testid="shorts-title"], #title yt-formatted-string';
  const descriptions = '#description yt-formatted-string, #description .yt-core-attributed-string, ' +
    '#description-text, [data-testid="shorts-description"], .reel-player-overlay-description, #description';
  const key = value => value.toLowerCase().replace(/[^\p{L}\p{N}]/gu, '');
  const noise = new Set(`youtube youtubeshorts ytshorts short shorts shortvideo shortsvideo shortsfeed viral
    trending trend fyp foryou foryoupage reel reels clip clips edit edits movie movies film films cinema
    scene scenes moviescene moviescenes movieclip movieclips filmclip filmclips tv tvshow tvshows series
    funny meme memes comedy anime cartoon cartoons 4k hd action horror drama trailer music video videos
    channel subscribe like likes follow viralvideo tiktok instagram entertainment bestmovies moviename
    кино фильм фильмы сериал сериалы мульты мульт мультфильм мультфильмы мультсериал мультсериалы аниме
    комедия комедии юмор прикол приколы мем мемы шортс шорт рек реки рекомендации втоп топ тренды тренд
    нарезка нарезки боевик драма ужасы трейлер видео музыка интересное чтозафильм какназываетсяфильм
    названиефильма название вкомментариях вописании впрофиле смотривописании unknown whatsthismovie
    названиефильмавкомментариях названиефильмавописании подписка лайк названиеканала канал мойканал
    кинонарезки киномомент киномоменты моментыизфильмов лучшиефильмы киносериал киносериалы`
    .split(/\s+/u));
  const generic = k => noise.has(k.replace(/20\d\d$/u,'')) ||
    /^(?:сцена|отрывок|момент)(?:из(?:фильма|кино|сериала))?$/u.test(k);
  const marker = /(?:^|[^\p{L}\p{N}])(?:название(?:\s+(?:фильма|сериала|мультфильма|мультсериала))?|фильм|кино|сериал|мультфильм|мультсериал|(?:movie|film|series|tv show|show)(?:\s+(?:name|title))?|title|name of the (?:movie|film|show))\s*[:=–—-]+\s*(.+)/iu;

  function visible(element, clip, id) {
    if (element.closest(skip + ', [hidden], [aria-hidden=true]') || element.closest(reels) !== clip.video.closest(reels)) return false;
    const owner = element.closest('[video-id], [data-video-id]');
    if (owner && (owner.getAttribute('video-id') || owner.getAttribute('data-video-id')) !== id) return false;
    const style = getComputedStyle(element);
    if (style.display === 'none' || style.visibility !== 'visible' || style.opacity === '0' ||
        element.checkVisibility?.({checkOpacity:true,checkVisibilityCSS:true}) === false) return false;
    const box = element.getBoundingClientRect();
    return Math.max(0,box.left) < Math.min(innerWidth,box.right) &&
      Math.max(0,box.top) < Math.min(innerHeight,box.bottom);
  }

  function verifiedMeta(id) {
    if (!document.head) return false;
    const links = Array.from(document.head.querySelectorAll('link[rel="canonical"], meta[property="og:url"]'));
    if (!links.length) return false;
    return links.every(link => {
      try {
        const url = new URL(link.href || link.content);
        return url.protocol === 'https:' && /^(?:www\.|m\.)?youtube\.com$/.test(url.hostname) &&
          (url.pathname.replace(/\/$/,'') === '/shorts/' + id ||
           url.pathname === '/watch' && url.searchParams.get('v') === id);
      } catch { return false; }
    });
  }

  function read(clip) {
    const empty = {text:'', title:'', hints:[]};
    const live = ShortsCapture.current();
    if (!clip?.scope || !live || live.key !== clip.key || live.video !== clip.video ||
        live.source !== clip.source || live.scope !== clip.scope) return empty;
    const id = clip.key.slice('youtube:'.length);
    const meta = verifiedMeta(id);
    const hints = [], quoted = [], tags = [], context = new Set(), seen = new Set();
    let mentioned = '';
    // A broad Shorts container can contain preloaded neighbours. Without an
    // individual renderer, only use its overlay if it has exactly this player.
    const players = !clip.video.closest(reels) && clip.scope.querySelectorAll('video');
    const scoped = !players || players.length === 1 && players[0] === clip.video;

    function add(value) {
      const title = value.replace(/\s*\(?\b(?:19|20)\d\d\)?\s*$/u,'')
        .replace(/^[\s"'«“„]+|[\s"'»”.,!…]+$/gu,'');
      const k = key(title);
      if (hints.length >= 6 || k.length < 2 || !/\p{L}/u.test(k) || title.length > 90 ||
          generic(k) || seen.has(k)) return;
      seen.add(k);
      hints.push(title);
    }

    function clean(raw) {
      const lines = raw.slice(0,3000).normalize('NFC')
        .replace(/[\p{Cf}\p{Extended_Pictographic}\uFE0F]/gu,' ')
        .replace(/(?:https?:\/\/|www\.|\b[\w.-]+\.(?:me|com|net|org|ru|be|io|tv|to)\b)\S*|@\S+/giu,' ')
        .split(/[\r\n|•]+/u);
      const useful = [];
      for (let line of lines) {
        if (/^(?:Enjoy the videos and music you love|На YouTube вы можете)/iu.test(line)) continue;
        line = line.replace(/(?:^|\s)(?:подпиш[иу]\S*|подписывай\S*|поддержать канал|донат|ставь лайк|ссылка в|мой канал|реклама|subscribe|follow me|like and share)(?:\s|$).*/iu,'');
        line = line.replace(/#([\p{L}\p{N}_]+)/gu, (_,tag) => {
          const label = tag.replace(/_/g,' ').replace(/(\p{Ll})(\p{Lu})/gu,'$1 $2').trim();
          if (context.size < 32 && label.length <= 90) context.add(label);
          if (key(label).length >= 3 && !generic(key(label))) tags.push(label);
          return ' ';
        }).replace(/\s+/gu,' ').replace(/^[\s.,–—-]+|[\s–—-]+$/gu,'');
        if (!line || generic(key(line)) || !/\p{L}/u.test(line)) continue;
        useful.push(line);
        const marked = line.match(marker)?.[1];
        // A clearly labelled release may be newer than either database.
        // Only accept a whole field, never an arbitrary phrase from the plot.
        if (marked && !mentioned && /^(?:название (?:фильма|сериала)|фильм|сериал|movie(?: title)?|film)\s*[:=–—-]/iu.test(line)) {
          const value = marked.replace(/^[«"“„]|[»"”]$/gu,'').replace(/\s*\((?:19|20)\d{2}\)\s*$/u,'')
            .replace(/[»"”]$/u,'').trim();
          if (/^\p{Lu}[\p{L}\d .,'’&:!?–-]{2,62}$/u.test(value) && value.split(' ').length <= 8 &&
              !generic(key(value)) && !/(?:коммент|профил|канал|ссылк|описани|био|закреп|подпис|смотр|угадай|названи|не зна|unknown|comment|link in|subscribe|[?])/iu.test(value))
            mentioned = value;
        }
        const quotes = [...(marked || line).matchAll(/«([^»]{2,90})»|"([^"]{2,90})"|“([^”]{2,90})”|„([^“]{2,90})“/gu)];
        for (const match of quotes) {
          const value = match.slice(1).find(Boolean);
          if (marked) add(value);
          else quoted.push(value);
        }
        if (marked && !quotes.length) {
          const names = marked.split(/\s+[–—]\s+|[;!]|\s*\((?:19|20)\d\d\)|\s+\bS\d+E\d+|\s+(?:сезон|серия|season|episode)\s+\d/iu)[0];
          for (const name of names.split(/\s+\/\s+/u)) add(name);
        } else if (!quotes.length) {
          const dated = line.match(/^(.{2,90}?)\s*\((?:19|20)\d\d\)/u);
          if (dated) add(dated[1]);
        }
      }
      return useful.join(' ');
    }

    function field(selector, name) {
      for (const el of scoped ? clip.scope.querySelectorAll(selector) : []) {
        if (!visible(el,clip,id) || el.querySelector(skip)) continue;
        const text = clean(el.innerText || '');
        if (text) return text;
      }
      if (!meta) return '';
      const el = document.head.querySelector('meta[property="og:' + name + '"], meta[name="' + name + '"]');
      return clean(el?.content || '');
    }
    const title = field(titles,'title').slice(0,160).trim();
    let description = field(descriptions,'description');
    if (title && description.startsWith(title + ' ')) description = description.slice(title.length + 1);
    for (const name of quoted) add(name);
    // A standalone title is a weaker candidate than a labeled or quoted one.
    // Avoid treating arbitrary sentences in the overlay as movie names.
    const short = title.split(' ');
    if (short.length <= 6 && /^\p{Lu}/u.test(title) &&
        short.every(w => /^(?:\p{Lu}[\p{L}\p{N}'’-]*|\d+|and|the|of|in|a|to|и|в|на|из)$/u.test(w))) add(title);
    for (const tag of tags) add(tag);
    const parts = [];
    // Keep an explicit title even if it appeared near the end of a long blurb.
    const prefix = key((title + ' ' + description).slice(0,400));
    for (const item of [title, ...hints.filter(h => !prefix.includes(key(h))), description]) {
      if (item && !parts.some(part => key(part).includes(key(item)))) parts.push(item);
    }
    const text = parts.join(' ').slice(0,400).trim();
    // Generic tags can qualify an ambiguous name without reaching the plot search.
    return {text, title, hints, ...(text && context.size ? {tags:[...context]} : {}),
      ...(mentioned ? {mentioned} : {})};
  }

  return {read};
})();
