'use strict';

// shortsTitles is generated at build time. No page data or remote lookups here.
const ShortsTitles = (() => {
  const words = s => s.normalize('NFKC').toLowerCase().replace(/ё/g, 'е')
    .replace(/[^\p{L}\p{N}]+/gu, ' ').trim();
  const key = s => words(s).replaceAll(' ', '');
  const index = new Map();
  // These names are sufficiently distinctive to stand alone in a hashtag.
  // Common words such as Friends, House, Начало and Брат need a label or year.
  const distinctive = new Set((
    'симпсоны симсоны симпсони simpsons гриффины грифины футурама футуррама futurama spongebob ' +
    'спанчбоб спонжбоб ванпанчмен ванпанчман сверхъестественное сверхестественное мандалорец ' +
    'уэнсдей уэнсдэй уэнздей венздей матрица интерстеллар интерстелар интерстеллер interstellar ' +
    'interstelar дэдпул дедпул deadpool терминатор оппенгеймер опенгеймер oppenheimer касабланка ' +
    'титаник inception шерлок').split(' '));
  // Known collisions with releases outside this small local catalogue.
  const needsYear = new Set(['Venom', 'Stalker', 'Invincible', 'One Piece', 'Scream', 'Godzilla',
    'The Count of Monte Cristo', 'The Professional', 'Cinderella', 'A Star Is Born', 'The Karate Kid']);
  const premiere = {tt0290978:2001, tt0386676:2005, tt0056751:1963, tt0436992:2005, tt11737520:2023};

  function prepare() {
    if (index.size) return;
    for (const row of shortsTitles) {
      const [, title, , ...aliases] = row;
      for (const name of [title, ...aliases]) {
        const k = key(name);
        if (!index.has(k)) index.set(k, new Map());
        index.get(k).set(row[0], {row, name});
      }
    }
  }

  function match(description) {
    prepare();
    const text = typeof description?.text === 'string' ? description.text.slice(0,400) : '';
    const title = typeof description?.title === 'string' ? description.title.slice(0,160) : '';
    const hints = Array.isArray(description?.hints) ? description.hints.slice(0,6) : [];
    const tags = Array.isArray(description?.tags) ? description.tags.slice(0,32).filter(t => typeof t === 'string') : [];
    const full = words([title, text, ...tags].join(' '));
    const filmContext = /(?:^| )(?:фильм[аые]?|кино|кинотеатр|кинонарезки|ужасы|киномомент|movies?|cinema|films?|horror|movieclips?)(?: |$)/u.test(full);
    const tagged = new Set([...tags, ...[title,text].flatMap(value =>
      Array.from(value.matchAll(/#([\p{L}\p{N}_]+)/gu), m => m[1]))].map(key));
    const sawReference = /(?:^| )(?:jigsaw|джигсо|джон ?крамер|john ?kramer|tobin ?bell|тобин ?белл|sawx|пиласпираль)(?: |$)/u.test(full);
    const sawTag = tagged.has('пила') || tagged.has('saw');
    const hits = new Map();

    function check(raw, labelled = false) {
      if (typeof raw !== 'string' || raw.length > 120 || /[@/]|https?:/iu.test(raw)) return;
      const clean = words(raw);
      const base = clean.replace(/ (?:19|20)\d{2}$/u, '');
      const k = key(base);
      const matches = index.get(k);
      if (!matches || k.length < 3 || !/\p{L}/u.test(k)) return;
      // Preserve years even when the description parser has removed them from
      // its hints. Never use an unrelated date elsewhere in the description.
      const year = Number(clean !== base ? clean.slice(-4) :
        full.match(new RegExp('(?:^| )' + base + ' ((?:19|20)[0-9]{2})(?: |$)', 'u'))?.[1]);
      const rows = [...matches.values()].filter(({row:[id, , date]}) =>
        !year || year === (date ?? premiere[id]));
      if (rows.length !== 1) return; // A remake or two series with the same title.
      const {row:[id, original, date, translated], name} = rows[0];
      if (!year && needsYear.has(original)) return;
      const standalone = /^(?:Пила|Пчеловод|Saw|The Beekeeper)$/u.test(title.trim()) && key(title) === k;
      // A franchise hashtag may cover several instalments. It cannot
      // identify the original 2004 release, even if its lead actor is tagged.
      if (original === 'Saw' && !year && /^(пила|saw)$/u.test(k) &&
          (sawReference || (sawTag && /^(?:Пила|Saw)\s/u.test(title) &&
            /(?:^| )(?:edit|эдит|монтаж)(?: |$)/u.test(full)))) {
        if (!hits.has(id)) hits.set(id, {title:'Пила', target_scope:'franchise', franchise:true,
          thumbnail:false, explicit:true});
        return;
      }
      const context = standalone || (filmContext && ['Saw', 'The Beekeeper'].includes(original)) ||
        (original === 'The Beekeeper' &&
          /(?:^| )(?:ст[еэ]й?тх?[еэ]м[а-я]*|statham|адам кл[еэ]й|adam clay)(?: |$)/u.test(full));
      if (!year && !labelled && !context && !distinctive.has(k) &&
          (!translated || !words(name).includes(' ') || k.length < 6)) return;
      const display = translated || original;
      const item = {title:display, target_id:id, thumbnail:true, explicit:true,
        imdb_url:'https://www.imdb.com/title/' + id + '/'};
      hits.set(id, date ? {...item, target_scope:'movie', year:date} :
        {...item, target_scope:'series', series_title:display, series_imdb_id:id});
    }

    // Only inspect complete title candidates. Do not locate arbitrary names
    // inside prose, e.g. “House” in a caption or “Брат” in a plot summary.
    for (const field of new Set([title, text])) {
      const label = /(?:^|[^\p{L}\p{N}])(?:название(?: фильма| сериала)?|фильм|кино|сериал|мультфильм|мультсериал|movie|film|series|tv show|title|movie name|movie title)\s*[:=–—-]+\s*([^#;\n|]+)/iu;
      const quotedTitle = field.match(/(?:фильм[ае]?|кино|сериал[ае]?|movie|film|series)\s+[«"“„]([^»"”“]+)[»"”“]/iu);
      if (quotedTitle) check(quotedTitle[1], true);
      const named = field.match(label)?.[1];
      if (named) {
        const value = named.split(/\s+[–—]\s+|\s+S\d+E\d+|\s+(?:сезон|серия|season|episode)\s+\d/iu)[0];
        for (const part of value.split(/\s+\/\s+/u)) check(part, true);
        const quoted = named.match(/^[«"“„]([^»"”“]+)[»"”“]/u);
        if (quoted) check(quoted[1], true);
      }
    }
    if (hits.size) return [...hits.values()].slice(0,3);
    for (const hint of hints) check(hint);
    for (const tag of tagged) check(tag);
    for (const field of new Set([title, text])) {
      const dated = field.match(/^(.{2,90}?)\s*\(((?:19|20)[0-9]{2})\)/u);
      if (dated) check(dated[1] + ' ' + dated[2]);
      check(field.split(/#|\s+[–—|]\s+|\s+S\d+E\d+|\s+(?:сезон|серия|season|episode)\s+\d/iu)[0]);
    }
    // Keep an explicit but unindexed work as an attribution to the uploader.
    // It has no assumed year, poster or IMDb identity.
    if (!hits.size && description?.mentioned && !index.has(key(description.mentioned))) {
      return [{title:description.mentioned, explicit:true, thumbnail:false}];
    }
    return [...hits.values()].slice(0,3);
  }
  return {match};
})();
