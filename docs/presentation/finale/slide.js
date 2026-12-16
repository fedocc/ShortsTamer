/* Локальная запись. Видео загружается только с диска и встраивается в копию при сохранении. */
function setupRecording(deck){
 const vid=$('#demo-loop'), picker=$('#pick-loop');
 const stock=()=>vid.canPlayType('video/mp4; codecs="avc1.64001f"') ?
  'data:video/mp4;base64,'+$('#copy-mp4').textContent :
  'data:video/webm;base64,'+$('#copy-webm').textContent;
 const present=()=>deck.index===15 && !document.hidden;
 const play=()=>{vid.muted=true;vid.play().catch(err=>{if(err.name!=='AbortError'&&present())vid.controls=true})};
 const pauseOrPlay=()=>vid.paused?play():vid.pause();
 const fit=()=>vid.classList.toggle('portrait',vid.videoWidth>0&&vid.videoWidth<vid.videoHeight);
 const custom=$('#replacement-clip');
 vid.addEventListener('loadedmetadata',fit);
 vid.addEventListener('click',()=>{if(!vid.controls)pauseOrPlay()});
 vid.addEventListener('keydown',e=>{if([' ','Enter'].includes(e.key)){e.preventDefault();e.stopPropagation();pauseOrPlay()}});
 deck.syncFilm=()=>{
  if(!present()){vid.pause();return}
  if(!vid.hasAttribute('src'))vid.src=custom.textContent||stock();
  vid.currentTime=0;vid.controls=false;
  play();
 };
 document.addEventListener('visibilitychange',()=>{
   if(!present())vid.pause();else play()
 });
 deck.recordingAction=e=>{
   if(e.shiftKey&&e.code==='KeyV'){picker.click();return}
   if(e.shiftKey&&e.code==='KeyS'){deck.save();return}
   pauseOrPlay()
 };
 picker.addEventListener('change',async()=>{
   const file=picker.files[0];picker.value='';if(!file)return;
   if(!/\.(?:mp4|webm|mov|m4v)$/i.test(file.name)){toast('Выберите файл MP4 или WebM.');return}
   if(file.size>120*1024*1024){toast('Для показа выберите ролик до 120 МБ.');return}
   try{
    const preview=document.createElement('video');preview.muted=true;preview.preload='auto';
    const url=URL.createObjectURL(file);
    try{
     await new Promise((ok,bad)=>{
      const timer=setTimeout(()=>bad(new Error('timeout')),10000);
      preview.onloadeddata=()=>{clearTimeout(timer);ok()};preview.onerror=()=>{clearTimeout(timer);bad()};
      preview.src=url;
     });
    }finally{preview.removeAttribute('src');preview.load();URL.revokeObjectURL(url)}
    const result=await new Promise((ok,bad)=>{
     const r=new FileReader();r.onload=()=>ok(r.result);r.onerror=bad;r.readAsDataURL(file);
    });
    const kind=/\.webm$/i.test(file.name)?'video/webm':/\.mov$/i.test(file.name)?'video/quicktime':'video/mp4';
    custom.textContent='data:'+kind+';base64,'+result.split(',')[1];
    if(!custom.textContent.endsWith(',')){
      const shows=JSON.parse($('#show').textContent), item=shows.cuts[15];
      item.cue='При поступлении новой реплики мы повторяем поиск по всей базе. Посмотрите, как меняются три варианта в панели.';
      item.why='Команда записала демонстрацию заранее. Если попросят показать новый запрос, откройте живой поиск на запасном слайде П09.';
      item.sources=['https://github.com/fedocc/ShortsTamer','docs/RETRIEVAL.md'];
      const notes=new DOMParser().parseFromString(JSON.parse($('#presenter-template').textContent),'text/html');
      const article=notes.querySelector('article[data-page="15"]');
      article.querySelector('.cue').textContent=item.cue;
      article.querySelector('details p').textContent=item.why;
      article.querySelector('details ul').replaceChildren(...item.sources.map(t=>h('li',t)));
      const encode=x=>JSON.stringify(x).replaceAll('<','\\u003c');
      $('#presenter-template').textContent=encode('<!doctype html>\\n'+notes.documentElement.outerHTML);
      $('#show').textContent=encode(shows);Object.assign(cuts[15],item);
      vid.src=custom.textContent;deck.syncFilm();toast('Ролик заменён. Shift+S сохранит копию презентации.');
    }
   }catch{toast('Браузер не открыл видео. Попробуйте MP4 с кодеком H.264.')}
 });
}
