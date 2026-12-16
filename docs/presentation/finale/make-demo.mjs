// Rebuild the edit from the supplied two-minute reference and a recorded extension session.
// No credentials, web requests, or npm packages. Run with Node.js and FFmpeg.
import {fileURLToPath} from 'node:url';
import {spawnSync} from 'node:child_process';
import fs from 'node:fs';
import {createHash} from 'node:crypto';
import path from 'node:path';
const dir=path.dirname(fileURLToPath(import.meta.url));
const input=path.resolve(process.argv[2]||'ShortsTamer-Demo.mp4');
const out=path.resolve(process.argv[3]||'render');
fs.mkdirSync(out,{recursive:true});
function verify(file,expected) {
 const digest=createHash('sha256').update(fs.readFileSync(file)).digest('hex');
 if (digest!==expected)throw Error('Incorrect source file: '+file);
}
verify(input,'82c2caaec49eb73c08f9f5d48a3cbf7ceb6a0affac58f1ff342992c317508cca');
verify(path.join(dir,'subtitles.mp4'),'55fd0ea64a1a756a91b5256eb43ff6ae793658429a24bc876164fdf705fab6ca');
const all=JSON.parse(fs.readFileSync(path.join(dir,'cuts.json')));
const ff=(...args)=>{let r=spawnSync('ffmpeg',['-hide_banner','-v','error','-y',...args],{cwd:dir,stdio:'inherit'});if(r.status!==0)throw r.error||Error('FFmpeg code '+r.status)};
const enc=['-c:v','libx264','-preset','veryfast','-crf','17','-threads','4','-pix_fmt','yuv420p','-an'];
const z=k=>String(k).padStart(2,'0');
function segment({n,at,len},bg) {
 const file=path.join(out,'part'+z(bg)+'.mp4');
 const filter=`[1:v]split=2[a][b];[a]crop=432:598:228:60[shot];[b]crop=354:508:712:120[panel];[0:v]format=yuv420p[base];[base][shot]overlay=358:60:shortest=1[screen];[screen][panel]overlay=850:120:shortest=1[v];[v]drawbox=x=358:y=658:w=432:h=4:c=0x322d30:t=fill[mid];color=s=432x4:r=30:d=${len}:c=0xff5947[bar];[bar]format=yuva420p,geq=lum='lum(X,Y)':cb='cb(X,Y)':cr='cr(X,Y)':a='if(lte(X,432*T/${len}),255,0)'[tick];[mid][tick]overlay=358:658:shortest=1[out]`;
 ff('-loop','1','-framerate','30','-i','assets/bg'+z(bg)+'.png','-ss',String(at),'-t',String(len),'-i',input,'-filter_complex_threads','3','-filter_complex',filter,'-map','[out]','-frames:v',String(30*len),...enc,file);
 return file;
}
function join(parts,name) {
 const list=path.join(out,name+'.txt');
 fs.writeFileSync(list,parts.map(p=>'file '+path.basename(p)).join('\n')+'\n');
 ff('-f','concat','-safe','1','-i',list,'-an','-c','copy','-movflags','+faststart',path.join(out,name+'.mp4'));
}
const sub=path.join(out,'part19.mp4');
ff('-i','subtitles.mp4','-vf','scale=1280:720:flags=lanczos,fps=30,setsar=1','-frames:v','480',...enc,sub);
join([...all.live.map((k,i)=>segment(all.full[k-1],17+i)),sub],'ShortsTamer-28s');
if(!process.argv.includes('--short')) join(all.full.map(s=>segment(s,s.n)),'ShortsTamer-120s');
