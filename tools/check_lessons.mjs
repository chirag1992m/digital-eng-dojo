// Author check for the curriculum: node tools/check_lessons.mjs
// Every mission needs a lesson. Every step must compute and draw for all settings, and its code lines must exist.
import fs from 'node:fs';import path from 'node:path';import {fileURLToPath} from 'node:url';
const R=path.join(path.dirname(fileURLToPath(import.meta.url)),'..'),read=p=>fs.readFileSync(path.join(R,p),'utf8');
globalThis.window=globalThis;for(const n of['explain','lessons-1','lessons-2','lessons-3','lessons-4'])(0,eval)(read(`web/${n}.js`));
const E=globalThis.Explain;let scenes=0,bad=0;const no=(...a)=>{bad++;console.log(...a)};
for(const m of fs.readdirSync(path.join(R,'missions')))if(fs.existsSync(path.join(R,'missions',m,'mission.py'))&&!E.all[m])no(m,'has no lesson');
for(const[id,d]of Object.entries(E.all)){const src={false:read(`missions/${id}/solution.py`),true:read(`missions/${id}/starter.py`)};let C=[{}];for(const p of d.params)C=C.flatMap(c=>p.options.map(o=>({...c,[p.id]:o})));
 for(const c of C)d.build(E.params(d,c)).forEach((s,i)=>{scenes++;const at=`${id} step ${i+1} ${JSON.stringify(c)}`;try{E.lines(src[!!s.bug],s.code);const sc=new E.Scene(),ids=new Set();s.draw(sc);for(const it of sc.items){if(ids.has(it.id))no(at,'duplicate id',it.id);ids.add(it.id);if([...Object.values(it.n),...(it.pts||[])].some(v=>!Number.isFinite(v))||/undefined|NaN|Infinity/.test(String(it.t??'')))no(at,'bad value in',it.id)}if(/undefined|NaN|Infinity/.test(s.say))no(at,'bad text')}catch(e){no(at,e.message)}})}
console.log(`${Object.keys(E.all).length} lessons, ${scenes} scenes, ${bad} problems`);process.exit(bad?1:0);
