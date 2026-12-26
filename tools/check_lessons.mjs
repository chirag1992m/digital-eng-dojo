// Author check for the curriculum across all routes: node tools/check_lessons.mjs
// Every mission in every route needs a lesson. Every step must compute and draw for all settings, and its code lines must exist.
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const R = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const read = p => fs.readFileSync(p, 'utf8');
globalThis.window = globalThis;
(0, eval)(read(path.join(R, 'web', 'explain.js')));
const E = globalThis.Explain;

const routesDir = path.join(R, 'routes');
let scenes = 0, bad = 0, totalLessons = 0;
const no = (...a) => { bad++; console.log(...a); };

for (const rid of fs.readdirSync(routesDir).sort()) {
  const rdir = path.join(routesDir, rid);
  if (!fs.existsSync(path.join(rdir, 'route.py'))) continue;
  const before = new Set(Object.keys(E.all));
  const ldir = path.join(rdir, 'lessons');
  if (fs.existsSync(ldir)) {
    for (const f of fs.readdirSync(ldir).filter(x => x.endsWith('.js')).sort()) {
      (0, eval)(read(path.join(ldir, f)));
    }
  }
  const mdir = path.join(rdir, 'missions');
  const mids = fs.existsSync(mdir) ? fs.readdirSync(mdir).filter(m => fs.existsSync(path.join(mdir, m, 'mission.py'))).sort() : [];
  for (const m of mids) if (!E.all[m]) no(`${rid}/${m}`, 'has no lesson');
  const added = Object.keys(E.all).filter(k => !before.has(k));
  for (const id of added) {
    totalLessons++;
    const d = E.all[id];
    const src = {
      false: read(path.join(mdir, id, 'solution.py')),
      true: read(path.join(mdir, id, 'starter.py')),
    };
    let C = [{}];
    for (const p of d.params) C = C.flatMap(c => p.options.map(o => ({...c, [p.id]: o})));
    for (const c of C) {
      d.build(E.params(d, c)).forEach((s, i) => {
        scenes++;
        const at = `${rid}/${id} step ${i + 1} ${JSON.stringify(c)}`;
        try {
          E.lines(src[!!s.bug], s.code);
          const sc = new E.Scene(), ids = new Set();
          s.draw(sc);
          for (const it of sc.items) {
            if (ids.has(it.id)) no(at, 'duplicate id', it.id);
            ids.add(it.id);
            if ([...Object.values(it.n), ...(it.pts || [])].some(v => !Number.isFinite(v)) || /undefined|NaN|Infinity/.test(String(it.t ?? ''))) {
              no(at, 'bad value in', it.id);
            }
          }
          if (/undefined|NaN|Infinity/.test(s.say)) no(at, 'bad text');
          if (/undefined|NaN|Infinity/.test(s.eq || '')) no(at, 'bad eq');
          if (/undefined|NaN|Infinity/.test(s.dims || '')) no(at, 'bad dims');
        } catch (e) {
          no(at, e.message);
        }
      });
    }
  }
}
console.log(`${totalLessons} lessons, ${scenes} scenes, ${bad} problems`);
process.exit(bad ? 1 : 0);
