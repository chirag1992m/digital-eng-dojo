(()=>{
const {Chart,fmt,esc}=Charts,$=(s,r=document)=>r.querySelector(s),$$=(s,r=document)=>[...r.querySelectorAll(s)],app=$('#app');
let S,BY,RBY,cur=null;
const loadedLessons=new Set();

const api=async(p,b)=>{const r=await fetch('/api/'+p,b?{method:'POST',headers:{'X-Lab':'1','Content-Type':'application/json'},body:JSON.stringify(b)}:{});const j=await r.json();if(!r.ok)throw Error(j.error||r.status);return j};
const toast=m=>{$$('.toast').forEach(t=>t.remove());const t=document.createElement('div');t.className='toast';t.setAttribute('role','status');t.textContent=m;document.body.append(t);setTimeout(()=>t.remove(),4200)};
const inl=s=>esc(s).replace(/`([^`]+)`/g,(_,c)=>'<code>'+c.replace(/\*/g,'&#42;').replace(/_/g,'&#95;')+'</code>').replace(/\*\*([^*]+)\*\*/g,'<b>$1</b>').replace(/(^|\W)\*([^*\s][^*]*)\*/g,'$1<em>$2</em>').replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g,'<a href="$2" target="_blank" rel="noopener">$1</a>');
const md=t=>{const parts=(t||'').trim().split(/(?:^|\n)```(\w*)\n([\s\S]*?)\n```(?=\n|$)/);let out='';
  for(let i=0;i<parts.length;i+=3){
    const txt=(parts[i]||'').trim();
    if(txt)out+=txt.split(/\n\s*\n/).map(p=>/^\s*###\s+/.test(p)?`<h4 class="mh">${inl(p.replace(/^\s*###\s+/,''))}</h4>`:/^\s*> /.test(p)?`<blockquote>${p.trim().split(/\n/).map(l=>inl(l.replace(/^\s*>\s?/,''))).join('<br>')}</blockquote>`:/^\s*[-\d]+[.\s]/.test(p)&&/^\s*(-|\d+\.) /.test(p)?`<ul>${p.trim().split(/\n(?=\s*(?:-|\d+\.) )/).map(l=>`<li>${inl(l.replace(/^\s*(-|\d+\.) /,''))}</li>`).join('')}</ul>`:p.trim()?`<p>${inl(p.trim())}</p>`:'').join('');
    if(i+2<parts.length){const lang=(parts[i+1]||'').toLowerCase(),code=parts[i+2]||'';out+=lang==='math'?`<pre class="eq">${esc(code)}</pre>`:`<pre class="src">${esc(code)}</pre>`}}
  return`<div class="md">${out}</div>`};

/* ---- route-agnostic progress & scoring helpers ---- */
const pts=p=>p.score.code+p.score.predict+p.score.goal;
const passed=id=>S.progress[id]?.passed;
const seen=()=>new Set(S.watched||[]);
const routeMissions=rid=>S.missions.filter(m=>m.route===rid).sort((a,b)=>a.act-b.act||a.n-b.n);
const routeTotal=rid=>routeMissions(rid).reduce((a,m)=>a+pts(S.progress[m.id]),0);
const routeRank=rid=>{const R=RBY[rid],M=routeMissions(rid),f=M.length?routeTotal(rid)/(100*M.length):0;const ranks=R.ranks||[[0,'Apprentice']];return ranks.filter(r=>f>=r[0]).pop()[1]};
const predPts=(spec,g,v)=>{if(g==null||v==null)return 0;if(spec.options)return String(g)===String(v)?1:0;let a=+g,b=+v,tol=+spec.tol;if(spec.log){a=Math.log(Math.max(a,1e-9));b=Math.log(Math.max(b,1e-9));tol=Math.log(tol)}return Math.max(0,1-Math.abs(a-b)/tol)};
const routeCalib=rid=>{let n=0,g=0;routeMissions(rid).forEach(m=>{const p=S.progress[m.id];if(p.answers&&m.predict?.length){n+=m.predict.length;g+=m.predict.length*p.score.predict/p.score.max.predict}});return n?[Math.round(100*g/n),n]:null};
const routeKnown=rid=>{const k=new Set();routeMissions(rid).forEach(m=>{if(passed(m.id))(m.concepts||[]).forEach(c=>k.add(c))});return k};
const cname=(route,c)=>(route.concept_names||{})[c]||c.replace(/_/g,' ');
const pbar=p=>`<div class="bar" role="img" aria-label="${pts(p)} of 100 points"><i class="a" style="width:${p.score.code}%"></i><i class="b" style="width:${p.score.predict}%"></i><i class="c" style="width:${p.score.goal}%"></i></div>`;
const theme=()=>{const r=document.documentElement,d=r.dataset.theme==='dark'||!r.dataset.theme&&matchMedia('(prefers-color-scheme:dark)').matches;r.dataset.theme=d?'light':'dark';try{localStorage.setItem('dojo-theme',r.dataset.theme)}catch(e){}};
const devTag=(route=null)=>{if(route&&route.runtime!=='torch')return'';const info=S.device_info||{},t=info.family||S.device_type||'cpu',l=S.device||'machine',sc=info.step_scale!=null?Math.round(100*info.step_scale):null;
  const det=[info.vram_gb?`${info.vram_gb} GB VRAM`:'',info.bf16?'bf16':t!=='cpu'?'fp32 training':'',sc!=null&&sc<100?`${sc}% steps`:''].filter(Boolean).join(' · ');
  if(t==='cpu')return`<span class="badge warn" title="Training steps are scaled to ${sc||12}% on CPU so runs finish quickly. Predictions and goals were calibrated on GPU.">CPU · scaled steps</span>`;
  if(t==='mps')return`<span class="badge" title="Apple Silicon GPU (${det||'40% steps'}).">Apple MPS · scaled</span>`;
  return`<span class="badge info" title="${esc(det||'Auto-detected GPU')}">${esc(l)}${sc!=null&&sc<100?` · ${sc}% steps`:''}</span>`};

const setWatched=async(id,on=true)=>{const d=seen();on?d.add(id):d.delete(id);S.watched=[...d];try{const r=await api('watched',{id,watched:on});S.watched=r.watched}catch(e){}};
const resetCurriculum=async(rid=null)=>{const r=await api('reset-curriculum',{route:rid});S.watched=r.watched;try{localStorage.removeItem('dojo-lessons');localStorage.removeItem('ablation-lessons')}catch(e){}};
const modes=(rid,learn,id='')=>{
  const sp=!learn&&id&&!passed(id)?'?nospoil=1':'';
  const gHref=id?`#route/${rid}/m/${id}`:`#route/${rid}`;
  const lHref=id?`#route/${rid}/learn/${id}${sp}`:`#route/${rid}/learn`;
  return`<nav class="seg" aria-label="Mode"><a href="${gHref}" ${learn?'':'aria-current="page"'}>Game</a><a href="${lHref}" ${learn?'aria-current="page"':''}>Curriculum</a></nav>`};
const knobTag=(m,knobs)=>{const d=Object.fromEntries((m.knobs||[]).map(k=>[k.id,k.default]));const diff=Object.entries(knobs||{}).filter(([k,v])=>k in d&&JSON.stringify(v)!==JSON.stringify(d[k]));return diff.length?diff.map(([k,v])=>`${k}=${v}`).join(', '):'default'};

/* dynamically load a route's animated lessons on demand */
async function ensureLessons(rid){
  if(loadedLessons.has(rid))return;
  const route=RBY[rid];
  for(const file of(route?.lessons||[])){
    await new Promise((res,rej)=>{
      const sc=document.createElement('script');
      sc.src=`/routes/${encodeURIComponent(rid)}/lessons/${encodeURIComponent(file)}`;
      sc.onload=res;sc.onerror=()=>rej(Error('Failed to load lesson script '+file));
      document.head.append(sc);
    });
  }
  loadedLessons.add(rid);
}

/* ---- shared live & saved experiment renderers ---- */
function runView(out,alive){out.innerHTML='<div><div class="row sb"><span id="ss" class="sm">Starting</span><span id="el" class="sm num"></span></div><div class="prog busy"><i></i></div></div><div id="us" class="row"></div><div id="vd"></div><div class="mets"></div><div class="charts"></div><div id="tx" class="col"></div><pre class="con" hidden></pre>';const C={},seenU=new Set(),t0=Date.now(),tick=setInterval(()=>{if(!alive()||!$('#el'))return clearInterval(tick);$('#el').textContent=Math.round((Date.now()-t0)/1000)+' s'},500);
  const on=e=>{const ch=$('.charts',out);if(!ch)return;
   if(e.t==='start')$('#ss').textContent='Loading on '+(S.device||e.device);
   if(e.t==='status'){$('#ss').textContent=e.text;const b=$('.prog',out);if(e.frac!=null){b.classList.remove('busy');b.firstChild.style.width=100*e.frac+'%'}}
   if(e.t==='used'){const key=e.mission+':'+e.mine;if(!seenU.has(key)){seenU.add(key);$('#us',out).insertAdjacentHTML('beforeend',`<span class="badge ${e.mine?'ok':''}">${e.mine?'Using your ':'Using reference '}${esc(BY[e.mission]?.tag||e.mission)}</span>`)}}
   if(e.t==='chart')C[e.id]=new Chart(ch,e);if(e.t==='heat'){if(C[e.id]){C[e.id].s.rows=e.rows;C[e.id].drawn=false;C[e.id].later()}else{C[e.id]=new Chart(ch,{...e,kind:'heat'});C[e.id].later()}}
   if(e.t==='point')C[e.chart]?.add(e.series,e.x,e.y);if(e.t==='bar')C[e.chart]?.add(e.series,e.label,e.value);
   if(e.t==='metric')$('.mets',out).insertAdjacentHTML('beforeend',`<div><span class="sm">${esc(e.name)}</span><b class="num">${typeof e.value==='number'?fmt(e.value):esc(e.value)} <span class="sm">${esc(e.unit)}</span></b>${e.note?`<span class="sm">${esc(e.note)}</span>`:''}</div>`);
   if(e.t==='text')$('#tx',out).insertAdjacentHTML('beforeend',`<div><h3>${esc(e.title)}</h3><pre class="src">${esc(e.body)}</pre></div>`);
   if(e.t==='goal')$('#vd',out).insertAdjacentHTML('beforeend',`<p class="verdict ${e.ok?'':'no'}"><b>${e.ok?'Goal reached.':'Goal missed.'}</b> ${esc(e.text)}</p>`);
   if(e.t==='log'){const c=$('pre.con',out);c.hidden=false;c.textContent+=e.text}
   if(e.t==='error'||e.t==='stopped')$('#vd',out).insertAdjacentHTML('beforeend',`<p class="verdict no">${esc(e.text)}${e.line?` (your file, line ${e.line})`:''}</p>${e.trace?`<details class="sm"><summary>Traceback</summary><pre class="con">${esc(e.trace)}</pre></details>`:''}`);
   if(e.t==='end'){clearInterval(tick);const b=$('.prog',out);b.classList.remove('busy');b.firstChild.style.width='100%';$('#ss').textContent='Finished'}};
  return{C,on}}

function renderRun(out,rec,banner=''){
  const meta=[banner,rec.device,rec.seconds!=null?fmt(rec.seconds)+' s':'',rec.reference?'reference code':''].filter(Boolean).join(' · ');
  out.innerHTML=`${meta?`<div class="sm">${esc(meta)}</div>`:''}<div id="us" class="row">${(rec.used||[]).map(u=>`<span class="badge ${u.mine?'ok':''}">${u.mine?'Using your ':'Using reference '}${esc(BY[u.mission]?.tag||u.mission)}</span>`).join('')}</div><div id="vd">${(rec.goals||[]).map(g=>`<p class="verdict ${g.ok?'':'no'}"><b>${g.ok?'Goal reached.':'Goal missed.'}</b> ${esc(g.text)}</p>`).join('')}</div><div class="mets">${(rec.metrics||[]).map(e=>`<div><span class="sm">${esc(e.name)}</span><b class="num">${typeof e.value==='number'?fmt(e.value):esc(e.value)} <span class="sm">${esc(e.unit||'')}</span></b>${e.note?`<span class="sm">${esc(e.note)}</span>`:''}</div>`).join('')}</div><div class="charts"></div><div id="tx" class="col">${(rec.texts||[]).map(x=>`<div><h3>${esc(x.title)}</h3><pre class="src">${esc(x.body)}</pre></div>`).join('')}</div>`;
  const ch=$('.charts',out),C={};
  (rec.charts||[]).forEach(c=>{const o=new Chart(ch,c);C[c.id]=o;if(c.kind==='heat'){o.later()}else{for(const[sn,pts]of Object.entries(c.series||{}))pts.forEach(([x,y])=>o.add(sn,x,y))}});
  return C}

function compareTable(runs,m){
  const names=[];runs.forEach(r=>(r.metrics||[]).forEach(x=>{if(!names.includes(x.name))names.push(x.name)}));
  if(!names.length)return'';
  const val=(r,n)=>r.metrics?.find(x=>x.name===n);
  return`<details style="margin-top:8px"><summary class="sm">Compare ${runs.length} runs side by side</summary><div class="scroll" style="margin-top:6px"><table><tr><th>Metric</th>${runs.map((r,i)=>`<th>#${i+1} ${esc(knobTag(m,r.knobs))}${r.reference?' (ref)':''}</th>`).join('')}</tr>${names.map(n=>{const b=val(runs[0],n)?.value;return`<tr><td>${esc(n)}</td>${runs.map((r,i)=>{const e=val(r,n);if(!e)return'<td class="sm">–</td>';const d=i&&typeof e.value==='number'&&typeof b==='number'?e.value-b:null;return`<td><b>${typeof e.value==='number'?fmt(e.value):esc(e.value)}</b> ${esc(e.unit||'')}${d!=null&&Math.abs(d)>1e-6?` <span class="sm">(${d>0?'+':''}${fmt(d)})</span>`:''}</td>`}).join('')}</tr>`}).join('')}</table></div></details>`}

/* ---- 1. Homepage: Route Cards Hub (#) ---- */
function routesHub(){cur?.leave?.();cur=null;document.title='Digital Eng Dojo';
 const d=seen(),totPassed=S.missions.filter(m=>passed(m.id)).length,totWatched=S.missions.filter(m=>d.has(m.id)).length;
 const cards=S.routes.map(r=>{
   const M=routeMissions(r.id),n=M.length,pCnt=M.filter(m=>passed(m.id)).length,wCnt=M.filter(m=>d.has(m.id)).length,pPts=routeTotal(r.id),maxPts=n*100;
   const gPct=maxPts?Math.round(100*pPts/maxPts):0,wPct=n?Math.round(100*wCnt/n):0,rk=routeRank(r.id),cal=routeCalib(r.id);
   return`<article class="route-card">
     <div class="row sb"><h2>${esc(r.title)}</h2>${r.badge?`<span class="badge info">${esc(r.badge)}</span>`:''}</div>
     <p class="sm">${esc(r.tagline)}</p>
     <div class="sm num">${(r.acts||[]).length} acts · ${n} missions · Rank: <b>${esc(rk)}</b>${cal?` · Calibration ${cal[0]}%`:''}</div>
     <div class="stats">
       <div class="stat"><div class="row sb sm"><span>Game</span><span class="num">${pCnt}/${n} passed</span></div><div class="pbar"><i style="width:${gPct}%"></i></div><span class="sm num">${pPts} / ${maxPts} pts</span></div>
       <div class="stat"><div class="row sb sm"><span>Curriculum</span><span class="num">${wCnt}/${n} watched</span></div><div class="pbar learn"><i style="width:${wPct}%"></i></div><span class="sm num">${wPct}% complete</span></div>
     </div>
     <div class="row"><button class="go" data-nav="#route/${r.id}">Open Game →</button><button data-nav="#route/${r.id}/learn">Open Curriculum</button></div>
   </article>`}).join('');
 const customCards=window.Course?Course.renderHubCards(S.custom_routes||[]):'',addCard=window.Course?Course.renderAddCard():'';
 app.innerHTML=`<header class="top"><h2>Digital Eng Dojo</h2><span class="sm num">${totPassed} of ${S.missions.length} missions passed</span><span class="sm num">${totWatched} lessons watched</span><button id="lm" class="sm">Local models</button><button id="th">Light / dark</button></header>
 <main class="hub"><div class="row sb"><h1>Choose a route.</h1><button class="go" id="new-course">+ Make your own route</button></div><p class="lead">Watch core systems animate step by step, write the missing implementation from scratch, commit to predictions, or turn any YouTube course playlist into a local interactive dojo.</p>
 <div class="routes-grid">${addCard}${cards}${customCards}</div></main>`;
 $('#th').onclick=theme;$$('[data-nav]').forEach(b=>b.onclick=()=>location.hash=b.dataset.nav);
 if(window.Course){$('#lm').onclick=()=>Course.openSettings();$('#new-course').onclick=()=>Course.openWizard();Course.bindHub(app)}
 scrollTo(0,0)}

/* ---- 2. Route Curriculum Home (#route/<rid>/learn) ---- */
async function syllabus(rid){cur?.leave?.();cur=null;const R=RBY[rid];await ensureLessons(rid);document.title=`Curriculum · ${R.title} · Digital Eng Dojo`;
 const M=routeMissions(rid),d=seen(),nx=M.find(m=>!d.has(m.id)),n=M.filter(m=>d.has(m.id)).length;
 const lead=(R.hero?.learn_lead||'Each lesson plays one technique step by step with real numbers, next to the finished code.').replace('{device}',S.device||'machine');
 app.innerHTML=`<header class="top"><a href="#">← Routes</a><h2>${esc(R.title)}</h2>${modes(rid,true)}<span class="sm num">${n} of ${M.length} lessons watched</span>${n?`<button id="rc" class="sm">Reset progress</button>`:''}${devTag(R)}<button id="th">Light / dark</button></header>
 <main class="home one"><h1>${esc(R.hero?.learn_title||'Watch the computation, then read the code.')}</h1><p class="lead">${esc(lead)}</p>
 ${nx?`<button class="go" data-go="${nx.id}">${n?'Continue':'Start'}: ${esc(nx.tag)}</button>`:'<p><b>You have watched every lesson in this route.</b></p>'}
 ${(R.acts||[]).map(a=>{const items=M.filter(m=>m.act===a.n);return items.length?`<section class="act"><h2>${a.n}. ${esc(a.title)}</h2><p class="sm" style="margin-bottom:10px">${esc(a.desc)}</p>${items.map(m=>`<button class="layer les ${d.has(m.id)?'done':''} ${m===nx?'next':''}" data-go="${m.id}"><span><b>${esc(m.tag)}</b> ${passed(m.id)?'<span class="badge ok">Passed</span>':''}<br><span class="sm">${inl(Explain.all[m.id]?.idea||'')}</span></span><span class="sm r">${d.has(m.id)?'Watched':m.year}</span></button>`).join('')}</section>`:''}).join('')}</main>`;
 $('#th').onclick=theme;
 if($('#rc'))$('#rc').onclick=async e=>{if(!e.target.dataset.s){e.target.dataset.s=1;e.target.textContent='Clear watched lessons?';setTimeout(()=>{if(e.target.isConnected&&e.target.dataset.s){delete e.target.dataset.s;e.target.textContent='Reset progress'}},4000);return}await resetCurriculum(rid);toast('Curriculum progress cleared.');syllabus(rid)};
 $$('[data-go]').forEach(b=>b.onclick=()=>location.hash=`route/${rid}/learn/${b.dataset.go}`);scrollTo(0,0)}

/* ---- 3. Curriculum Lesson (#route/<rid>/learn/<id>) ---- */
async function lesson(id,noSpoil=false){cur?.leave?.();const m=BY[id],rid=m.route,R=RBY[rid];await ensureLessons(rid);
 const X=Explain.all[id];
 if(!X){cur=null;document.title=m.tag+' · Digital Eng Dojo';app.innerHTML=`<header class="top"><a href="#route/${rid}/learn">← Lessons</a><h2>${esc(m.tag)}</h2>${modes(rid,true,id)}<button id="th">Light / dark</button></header><main class="home one"><h1>No animated lesson yet.</h1><p class="lead">This mission is available in Game mode.</p><div class="row"><button class="go" id="mg">Open in Game →</button><a href="#route/${rid}/learn">Back to curriculum</a></div></main>`;$('#th').onclick=theme;$('#mg').onclick=()=>location.hash=`route/${rid}/m/${id}`;return}
 const src=await api('lesson?id='+id),refs=S.refs[id]||[],papers=(m.reads||[]).filter(r=>r.paper),otherReads=(m.reads||[]).filter(r=>!r.paper),M=routeMissions(rid),next=M[M.indexOf(m)+1],inc=m.kind==='incident';
 let alive=true,es=null,busy=false,P=Explain.params(X),steps,i=0,timer=null,playing=false,shown='',marks=[],jumpMarks=[],lineToStep=new Map(),hideCode=!!noSpoil&&!passed(id),picked={};
 document.title=m.tag+' · Digital Eng Dojo';
 const nextB=next?`<button class="go" data-next>Next: ${esc(next.tag)}</button>`:`<a href="#route/${rid}/learn">All lessons</a>`;
 const stepTitle=s=>{if(s.title)return s.title;const mt=(s.say||'').match(/^\*\*([^*]{2,32})\*\*/);return mt?mt[1].replace(/[.:]+$/,''):''};
 const paramCtrl=p=>{
   if(p.kind==='toggle')return`<div class="sm">${esc(p.label)}<div class="seg" style="margin-top:3px" data-tg="${p.id}">${p.options.map((o,k)=>`<button type="button" data-o="${k}" aria-pressed="${o===P[p.id]}">${esc(o)}</button>`).join('')}</div></div>`;
   if(p.kind==='range'){const idx=Math.max(0,p.options.indexOf(P[p.id]));return`<label class="sm">${esc(p.label)}: <b class="num" data-rv="${p.id}">${esc(P[p.id])}</b><br><input type="range" data-rg="${p.id}" min="0" max="${p.options.length-1}" step="1" value="${idx}"></label>`}
   if(p.kind==='text')return`<div class="sm">${esc(p.label)}<div class="row" style="margin-top:3px;gap:6px"><input type="text" data-tx="${p.id}" value="${esc(P[p.id])}" maxlength="24" aria-label="${esc(p.label)}">${p.options.map((o,k)=>`<button type="button" data-tp="${p.id}" data-o="${k}" class="sm" style="padding:4px 8px">${esc(o)}</button>`).join('')}</div></div>`;
   return`<label class="sm">${esc(p.label)}<br><select data-p="${p.id}">${p.options.map((o,k)=>`<option value="${k}" ${o===P[p.id]?'selected':''}>${esc(o)}</option>`).join('')}</select></label>`};
 app.innerHTML=`<header class="top"><a href="#route/${rid}/learn">← Lessons</a><h2>${esc(m.tag)}</h2>${modes(rid,true,id)}<button id="wt" class="sm"></button><button id="th">Light / dark</button></header>
 <div class="tabs" role="tablist"><button role="tab" data-t="watch">1. Watch</button><button role="tab" data-t="run">2. Run it</button><button role="tab" data-t="deb">3. What it showed</button></div>
 <div class="lesson" id="p-watch"><section class="show"><p class="idea">${inl(X.idea)}</p>
  ${X.params.length?`<div class="row pars">${X.params.map(paramCtrl).join('')}</div>`:''}
  <div class="stage" tabindex="0" role="group" aria-label="Animation. Left and right arrow keys change the step."><div class="eqbar" id="eqbar" hidden><span class="eq-f" id="eqf"></span><span class="eq-d" id="eqd"></span></div><div class="stage-wrap"><svg viewBox="0 0 ${Explain.W} ${Explain.H}" role="img" aria-labelledby="say"></svg></div><div class="playbar"><i id="pb"></i></div></div>
  <div class="steps" id="pills" aria-label="Steps"></div>
  <div class="row ctl"><button id="bk">Back</button><button class="go" id="pl">Play</button><button id="fw">Next</button><input type="range" id="sk" min="0" value="0" aria-label="Step"><span class="sm num" id="ct"></span><select id="sp" aria-label="Speed"><option value=".6">Slow</option><option value="1" selected>Normal</option><option value="1.7">Fast</option></select></div>
  <div class="say" id="say" aria-live="polite"></div><div id="chk"></div><div id="fin" class="row" hidden><button id="gr">Run the real experiment</button>${nextB}<a href="#route/${rid}/m/${id}">Write it in the game</a></div>
  ${papers.length?`<div class="papers"><span class="sm">${papers.length>1?'Original papers':'Original paper'}:</span>${papers.map(r=>`<a class="paper-chip" href="${esc(r.u)}" target="_blank" rel="noopener">${esc(r.t)}</a>`).join('')}</div>`:''}
  <details class="sec"><summary>Sources &amp; further reading</summary>${refs.map(r=>`<p style="margin-top:8px"><a href="${esc(r.url)}" target="_blank" rel="noopener">${esc(r.repo+'/'+r.path)}</a><br><span class="sm">${esc(r.note)}</span></p>`).join('')}${otherReads.map(r=>`<p style="margin-top:8px"><a href="${esc(r.u)}" target="_blank" rel="noopener">${esc(r.t)}</a></p>`).join('')||(refs.length?'':'<p class="sm">No additional guides for this one.</p>')}</details></section>
  <section class="codeside" aria-label="Solution"><div class="tools row"><b id="fn"></b><span class="sm" id="fs"></span><button id="hc" style="margin-left:auto"></button><button id="cp">Copy</button></div><div class="ed" id="ed"></div><div class="spoiler" id="spoil" hidden><p><b>Code hidden (no spoilers)</b></p><p class="sm" style="max-width:36ch">Watch the math here without spoiling the Game mission. You can reveal the finished code at any time without affecting your game score.</p><button class="go" id="rev">Show code</button></div></section></div>
 <div class="pane" id="p-run" hidden></div><div class="pane" id="p-deb" hidden></div>`;
 $('#th').onclick=theme;
 const syncW=()=>{const w=seen().has(id);$('#wt').textContent=w?'Watched ✓':'Mark watched'};syncW();
 $('#wt').onclick=async()=>{await setWatched(id,!seen().has(id));syncW()};
 const cm=CodeMirror($('#ed'),{value:'',mode:'python',lineNumbers:true,readOnly:true,lineWrapping:true,cursorBlinkRate:-1}),stage=new Explain.Stage($('.stage svg'));
 const syncSpoiler=()=>{$('#ed').hidden=hideCode;$('#spoil').hidden=!hideCode;$('#hc').textContent=hideCode?'Show code':'Hide code';$('#cp').hidden=hideCode;if(!hideCode)cm.refresh()};
 $('#hc').onclick=()=>{hideCode=!hideCode;syncSpoiler();if(!hideCode)code(steps[i].bug?'starter':'solution',steps[i].code)};
 $('#rev').onclick=()=>{hideCode=false;syncSpoiler();code(steps[i].bug?'starter':'solution',steps[i].code)};
 cm.on('mousedown',(inst,ev)=>{const pos=inst.coordsChar({left:ev.clientX,top:ev.clientY});if(lineToStep.has(pos.line)){const k=lineToStep.get(pos.line);if(k!==i)to(k)}});
 const mapLines=which=>{jumpMarks.forEach(h=>cm.removeLineClass(h,'background'));jumpMarks=[];lineToStep=new Map();steps.forEach((s,k)=>{if((s.bug?'starter':'solution')!==which)return;try{Explain.lines(src[which],s.code).forEach(l=>{if(!lineToStep.has(l)){lineToStep.set(l,k);jumpMarks.push(cm.addLineClass(l,'background','cm-jump'))}})}catch(e){}})};
 const code=(which,list)=>{if(shown!==which){shown=which;cm.setValue(src[which]);marks=[];$('#fn').textContent=which==='solution'?(inc?'The fixed file':'The solution'):'The broken file';$('#fn').className=which==='solution'?'':'bad';$('#fs').textContent=which==='solution'?'Click any code line to jump to its step.':'This is the code with the bug.';mapLines(which)}
  marks.forEach(h=>cm.removeLineClass(h,'background'));const L=Explain.lines(src[which],list),c=which==='solution'?'nowline':'errline';marks=L.map(l=>cm.addLineClass(l,'background',c));if(L.length&&!hideCode){const a=cm.charCoords({line:L[0],ch:0},'local').top,b=cm.charCoords({line:L[L.length-1],ch:0},'local').bottom,h=cm.getScrollInfo().clientHeight;cm.scrollTo(0,b-a>h*.7?a-20:(a+b)/2-h/2)}};
 const drawCheck=s=>{const el=$('#chk');if(!s.q){el.innerHTML='';return}const k=i+':'+JSON.stringify(P),ch=picked[k];
  el.innerHTML=`<div class="check"><div class="sm"><b>Pause &amp; check</b> (ungraded)</div><div style="margin-top:4px">${inl(s.q.prompt)}</div><div class="opts">${s.q.options.map((o,j)=>{const cls=ch==null?'':j===s.q.answer?'ok':j===ch?'no':'';return`<button type="button" data-q="${j}" class="${cls}">${inl(o)}</button>`}).join('')}</div>${ch!=null?`<p class="sm" style="margin-top:8px"><b class="${ch===s.q.answer?'good':'bad'}">${ch===s.q.answer?'Spot on.':'Not quite.'}</b> ${inl(s.q.why)}</p>`:''}</div>`;
  $$('[data-q]',el).forEach(b=>b.onclick=()=>{picked[k]=+b.dataset.q;b.blur();drawCheck(s)})};
 const drawPills=()=>{$('#pills').innerHTML=steps.map((s,k)=>{const t=stepTitle(s);return`<button type="button" class="step-pill ${k===i?'on':''} ${s.bug?'bug':''}" data-s="${k}" title="Step ${k+1}${t?': '+esc(t):''}">${t?`${k+1}. ${esc(t)}`:k+1}</button>`}).join('');$$('[data-s]',$('#pills')).forEach(b=>b.onclick=()=>{b.blur();to(+b.dataset.s)})};
 const barReset=()=>{const pb=$('#pb');if(pb){pb.style.transition='none';pb.style.width='0%'}};
 const draw=ms=>{const s=steps[i],sc=new Explain.Scene();s.draw(sc);stage.show(sc,ms);const eb=$('#eqbar');if(eb){const has=!!(s.eq||s.dims);eb.hidden=!has;if(has){$('#eqf').innerHTML=s.eq?inl(s.eq):'';$('#eqd').textContent=s.dims||''}}$('#say').innerHTML=`<p>${inl(s.say)}</p>`;drawCheck(s);$('#sk').value=i;$('#sk').max=steps.length-1;$('#ct').textContent=`${i+1} / ${steps.length}`;$('#bk').disabled=!i;$('#fw').disabled=i===steps.length-1;$('#fin').hidden=i<steps.length-1;drawPills();code(s.bug?'starter':'solution',s.code);if(i===steps.length-1&&!seen().has(id)){setWatched(id,true).then(()=>{if(alive)syncW()})}};
 const plan=()=>{clearTimeout(timer);barReset();if(!playing)return;if(i>=steps.length-1){stop();return}const dur=(2200+steps[i].say.length*48)/+$('#sp').value;const pb=$('#pb');if(pb){void pb.offsetWidth;pb.style.transition=`width ${dur}ms linear`;pb.style.width='100%'}timer=setTimeout(()=>{i++;draw();plan()},dur)};
 const stop=()=>{playing=false;clearTimeout(timer);barReset();$('#pl').textContent=i===steps.length-1?'Play again':'Play'};
 const play=()=>{if(i===steps.length-1){i=0;draw()}playing=true;$('#pl').textContent='Pause';plan()};
 const to=n=>{stop();i=Math.max(0,Math.min(steps.length-1,n));draw();stop()};
 const build=()=>{steps=X.build(P);i=Math.min(i,steps.length-1);if(shown)mapLines(shown)};
 $('#pl').onclick=e=>{e.target.blur();playing?stop():play()};$('#bk').onclick=e=>{e.target.blur();to(i-1)};$('#fw').onclick=e=>{e.target.blur();to(i+1)};$('#sk').oninput=e=>to(+e.target.value);$('#sp').onchange=e=>{e.target.blur();plan()};
 const setParam=(pid,val)=>{P={...P,[pid]:val};build();to(i)};
 $$('[data-p]').forEach(s=>s.onchange=()=>{const q=X.params.find(p=>p.id===s.dataset.p);s.blur();setParam(q.id,q.options[+s.value])});
 $$('[data-tg]').forEach(g=>{const q=X.params.find(p=>p.id===g.dataset.tg);$$('button',g).forEach(b=>b.onclick=()=>{$$('button',g).forEach(x=>x.setAttribute('aria-pressed',x===b));b.blur();setParam(q.id,q.options[+b.dataset.o])})});
 $$('[data-rg]').forEach(r=>{const q=X.params.find(p=>p.id===r.dataset.rg);r.oninput=()=>{const v=q.options[+r.value];$(`[data-rv="${q.id}"]`).textContent=v;setParam(q.id,v)}});
 $$('[data-tx]').forEach(t=>{const q=X.params.find(p=>p.id===t.dataset.tx);t.oninput=()=>{if(t.value.trim())setParam(q.id,t.value.slice(0,24))}});
 $$('[data-tp]').forEach(b=>b.onclick=()=>{const q=X.params.find(p=>p.id===b.dataset.tp),v=q.options[+b.dataset.o];$(`[data-tx="${q.id}"]`).value=v;b.blur();setParam(q.id,v)});
 $('#cp').onclick=()=>navigator.clipboard.writeText(src[shown]).then(()=>toast('Copied.'),()=>toast('The browser did not allow copying.'));
 const keys=e=>{if($('#p-watch').hidden||e.ctrlKey||e.metaKey||e.altKey||e.target.closest('input[type=text],textarea,select,.CodeMirror'))return;if(e.key==='ArrowRight')to(i+1);else if(e.key==='ArrowLeft')to(i-1);else if(e.key===' ')playing?stop():play();else return;e.preventDefault()};addEventListener('keydown',keys);
 cur={leave(){alive=false;clearTimeout(timer);es?.close();removeEventListener('keydown',keys)}};
 const show=t=>{$$('[role=tab]').forEach(b=>b.setAttribute('aria-selected',b.dataset.t===t));for(const x of['watch','run','deb'])$('#p-'+x).hidden=x!==t;if(t==='watch'){if(!hideCode)cm.refresh()}else stop();if(t==='run'&&!$('#go'))runTab();if(t==='deb')debTab()};
 $$('[role=tab]').forEach(b=>b.onclick=()=>show(b.dataset.t));$('#gr').onclick=()=>show('run');const go=()=>$$('[data-next]').forEach(b=>b.onclick=()=>location.hash=`route/${rid}/learn/${next.id}`);go();
 function appendDeb(out){out.insertAdjacentHTML('beforeend',`<section class="inline-deb"><h2 style="margin-bottom:10px">What the experiment showed</h2>${md(m.debrief)}<div class="row" style="margin-top:18px">${nextB}<a href="#route/${rid}/m/${id}">Now write it yourself, in the game</a></div></section>`);go()}
 function runTab(){const hasSnap=(S.snapshots||[]).includes(id);$('#p-run').innerHTML=`<div class="col"><section class="col"><h2>The real experiment</h2><p class="sm">Runs on your ${esc(S.device||'machine')} with the ${inc?'file you choose':'solution'}. Usually under two minutes. It does not change your game score.</p>${m.goal?`<p>What to look for: ${inl(m.goal)}</p>`:''}
  ${m.knobs?.length?`<div class="row" style="align-items:end">${m.knobs.map(k=>`<label class="sm">${esc(k.label)}<br><select data-k="${k.id}">${k.options.map(o=>`<option value="${esc(JSON.stringify(o))}" ${JSON.stringify(k.default)===JSON.stringify(o)?'selected':''}>${esc(o)}</option>`).join('')}</select></label>`).join('')}</div>`:''}
  <div class="row"><button class="go" id="go">${inc?'Run the broken file':'Run the experiment'}</button>${inc?'<button id="gf">Run the fixed file</button>':''}${hasSnap?'<button id="sn">Show sample run</button>':''}<button id="st" hidden>Stop</button></div></section><div id="out" class="col"></div></div>`;
  $('#go').onclick=()=>run(inc);if(inc)$('#gf').onclick=()=>run(false);$('#st').onclick=()=>api('stop',{});
  if(hasSnap)$('#sn').onclick=async()=>{try{const snap=await api('snapshot?id='+id);if(!alive)return;const out=$('#out');renderRun(out,snap,'Sample reference run');appendDeb(out)}catch(e){toast(e.message)}}}
 async function run(broken){if(busy)return;const knobs=Object.fromEntries($$('[data-k]').map(k=>[k.dataset.k,JSON.parse(k.value)]));let job;try{job=(await api('run',{id,kind:'experiment',knobs,lesson:true,broken})).job}catch(e){return toast(e.message)}if(!alive)return;
  busy=true;const lock=v=>$$('#go,#gf,#sn,[data-k]').forEach(b=>b.disabled=v);lock(true);$('#st').hidden=false;const out=$('#out'),v=runView(out,()=>alive);
  const on=e=>{if(!alive)return;v.on(e);if(e.t==='end'){busy=false;lock(false);$('#st').hidden=true;appendDeb(out)}};
  es=new EventSource('/api/events?job='+job);es.onmessage=x=>{const e=JSON.parse(x.data);if(e.t==='end')es.close();on(e)};es.onerror=()=>{es.close();if(busy){on({t:'error',text:'Lost connection to the server.'});on({t:'end'})}}}
 function debTab(){$('#p-deb').innerHTML=`<h2 style="margin-bottom:10px">What the experiment showed</h2>${md(m.debrief)}<div class="row" style="margin-top:24px">${nextB}<a href="#route/${rid}/m/${id}">Now write it yourself, in the game</a></div>`;go()}
 build();syncSpoiler();show('watch');draw(0);stop();scrollTo(0,0)}

/* ---- 4. Route Game Home (#route/<rid>) ---- */
function routeHome(rid){cur?.leave?.();cur=null;const R=RBY[rid],M=routeMissions(rid);document.title=`${R.title} · Digital Eng Dojo`;
 const nx=M.find(m=>!passed(m.id)),k=routeKnown(rid),w=seen(),all=new Set(M.flatMap(m=>m.concepts||[]));
 const cal=routeCalib(rid),ptsTot=routeTotal(rid);
 const calRows=[];M.forEach(m=>{const p=S.progress[m.id];if(p.answers)(m.predict||[]).forEach(s=>{const g=p.guesses?.[s.id],v=p.answers?.[s.id];calRows.push({m,s,g,v,sc:Math.round(100*predPts(s,g,v))})})});calRows.sort((a,b)=>a.sc-b.sc);
 const hasGal=R.sidebar==='gallery'&&(R.gallery||[]).length>0;
 const lead=(R.hero?.game_lead||'Each mission removes one part of a real system. Write it back, commit to a prediction, and run it.').replace('{device}',S.device||'machine');
 let galHtml='',bindGal=null;
 if(hasGal){
   const need=g=>{const c=g.concepts.filter(c=>all.has(c));return{have:g.concepts.filter(c=>k.has(c)).length,miss:c.filter(c=>!k.has(c)),out:g.concepts.filter(c=>!all.has(c))}};
   const G=R.gallery.filter(g=>g.concepts.length).map(g=>({g,n:need(g)})),Gall=R.gallery.map(g=>({g,n:need(g)})),can=G.filter(x=>!x.n.miss.length&&x.n.have);
   galHtml=`<aside class="models"><h2>Models you can take apart</h2><p class="sm" style="margin:4px 0 10px">${can.length} of ${G.length} tagged architectures from <a href="https://sebastianraschka.com/llm-architecture-gallery/" target="_blank" rel="noopener">Raschka’s gallery</a> use only parts you have written, among the parts taught here.</p><div class="row" style="margin-bottom:8px"><select id="fl" aria-label="Filter models"><option value="near">Closest to complete</option><option value="new">Newest first (all ${Gall.length})</option><option value="code">With from-scratch code</option></select></div><div id="ml"></div></aside>`;
   bindGal=()=>{const list=()=>{const f=$('#fl').value;let r=f==='new'?[...Gall]:[...G];if(f==='near')r.sort((a,b)=>a.n.miss.length-b.n.miss.length||b.n.have-a.n.have||a.g.date.localeCompare(b.g.date));else r.sort((a,b)=>b.g.date.localeCompare(a.g.date));if(f==='code')r=r.filter(x=>x.g.code);
     $('#ml').innerHTML=r.slice(0,f==='new'?140:40).map(({g,n})=>`<details class="mod ${!n.miss.length&&n.have?'can':''}"><summary><b>${esc(g.name)}</b><span class="sm num">${!g.concepts.length?'other':n.miss.length?n.miss.length+' to go':n.have?'ready':''}</span></summary><p class="sm">${g.date}. ${esc(g.scale)}. ${esc(g.note)}</p><p class="sm">Cache: ${esc(g.kv||'not given')} per token. ${esc(g.mix||'')}</p><p>${g.concepts.length?g.concepts.map(c=>`<span class="chip ${k.has(c)?'on':''}">${esc(cname(R,c))}${all.has(c)?'':' (no mission)'}</span>`).join(''):'<span class="sm">No tagged gallery components (e.g. recurrent or hybrid SSM).</span>'}</p><p class="sm"><a href="${esc(g.url)}" target="_blank" rel="noopener">Architecture drawing</a>${g.code?` · <a href="${esc(g.code)}" target="_blank" rel="noopener">From-scratch code</a>`:''}</p></details>`).join('')};
     list();$('#fl').onchange=list}}
 app.innerHTML=`<header class="top"><a href="#">← Routes</a><h2>${esc(R.title)}</h2>${modes(rid,false)}<span>${esc(routeRank(rid))}</span><span class="num sm">${ptsTot} of ${M.length*100} points</span>${cal?`<span class="sm num" title="How close your predictions were, on average">Calibration ${cal[0]}% over ${cal[1]}</span>`:''}${devTag(R)}<button id="th">Light / dark</button></header>
 <main class="home ${hasGal?'':'one'}"><div><h1>${esc(R.hero?.game_title||'Write the part. Predict the effect. Run it.')}</h1><p class="lead">${esc(lead)}</p>
 ${nx?`<button class="go" data-go="${nx.id}">${ptsTot?'Continue':'Start'}: ${esc(nx.title)}</button>`:'<p><b>You have passed every mission in this route.</b></p>'}
 ${calRows.length?`<details class="calib-box"><summary><b>Prediction calibration: ${cal[0]}%</b> <span class="sm">(${calRows.length} predictions, biggest surprises first)</span></summary><div class="scroll" style="margin-top:8px"><table><tr><th>Mission</th><th>Prediction</th><th>Yours</th><th>Measured</th><th>Score</th></tr>${calRows.map(r=>`<tr><td><a href="#route/${rid}/m/${r.m.id}">${esc(r.m.title)}</a></td><td class="sm">${esc(r.s.q.replace(/\*\*/g,'').slice(0,72))}${r.s.q.length>72?'…':''}</td><td>${r.s.options?esc(r.g):fmt(+r.g)+' '+esc(r.s.unit||'')}</td><td><b>${r.s.options?esc(r.v):fmt(+r.v)+' '+esc(r.s.unit||'')}</b></td><td class="${r.sc>=70?'good':r.sc<35?'bad':''}"><b>${r.sc}%</b></td></tr>`).join('')}</table></div></details>`:''}
 ${(R.acts||[]).map(a=>{const items=M.filter(m=>m.act===a.n);return items.length?`<section class="act"><h2>${a.n}. ${esc(a.title)}</h2><p class="sm" style="margin-bottom:10px">${esc(a.desc)}</p>${items.map(m=>{const p=S.progress[m.id];return`<button class="layer ${p.passed?'done':''} ${m===nx?'next':''} ${m.kind==='incident'?'inc':''}" data-go="${m.id}"><span><b>${esc(m.title)}</b> ${w.has(m.id)?'<span class="badge">Watched</span>':''}<br><span class="sm">${m.kind==='incident'?'Incident. ':m.kind==='race'?'Capstone race. ':''}${esc(m.tag)}</span></span><span class="sm r">${m.minutes} min</span><span>${pbar(p)}</span></button>`}).join('')}</section>`:''}).join('')}
 <p class="sm" style="margin-top:14px">Bars: code (blue), predictions (green), goal (yellow). Do the missions in any order.</p></div>
 ${galHtml}</main>`;
 bindGal?.();$('#th').onclick=theme;$$('[data-go]').forEach(b=>b.onclick=()=>location.hash=`route/${rid}/m/${b.dataset.go}`);scrollTo(0,0)}

/* ---- 5. Game Mission (#route/<rid>/m/<id>) ---- */
async function mission(id){cur?.leave?.();const m=BY[id],rid=m.route,inc=m.kind==='incident';document.title=m.title+' · Digital Eng Dojo';
 const refs=S.refs[id]||[],papers=(m.reads||[]).filter(r=>r.paper),otherReads=(m.reads||[]).filter(r=>!r.paper),M=routeMissions(rid),nextM=M[M.indexOf(m)+1];
 let P=()=>S.progress[id],tab='code',cm,mark=[],file=await api('code?id='+id),saved=(await api('runs?id='+id)).runs||[],es=null,busy=false,G={},alive=true;
 const ses={runs:saved,sel:saved.length-1,knobs:null};
 app.innerHTML=`<header class="top"><a href="#route/${rid}">← Missions</a><h2>${esc(m.title)}</h2>${modes(rid,false,id)}${(RBY[rid].lessons||[]).length?`<a class="sm" href="#route/${rid}/learn/${id}${passed(id)?'':'?nospoil=1'}" title="Watch the animated math without spoiling the code">Visual guide</a>`:''}<span class="sm">${esc(m.tag)}, ${m.year}</span><span id="sc" class="num"></span><button id="th">Light / dark</button></header>
 <div class="lab"><section class="read" aria-label="Brief">${md(m.brief)}${m.models?`<p class="sm" style="margin-top:14px">Used by ${esc(m.models)}.</p>`:''}
  ${m.hints?.length?`<div class="sec"><h3>Hints</h3><div id="hints"></div></div>`:''}
  ${papers.length?`<div class="sec"><h3>${papers.length>1?'Original papers':'Original paper'}</h3>${papers.map(r=>`<p class="paper-row"><span class="badge info">Paper</span> <a href="${esc(r.u)}" target="_blank" rel="noopener">${esc(r.t)}</a></p>`).join('')}</div>`:''}
  <div class="sec"><h3>Source</h3>${refs.length?`<p class="sm">Reference implementation excerpts. Opening the code here is allowed; the links go to the exact lines on GitHub.</p>${refs.map((r,i)=>`<div class="ref"><code>${esc(r.symbol)}</code> <span class="sm">${esc(r.note)}</span><br><a class="sm" href="${esc(r.url)}" target="_blank" rel="noopener">${esc(r.repo+'/'+r.path)}</a><details class="sm" data-ref="${i}"><summary>Show the code</summary><pre class="src"></pre></details></div>`).join('')}`:'<p class="sm">See the papers and code links below.</p>'}</div>
  ${otherReads.length?`<div class="sec"><h3>Read more</h3>${otherReads.map(r=>`<p><a href="${esc(r.u)}" target="_blank" rel="noopener">${esc(r.t)}</a></p>`).join('')}</div>`:''}</section>
 <section class="work"><div class="tabs" role="tablist"><button role="tab" data-t="code">1. ${inc?'Find and fix':'Write it'}</button><button role="tab" data-t="exp">2. ${inc?'Diagnose and run':'Predict and run'}</button><button role="tab" data-t="deb">3. Debrief</button></div>
  <div class="pane code" id="p-code"><div class="tools row"><button class="go" id="rt">Run tests</button><button id="sol">Show solution</button><button id="rs">Start over</button><span class="sm" id="sv" style="margin-left:auto"></span></div><div class="ed" id="ed"></div><div class="res" id="tr" aria-live="polite"><p class="sm">Ctrl+Enter runs the tests. ${inc?'This file runs, but it is wrong. Run the experiment in tab 2 first to see the symptoms.':'They run on your file.'}</p></div></div>
  <div class="pane" id="p-exp" hidden></div><div class="pane" id="p-deb" hidden></div></section></div>`;
 $('#th').onclick=theme;$$('[data-ref]').forEach(d=>d.ontoggle=()=>{const pre=$('pre',d);pre.textContent=refs[d.dataset.ref].code});
 cm=CodeMirror($('#ed'),{value:file.code,mode:'python',lineNumbers:true,indentUnit:4,matchBrackets:true,styleActiveLine:true,extraKeys:{'Ctrl-Enter':()=>test(),'Cmd-Enter':()=>test(),'Ctrl-/':'toggleComment','Cmd-/':'toggleComment',Tab:c=>c.somethingSelected()?c.indentSelection('add'):c.replaceSelection('    '),'Shift-Tab':c=>c.indentSelection('subtract'),Esc:c=>c.getInputField().blur()}});
 const todos=()=>cm.eachLine(l=>{const t=/#\s*TODO/.test(l.text);cm[t?'addLineClass':'removeLineClass'](l,'background','todoline')});todos();
 let dirty=false,timer;cm.on('change',()=>{dirty=true;$('#sv').textContent='Editing';clearTimeout(timer);timer=setTimeout(save,700);todos()});
 async function save(){clearTimeout(timer);if(!dirty)return;dirty=false;const code=cm.getValue();const r=await api('code',{id,code});file.hash=r.hash;file.code=code;if(alive&&$('#sv'))$('#sv').textContent='Saved'}
 const focus=async()=>{if(!alive||dirty)return;const f=await api('code?id='+id);if(alive&&f.hash!==file.hash&&!dirty){file=f;cm.setValue(f.code);dirty=false;clearTimeout(timer);toast('Reloaded updated code.')}};addEventListener('focus',focus);
 cur={leave(){alive=false;save();es?.close();removeEventListener('focus',focus)}};
 const sc=()=>{const s=P().score;$('#sc').textContent=`${pts(P())} / 100`;$('#sc').title=`Code ${s.code}/${s.max.code}, predictions ${s.predict}/${s.max.predict}, goal ${s.goal}/${s.max.goal}`};
 const show=t=>{tab=t;$$('[role=tab]').forEach(b=>b.setAttribute('aria-selected',b.dataset.t===t));for(const x of['code','exp','deb'])$('#p-'+x).hidden=x!==t;if(t==='code'){$('#p-code').style.display='';cm.refresh()}else $('#p-code').style.display='none';if(t==='exp'&&!$('#go'))exp();if(t==='deb')deb()};$$('[role=tab]').forEach(b=>b.onclick=()=>show(b.dataset.t));
 const hints=()=>{const h=$('#hints');if(!h)return;const n=P().hints||0;h.innerHTML=m.hints.slice(0,n).map(x=>`<div style="margin-bottom:8px">${md(x)}</div>`).join('')+(n<m.hints.length?`<button id="hb">Hint ${n+1} of ${m.hints.length}</button> <span class="sm">${P().passed?'Free now.':'Costs a fifth of the code points.'}</span>`:'');if($('#hb'))$('#hb').onclick=async()=>{S.progress[id]=await api('hint',{id});hints();sc()}};
 $('#rt').onclick=()=>test();
 $('#sol').onclick=async e=>{if(!P().passed&&!P().peeked&&!e.target.dataset.s){e.target.dataset.s=1;e.target.textContent='Give up the code points and show it';setTimeout(()=>{if(alive&&e.target.dataset.s){delete e.target.dataset.s;e.target.textContent='Show solution'}},4000);return}delete e.target.dataset.s;const r=await api('solution',{id});S.progress[id]=r.progress;sc();e.target.textContent='Show solution';$('#tr').innerHTML=`<div class="row sb"><h3>Solution</h3><button id="us">Put it in my editor</button></div><pre class="src" style="margin-top:8px;max-height:none"></pre>`;$('#tr pre').textContent=r.code;$('#us').onclick=()=>{cm.setValue(r.code);toast('Copied. Undo brings your version back.')}};
 $('#rs').onclick=async e=>{if(!e.target.dataset.s){e.target.dataset.s=1;e.target.textContent='Erase my code and score?';setTimeout(()=>{if(alive){delete e.target.dataset.s;e.target.textContent='Start over'}},4000);return}dirty=false;clearTimeout(timer);S.progress[id]=await api('reset',{id});file=await api('code?id='+id);cm.setValue(file.code);dirty=false;clearTimeout(timer);G={};ses.runs=[];ses.sel=-1;cur.force=false;$('#p-exp').innerHTML='';$('#tr').innerHTML=`<p class="sm">Ctrl+Enter runs the tests. ${inc?'This file runs, but it is wrong. Run the experiment in tab 2 first to see the symptoms.':'They run on your file.'}</p>`;hints();sc();delete e.target.dataset.s;e.target.textContent='Start over'};
 function listen(job,on){es?.close();busy=true;es=new EventSource('/api/events?job='+job);es.onmessage=x=>{const e=JSON.parse(x.data);if(e.t==='end'){es.close();busy=false;S.progress[id]=e.progress;if(alive){sc();hints()}}if(alive)on(e)};es.onerror=()=>{es.close();if(busy){busy=false;if(alive){on({t:'error',text:'Lost connection to the server.'});on({t:'end'})}}}}
 async function test(){if(busy)return;await save();mark.forEach(l=>cm.removeLineClass(l,'background','errline'));mark=[];show('code');const out=$('#tr');out.innerHTML='<div class="prog busy"><i></i></div><div id="tl"></div>';$('#rt').disabled=true;const was=P().passed;
  const err=l=>{if(l){const h=cm.addLineClass(l-1,'background','errline');mark.push(h)}};
  try{const{job}=await api('run',{id,kind:'test'});listen(job,e=>{const tl=$('#tl');if(!tl)return;const add=h=>tl.insertAdjacentHTML('beforeend',h);
   if(e.t==='test'){add(`<div class="t"><b class="${e.ok?'good':'bad'}">${e.ok?'pass':'FAIL'}</b><span>${esc(e.name)}</span>${e.ok?'':`<span class="m">${esc(e.msg)}${e.line?` <a href="#route/${rid}/m/${id}" data-l="${e.line}">line ${e.line}</a>`:''}</span>`}</div>`);err(!e.ok&&e.line)}
   if(e.t==='log')add(`<pre class="con">${esc(e.text)}</pre>`);
   if(e.t==='error'||e.t==='stopped'){add(`<div class="t"><b class="bad">FAIL</b><span>${esc(e.text)}${e.line?` (line ${e.line})`:''}</span></div>`);err(e.line)}
   if(e.t==='tests_done'&&e.ok===e.total){add(`<div class="row" style="margin:10px 0"><b class="good">${was?'All tests pass.':'All tests pass. This part is yours.'}</b><button class="go" id="nx">${inc?'Diagnose and run':'Predict and run'}</button></div>`);$('#nx').onclick=()=>show('exp')}
   if(e.t==='end'){$('.prog',out)?.remove();$('#rt').disabled=false;if($('#p-exp').innerHTML&&!$('#p-exp').hidden)exp();else if(!ses.runs.length)$('#p-exp').innerHTML=''}
   $$('[data-l]',out).forEach(a=>a.onclick=v=>{v.preventDefault();cm.setCursor(a.dataset.l-1,0);cm.focus()})})}catch(e){out.innerHTML=`<p class="bad">${esc(e.message)}</p>`;$('#rt').disabled=false}}
 function truth(s,g,v){if(s.options)return`<p>You said <b>${esc(g)}</b>. ${String(g)===String(v)?'<span class="good">Right.</span>':`<span class="bad">It was: ${esc(v)}</span>`}</p>`;const hi=Math.max(s.hi,v),lo=Math.min(s.lo,v),x=q=>100*(q-lo)/(hi-lo);return`<div class="truth"><i></i><span class="g" style="left:${x(g)}%"></span><span class="r" style="left:${x(v)}%"></span></div><p class="sm">You said <b>${fmt(+g)}</b> ${esc(s.unit||'')} (orange). Measured: <b>${fmt(v)}</b> ${esc(s.unit||'')} (blue).</p>`}
 function predBlock(p,locked){
   if(!m.predict?.length)return'';
   if(inc){
     const canDiag=!!p.observed;
     return`<section class="diag-box"><h2>${locked?'Your diagnosis':'Diagnose the incident'}</h2><p class="sm">${locked?'Scored from the observed run.':canDiag?'You have seen the curves. Commit to the root cause before fixing the code.':'Run the broken file above first so you can inspect the curves, then commit your diagnosis.'}</p>${m.predict.map(s=>`<div class="pred"><div>${inl(s.q)}</div>${locked?truth(s,p.guesses[s.id],p.answers[s.id]):s.options.map(o=>`<label class="opt"><input type="radio" name="g-${s.id}" value="${esc(o)}" ${G[s.id]===o?'checked':''}>${esc(o)}</label>`).join('')}</div>`).join('')}${locked?'':`<div class="row"><button class="go" id="dg" ${canDiag?'':'disabled'}>Commit diagnosis</button>${canDiag?'':'<span class="sm">Unlocks after your first run.</span>'}</div>`}</section>`}
   return`<section><h2>${locked?'Your predictions':'Commit first'}</h2><p class="sm">${locked?'Scored on your first run.':'Your first run scores these. Close counts.'}</p>${m.predict.map(s=>`<div class="pred"><div>${inl(s.q)}</div>${locked?truth(s,p.guesses[s.id],p.answers[s.id]):s.options?s.options.map(o=>`<label class="opt"><input type="radio" name="g-${s.id}" value="${esc(o)}" ${G[s.id]===o?'checked':''}>${esc(o)}</label>`).join(''):`<div class="row" style="flex-wrap:nowrap"><input type="range" data-g="${s.id}" min="${s.lo}" max="${s.hi}" step="${s.step}" value="${G[s.id]??s.start}" aria-label="Prediction"><output>${fmt(+(G[s.id]??s.start))}</output><span class="sm">${esc(s.unit||'')}</span></div>`}</div>`).join('')}</section>`}
 function expBlock(p,locked){
   const race=m.kind==='race',can=p.passed||m.run_any,lockKnobs=!inc&&m.predict?.length&&!locked&&m.knobs?.length;
   return`<section class="col"><h2>${race?'Your entry':'Experiment'}</h2>${m.knobs?.length?`<div class="row" style="align-items:end">${m.knobs.map(k=>`<label class="sm">${esc(k.label)}<br><select data-k="${k.id}" ${lockKnobs?'disabled':''}>${k.options.map(o=>`<option value="${esc(JSON.stringify(o))}" ${JSON.stringify(lockKnobs?k.default:((ses.knobs||{})[k.id]??k.default))===JSON.stringify(o)?'selected':''}>${esc(o)}</option>`).join('')}</select></label>`).join('')}</div>${lockKnobs?'<p class="sm">Default settings are used for your first scored run. Knobs unlock afterwards so you can ablate.</p>':''}`:''}
   <div class="row"><button class="go" id="go" ${can?'':'disabled'}>${race?'Enter the race':inc?'Run with my file':'Run with my code'}</button><button id="st" hidden>Stop</button>${can?'':`<button id="rf">Run with the reference code</button><span class="sm">Your code has to pass its tests first.</span>`}</div>${m.goal?`<p class="sm">Goal: ${inl(m.goal)} ${p.goal?'<b class="good">Reached.</b>':''}</p>`:''}</section>`}
 function renderHistory(){
   const hb=$('#hist');if(!hb)return;
   if(ses.runs.length<2){hb.innerHTML='';return}
   hb.innerHTML=`<div class="hist"><div class="row sb"><b>Saved runs (${ses.runs.length})</b><span class="sm">Click any run to inspect its charts</span></div><div class="pills">${ses.runs.map((r,idx)=>`<button type="button" data-ri="${idx}" class="${idx===ses.sel?'on':''}">#${idx+1} · ${esc(knobTag(m,r.knobs))}${r.reference?' (ref)':''}</button>`).join('')}</div>${compareTable(ses.runs,m)}</div>`;
   $$('[data-ri]',hb).forEach(b=>b.onclick=()=>{ses.sel=+b.dataset.ri;renderHistory();renderRun($('#out'),ses.runs[ses.sel],`Run #${ses.sel+1} (${knobTag(m,ses.runs[ses.sel].knobs)})`)})}
 function exp(keepLive=false){const p=P(),box=$('#p-exp'),locked=!!p.answers,race=m.kind==='race',debOk=inc?locked:(locked||p.runs);
  const body=inc&&!locked?expBlock(p,locked)+'<div id="hist"></div><div id="out" class="col"></div>'+predBlock(p,locked):predBlock(p,locked)+expBlock(p,locked)+'<div id="hist"></div><div id="out" class="col"></div>';
  box.innerHTML=`<div class="col">${body}${race?'<section id="lb"></section>':''}${debOk?`<section class="inline-deb"><h2 style="margin-bottom:10px">What happened</h2>${md(m.debrief)}<div class="row" style="margin-top:20px">${nextM?`<button class="go" data-nextm>Next: ${esc(nextM.title)}</button>`:''}<a href="#route/${rid}">All missions</a></div></section>`:''}</div>`;
  $$('[data-g]',box).forEach(i=>i.oninput=()=>{G[i.dataset.g]=+i.value;i.nextElementSibling.textContent=fmt(+i.value)});$$('input[type=radio]',box).forEach(i=>i.onchange=()=>G[i.name.slice(2)]=i.value);
  $('#go').onclick=()=>runExp(false);if($('#rf'))$('#rf').onclick=()=>runExp(true);$('#st').onclick=()=>api('stop',{});
  if($('#dg'))$('#dg').onclick=async()=>{const guesses={};for(const s of m.predict){if(!G[s.id])return toast('Pick a cause first.');guesses[s.id]=G[s.id]}try{S.progress[id]=await api('diagnose',{id,guesses});sc();exp();toast('Diagnosis scored.')}catch(e){toast(e.message)}};
  $$('[data-nextm]',box).forEach(b=>b.onclick=()=>location.hash=`route/${rid}/m/${nextM.id}`);
  if(race)board();
  renderHistory();
  if(!keepLive&&ses.sel>=0&&ses.runs[ses.sel])renderRun($('#out'),ses.runs[ses.sel],`Run #${ses.sel+1} (${knobTag(m,ses.runs[ses.sel].knobs)})`)}
 async function runExp(reference){if(busy)return;await save();const p=P(),first=!inc&&m.predict?.length&&!p.answers;let guesses=null;if(first){guesses={};for(const s of m.predict){if(s.options&&!G[s.id])return toast('Pick an answer first. A guess is fine.');guesses[s.id]=G[s.id]??s.start}}
  ses.knobs=Object.fromEntries($$('[data-k]').map(k=>[k.dataset.k,JSON.parse(k.value)]));
  let job;try{job=(await api('run',{id,kind:'experiment',knobs:ses.knobs,guesses,reference})).job}catch(e){return toast(e.message)}
  $('#go').disabled=true;if($('#rf'))$('#rf').disabled=true;$('#st').hidden=false;$$('[data-g],[data-k],input[type=radio],#dg').forEach(i=>i.disabled=true);
  const out=$('#out'),{C,on}=runView(out,()=>alive);let failed=false;
  listen(job,async e=>{if(!$('.charts',out))return;if(e.t==='error'||e.t==='stopped')failed=true;on(e);
   if(e.t==='race'){S.race.push({...e.row,at:Date.now()/1000})}
   if(e.t==='end'){
     if(!failed){try{const r=await api('runs?id='+id);if(alive){ses.runs=r.runs||[];ses.sel=ses.runs.length-1}}catch(_){}}
     if(!alive)return;
     if(failed){const nodes=[...out.childNodes];exp(true);$('#out').append(...nodes);Object.values(C).forEach(c=>{c.drawn=false;c.later()})}
     else{exp();if(first&&P().answers)$('#p-exp').scrollTop=0}}})}
 function board(){const r=[...S.race].sort((a,b)=>a.loss-b.loss);$('#lb').innerHTML=`<h2>Leaderboard</h2>${r.length?`<div class="scroll"><table><tr><th></th><th>Entry</th><th>Val loss</th><th>Params</th><th>Cache per token</th><th>Steps</th><th>Your code</th><th></th></tr>${r.slice(0,40).map((x,i)=>`<tr><td>${i+1}</td><td>${esc(x.name)}<br><span class="sm">${esc(x.config)}</span></td><td><b>${fmt(x.loss)}</b></td><td>${fmt(x.params)}</td><td>${fmt(x.cache)} B</td><td>${fmt(x.steps)}</td><td>${esc(x.mine)}</td><td>${x.valid?'':'<span class="bad">over a limit</span>'}</td></tr>`).join('')}</table></div>`:'<p class="sm">No entries yet. The rivals join your first run.</p>'}`}
 function deb(){const p=P(),ok=inc?p.answers:(p.answers||p.runs);$('#p-deb').innerHTML=ok||cur.force?`<h2 style="margin-bottom:10px">What happened</h2>${md(m.debrief)}<div class="row" style="margin-top:24px">${nextM?`<button class="go" id="nn">Next: ${esc(nextM.title)}</button>`:''}<button id="bc">Back to charts</button><a href="#route/${rid}">All missions</a></div>`:`<p>The debrief explains the measured result, so ${inc?'run the experiment and commit your diagnosis':'run the experiment'} first.</p><p style="margin-top:10px"><button id="fo">Read it anyway</button></p>`;if($('#nn'))$('#nn').onclick=()=>location.hash=`route/${rid}/m/${nextM.id}`;if($('#bc'))$('#bc').onclick=()=>show('exp');if($('#fo'))$('#fo').onclick=()=>{cur.force=true;deb()}}
 sc();hints();show('code');scrollTo(0,0)}

/* ---- Router ---- */
function route(){
  const raw=location.hash.slice(1),[h,qs]=raw.split('?'),q=new URLSearchParams(qs||''),seg=h.split('/').filter(Boolean);
  if(!seg.length)return routesHub();
  if(seg[0]==='course'&&seg[1]&&window.Course){
    cur?.leave?.();
    cur=Course.route(seg,q);
    return;
  }
  if(seg[0]==='route'&&RBY[seg[1]]){
    const rid=seg[1];
    if(seg.length===2)return routeHome(rid);
    if(seg[2]==='learn'&&seg.length===3)return syllabus(rid).catch(e=>toast(e.message));
    if(seg[2]==='learn'&&BY[seg[3]])return lesson(seg[3],q.get('nospoil')==='1').catch(e=>toast(e.message));
    if(seg[2]==='m'&&BY[seg[3]])return mission(seg[3]).catch(e=>toast(e.message));
    return routeHome(rid);
  }
  /* backwards-compatible legacy hashes */
  if(seg[0]==='learn'){
    if(seg[1]&&BY[seg[1]])return lesson(seg[1],q.get('nospoil')==='1').catch(e=>toast(e.message));
    if(S.routes.length)return syllabus(S.routes[0].id).catch(e=>toast(e.message));
    return routesHub();
  }
  if(BY[seg[0]])return mission(seg[0]).catch(e=>toast(e.message));
  routesHub();
}

async function refreshState(){
  S=await api('state');
  RBY=Object.fromEntries(S.routes.map(r=>[r.id,r]));
  BY=Object.fromEntries(S.missions.map(m=>[m.id,m]));
  return S;
}

(async()=>{
  try{await refreshState()}catch(e){app.innerHTML='<p style="padding:24px">Could not reach the server. Please make sure it is running and reload.</p>';return}
  if(window.Course)Course.init({app,api,toast,esc,inl,md,theme,refreshState,reroute:route});
  addEventListener('hashchange',route);
  route();
})();
})();
