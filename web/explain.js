/* Animated explainers. A lesson computes real numbers in build(params) and returns steps; every step draws a full scene.
   Items keep their id between steps, so the engine moves, resizes and fades them from one scene to the next. */
window.Explain=(()=>{
const NS='http://www.w3.org/2000/svg',W=760,H=380,all={};
const el=(n,a={})=>{const e=document.createElementNS(NS,n);for(const k in a)e.setAttribute(k,a[k]);return e};
/* ---- numbers ---- */
const f=(v,d=1)=>{const s=(+v).toFixed(d);return(+s===0?s.replace('-',''):s).replace('-','−')};
const rng=s=>()=>{s|=0;s=s+0x6D2B79F5|0;let t=Math.imul(s^s>>>15,1|s);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296};
const rand=(r,n,m,a=1)=>Array.from({length:n},()=>Array.from({length:m},()=>+((r()*2-1)*a).toFixed(1)));
const tr=A=>A[0].map((_,j)=>A.map(r=>r[j]));
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
const mm=(A,B)=>{const C=tr(B);return A.map(r=>C.map(c=>dot(r,c)))};
const soft=(v,t=1)=>{const m=Math.max(...v.filter(isFinite)),e=v.map(x=>isFinite(x)?Math.exp((x-m)/t):0),s=e.reduce((a,b)=>a+b,0);return e.map(x=>x/s)};
const sum=a=>a.reduce((x,y)=>x+y,0),range=n=>Array.from({length:n},(_,i)=>i);
/* ---- colours: tints that keep normal text readable ---- */
const mix=(n,p=35)=>`color-mix(in srgb,var(--s${n}) ${Math.round(p)}%,var(--surface))`;
const heat=(v,max=1,n=1)=>`color-mix(in srgb,var(--s${v<0?2:n}) ${Math.round(Math.min(1,Math.abs(v)/max)*55)}%,var(--surface2))`;
/* ---- scene ---- */
class Scene{
 constructor(){this.items=[]}
 box(id,x,y,w,h,o={}){this.items.push({k:'box',id,n:{x,y,w,h,o:o.o??1},...o})}
 text(id,x,y,t,o={}){this.items.push({k:'text',id,n:{x,y,o:o.o??1},...o,t})}
 line(id,x,y,x2,y2,o={}){this.items.push({k:'line',id,n:{x,y,x2,y2,o:o.o??1},...o})}
 curve(id,pts,o={}){this.items.push({k:'curve',id,n:{o:o.o??1},pts:pts.flat(),...o})}
 dot(id,x,y,r,o={}){this.box(id,x-r,y-r,2*r,2*r,{r,s:'var(--surface)',sw:2,...o})}
 /* matrix. pos(i,j) overrides the place, so that a transpose or a split is a movement */
 mat(id,x,y,A,o={}){const cw=o.cw??44,ch=o.ch??28,g=o.g??3,at=o.pos||((i,j)=>[x+j*(cw+g),y+i*(ch+g)]);
  A.forEach((r,i)=>r.forEach((v,j)=>{const[a,b]=at(i,j);this.box(`${id}_${i}_${j}`,a,b,cw,ch,{t:o.t?o.t(v,i,j):f(v),f:o.f?o.f(v,i,j):heat(v,o.max??1.5,o.n??1),o:o.o?o.o(v,i,j):1,s:o.s?o.s(v,i,j):undefined,fs:o.fs??12.5})}));
  o.rl?.forEach((t,i)=>this.text(`${id}_r${i}`,at(i,0)[0]-8,at(i,0)[1]+ch/2,t,{a:'end',fs:12.5,c:'var(--ink2)'}));
  o.cl?.forEach((t,j)=>this.text(`${id}_c${j}`,at(0,j)[0]+cw/2,at(0,j)[1]-10,t,{a:'middle',fs:12.5,c:'var(--ink2)'}));
  if(o.title)this.text(id+'_t',x,y-(o.cl?28:12),o.title,{b:1,fs:13.5})}
 /* vertical bars from a zero line */
 bars(id,x,y,vals,o={}){const w=o.w??34,g=o.g??8,h=o.h??100,max=o.max??Math.max(...vals.map(Math.abs));vals.forEach((v,i)=>{const L=Math.max(1,Math.min(1,Math.abs(v)/max)*h),X=x+i*(w+g);
  this.box(`${id}_${i}`,X,v<0?y:y-L,w,L,{f:o.f?o.f(v,i):`var(--s${v<0?2:o.n??1})`,r:2,o:o.o?o.o(v,i):1});if(o.val!==0)this.text(`${id}_v${i}`,X+w/2,v<0?y+L+11:y-L-9,o.t?o.t(v,i):f(v,2),{a:'middle',fs:12,o:o.o?o.o(v,i):1});
  if(o.l)this.text(`${id}_l${i}`,X+w/2,y+(o.ly??14),o.l[i],{a:'middle',fs:12.5,c:'var(--ink2)'})});
  this.line(id+'_z',x-4,y,x+vals.length*(w+g)-g+4,y,{c:'var(--line)'});if(o.title)this.text(id+'_t',x,o.ty??y-h-28,o.title,{b:1,fs:13.5})}
 /* axes. returns (x,y)=>pixel */
 axes(id,x,y,w,h,xr,yr,o={}){this.line(id+'_x',x,y+h,x+w,y+h,{c:'var(--line)',w:1.5});this.line(id+'_y',x,y,x,y+h,{c:'var(--line)',w:1.5});if(o.title)this.text(id+'_t',x,y-16,o.title,{b:1,fs:13.5});if(o.xl)this.text(id+'_xl',x+w,y+h+16,o.xl,{a:'end',fs:12,c:'var(--ink2)'});
  (o.yt||[]).forEach(([v,t],i)=>this.text(id+'_yt'+i,x-7,y+h-(v-yr[0])/(yr[1]-yr[0])*h,t,{a:'end',fs:12,c:'var(--ink2)'}));return(a,b)=>[x+(a-xr[0])/(xr[1]-xr[0])*w,y+h-(b-yr[0])/(yr[1]-yr[0])*h]}
}
/* ---- renderer ---- */
class Stage{
 constructor(svg){this.svg=svg;this.m=new Map();this.raf=0}
 show(scene,ms=650){cancelAnimationFrame(this.raf);if(matchMedia('(prefers-reduced-motion:reduce)').matches)ms=0;const seen=new Set(),svg=this.svg;let prev=null;
  for(const it of scene.items){if(seen.has(it.id))throw Error('duplicate id '+it.id);seen.add(it.id);let r=this.m.get(it.id);if(r&&r.k!==it.k){r.g.remove();r=null}
   if(!r){r=this.make(it);r.cur={...it.n,o:0};r.pc=it.pts&&[...it.pts];if(it.from){r.cur.x=it.from[0];r.cur.y=it.from[1]}this.m.set(it.id,r)}
   r.a={...r.cur};r.b=it.n;r.pa=r.pc;r.pb=it.pts;if(r.pa&&r.pa.length!==r.pb.length)r.pa=r.pb;r.gone=false;this.dress(r,it);
   const want=prev?prev.nextSibling:svg.firstChild;if(want!==r.g)svg.insertBefore(r.g,want);prev=r.g}
  for(const[id,r]of this.m)if(!seen.has(id)){r.a={...r.cur};r.b={...r.cur,o:0};r.pa=r.pb=r.pc;r.gone=true}
  const t0=performance.now(),tick=t=>{const p=ms?Math.min(1,Math.max(0,(t-t0)/ms)):1,e=p<.5?4*p**3:1-(-2*p+2)**3/2;for(const[id,r]of this.m){for(const k in r.b)r.cur[k]=(r.a[k]??r.b[k])+(r.b[k]-(r.a[k]??r.b[k]))*e;if(r.pb)r.pc=r.pb.map((v,i)=>r.pa[i]+(v-r.pa[i])*e);this.put(r);if(p===1&&r.gone){r.g.remove();this.m.delete(id)}}if(p<1)this.raf=requestAnimationFrame(tick)};
  ms?this.raf=requestAnimationFrame(tick):tick(t0)}
 make(it){const g=el('g');const r={k:it.k,g};if(it.k==='box'){r.s=el('rect');r.t=el('text',{'text-anchor':'middle','dominant-baseline':'central'});g.append(r.s,r.t)}else if(it.k==='text'){r.t=el('text',{'dominant-baseline':'central'});g.append(r.t)}else if(it.k==='line'){r.s=el('line');g.append(r.s);r.h=el('path',{d:'M0,0 L-8,-4 L-8,4 Z'});g.append(r.h)}else{r.s=el('path',{fill:'none','stroke-linejoin':'round','stroke-linecap':'round'});g.append(r.s)}return r}
 dress(r,it){if(r.t){r.t.textContent=it.t??'';r.t.style.fontSize=(it.fs??14)+'px';r.t.style.fontWeight=it.b?600:400;r.t.style.fill=it.c||'var(--ink)';r.t.style.fontFamily=it.mono?'var(--mono)':'';if(it.k==='text')r.t.setAttribute('text-anchor',it.a||'start')}
  if(it.k==='box'){r.s.style.fill=it.f||'var(--surface2)';r.s.style.stroke=it.s||'none';r.s.style.strokeWidth=it.sw??(it.s?2:0);r.s.setAttribute('rx',it.r??3);r.s.setAttribute('stroke-dasharray',it.dash?'4 3':'none')}
  if(it.k==='line'){r.s.style.stroke=r.h.style.fill=it.c||'var(--ink2)';r.s.style.strokeWidth=it.w??1.5;r.s.setAttribute('stroke-dasharray',it.dash?'4 4':'none');r.h.style.display=it.arr?'':'none'}
  if(it.k==='curve'){r.s.style.stroke=it.c||'var(--s1)';r.s.style.strokeWidth=it.w??2.5;r.s.setAttribute('stroke-dasharray',it.dash?'5 5':'none');r.s.style.fill=it.fill||'none'}}
 put(r){const c=r.cur;r.g.setAttribute('opacity',Math.max(0,c.o));if(r.k==='box'){r.g.setAttribute('transform',`translate(${c.x},${c.y})`);r.s.setAttribute('width',Math.max(0,c.w));r.s.setAttribute('height',Math.max(0,c.h));r.t.setAttribute('x',c.w/2);r.t.setAttribute('y',c.h/2)}
  else if(r.k==='text')r.g.setAttribute('transform',`translate(${c.x},${c.y})`);
  else if(r.k==='line'){for(const[a,b]of[['x1','x'],['y1','y'],['x2','x2'],['y2','y2']])r.s.setAttribute(a,c[b]);r.h.setAttribute('transform',`translate(${c.x2},${c.y2}) rotate(${Math.atan2(c.y2-c.y,c.x2-c.x)*180/Math.PI})`)}
  else{let d='';for(let i=0;i<r.pc.length;i+=2)d+=(i?'L':'M')+r.pc[i].toFixed(1)+','+r.pc[i+1].toFixed(1);r.s.setAttribute('d',d)}}
}
const X=(id,d)=>{all[id]=d};
/* st(text, code lines to highlight, draw, broken?, extra?)  A code entry is a piece of a line, [first, last], or {after, text}. */
const st=(say,code,draw,bug=false,extra={})=>{const ex=typeof bug==='object'&&bug?bug:extra,b=typeof bug==='boolean'?bug:!!ex.bug;return{say,code:[].concat(code||[]).length?code:[],draw,bug:b,title:ex.title||'',q:ex.q||null}};
function lines(src,code){const L=src.split('\n'),out=[],find=(s,from=0)=>{const i=L.findIndex((l,n)=>n>=from&&l.includes(s));if(i<0)throw Error('not in the code: '+s);return i};
 for(const c of code){if(Array.isArray(c)){const a=find(c[0]),b=find(c[1],a);for(let i=a;i<=b;i++)out.push(i)}else if(c&&typeof c==='object'){const a=find(c.after),b=find(c.text,a);if(c.end){const e=find(c.end,b);for(let i=b;i<=e;i++)out.push(i)}else out.push(b)}else out.push(find(c))}return out}
const params=(d,p={})=>Object.fromEntries((d.params||[]).map(q=>{const v=p[q.id];if(q.kind==='text'&&typeof v==='string'&&v.trim())return[q.id,v.slice(0,24)];return[q.id,q.options.includes(v)?v:q.default]}));
return{W,H,all,X,st,lines,params,Scene,Stage,f,rng,rand,tr,dot,mm,soft,sum,range,mix,heat}})();
