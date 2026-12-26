/* Act 1 (baseline) and act 2 (the Llama block). */
(()=>{const{X,st,f,rng,rand,tr,dot,mm,soft,sum,range,mix,heat}=Explain;
const WORDS=['the','cat','sat','down'],INK2='var(--ink2)',GOOD='var(--good)',BAD='var(--bad)',ACT='var(--act)',TODO='var(--todo)';
const enc=new TextEncoder(),dec=new TextDecoder('utf-8',{fatal:false});
const arc=(cx,cy,r,a1,a2,steps=20)=>range(steps+1).map(k=>{const a=a1+(a2-a1)*k/steps;return[cx+r*Math.cos(a),cy-r*Math.sin(a)]});

/* ---------- a1 ---------- */
X('a1_bpe',{idea:'A tokenizer learns which neighbouring symbols to glue together. It starts from raw UTF-8 bytes and repeats one move: find the most common pair, give it a new id.',
params:[{id:'text',label:'Training text',options:['low lower lowest','bcbc abab aaa','banana bandana'],default:'low lower lowest'},{id:'word',label:'Text to encode',kind:'text',options:['slower','aaabc','café'],default:'slower'}],
build({text,word}){const x0=30;
 const tokTxt=bs=>{const s=dec.decode(new Uint8Array(bs));if(s.includes('\uFFFD')||bs.some(b=>b<32||b===127))return bs.map(b=>'0x'+b.toString(16).padStart(2,'0')).join(' ');return s.replace(/ /g,'␣')};
 const start=t=>Array.from(enc.encode(t)).map((b,i)=>({bs:[b],s:tokTxt([b]),id:b,at:i,n:1}));
 const pairs=ids=>{const c=new Map();for(let i=0;i+1<ids.length;i++){const k=ids[i].id+','+ids[i+1].id;if(!c.has(k))c.set(k,{n:0,a:ids[i].s,b:ids[i+1].s,ia:ids[i].id,ib:ids[i+1].id});c.get(k).n++}return[...c].map(([k,v])=>({k,...v}))};
 const matchIdx=(ids,k)=>{const set=new Set();for(let i=0;i<ids.length;){if(i+1<ids.length&&ids[i].id+','+ids[i+1].id===k){set.add(i);set.add(i+1);i+=2}else i++}return set};
 const merge=(ids,k,id)=>{const o=[];for(let i=0;i<ids.length;){if(i+1<ids.length&&ids[i].id+','+ids[i+1].id===k){const bs=[...ids[i].bs,...ids[i+1].bs];o.push({bs,s:tokTxt(bs),id,at:ids[i].at,n:ids[i].n+ids[i+1].n});i+=2}else o.push(ids[i++])}return o};
 const cwFor=ids=>Math.min(40,Math.floor(700/Math.max(1,sum(ids.map(t=>t.n)))));
 const row=(S,id,y,ids,hitSet=null,newId=null,loseSet=null)=>{const cw=cwFor(ids),fs=cw>=32?14:cw>=22?12:10,ifs=cw>=26?11.5:9.5;
  ids.forEach((t,i)=>{const hot=hitSet&&hitSet.has(i),lose=!hot&&loseSet&&loseSet.has(i),fresh=newId!=null&&t.id===newId,bw=Math.max(12,t.n*cw-4),bFs=t.s.length*(fs*0.64)>bw-6?Math.max(8.5,(bw-6)/(t.s.length*0.64)):fs;
   S.box(`${id}${t.at}`,x0+t.at*cw,y,bw,34,{t:t.s,mono:1,fs:bFs,f:t.id<256?'var(--surface2)':mix((t.id-256)%6+1,fresh?55:38),s:hot?TODO:lose?BAD:fresh?ACT:'var(--line)',sw:hot||lose||fresh?2.5:1});
   S.text(`${id}i${t.at}`,x0+t.at*cw+bw/2,y+46,t.id,{a:'middle',fs:ifs,c:INK2,mono:1})})};
 const rules=(S,M,hiIdx=-1)=>{S.text('rt',452,148,'Merge rules (order learned)',{b:1,fs:13});
  if(!M.length)S.text('r0',452,174,'(none yet)',{fs:12.5,c:INK2});
  M.forEach((m,i)=>{if(i===hiIdx)S.box('rm',446,162+i*25,286,24,{f:mix(2,20),s:TODO,sw:2,r:4});
   S.text('r'+i,452,174+i*25,`${m.id}:  ${m.a} + ${m.b}  →  ${m.ab}`,{mono:1,fs:12.5,b:i===hiIdx})})};
 const leg=S=>S.legend('lg',x0,356,[['var(--surface2)','raw byte (<256)',{s:'var(--line)'}],[mix(1,40),'merged token (≥256)'],[mix(2,25),'matched pair',{s:TODO}]],{itemW:178});
 const out=[];let ids=start(text);const M=[],textB=ids.length;
 {const s=ids;out.push(st(`Every character starts as its UTF-8 byte sequence: ${s.length} bytes, ${s.length} tokens. Ids 0 to 255 are taken by raw bytes, so the first learned merge will get id 256.`,['ids = list(text.encode("utf-8"))'],S=>{S.text('h',x0,44,'Training text as UTF-8 bytes',{b:1});row(S,'b',64,s);rules(S,[]);leg(S)},false,{title:'Raw bytes',eq:'ids = list(text.encode("utf-8"))',dims:`${s.length} UTF-8 bytes · ${s.length} tokens · base vocab 0..255`}))}
 for(let r=0;r<4;r++){const P=pairs(ids),best=P.length?P.reduce((a,b)=>b.n>a.n?b:a):null;if(!best||best.n<2)break;const now=ids,top=[...P].sort((a,b)=>b.n-a.n).slice(0,5),m0=[...M],id=256+r,hits=matchIdx(now,best.k),maxN=top[0].n;
  out.push(st(`Count all neighbouring pairs. **${best.a}${best.b}** occurs ${best.n} times${P.filter(p=>p.n===best.n).length>1?' (ties break by first seen)':', more than any other'}. Only non-overlapping left-to-right matches are outlined.`,['Counter(zip(ids, ids[1:]))'],S=>{S.text('h',x0,44,`Training text · round ${r+1}`,{b:1});row(S,'b',64,now,hits);S.text('ct',x0,148,'Pair counts',{b:1,fs:13});top.forEach((p,i)=>{S.text('cl'+i,x0,174+i*26,`${p.a} + ${p.b}`,{mono:1,fs:12.5});const bw=Math.max(26,p.n/maxN*190);S.box('cb'+i,x0+128,164+i*26,bw,20,{t:p.n,fs:12,f:p.k===best.k?mix(2,45):'var(--surface2)',s:p.k===best.k?TODO:'var(--line)',sw:p.k===best.k?2:1})});rules(S,m0);leg(S)},false,{title:`Count #${r+1}`,eq:`pair* = argmax count(a, b) = (${best.a}, ${best.b}) × ${best.n}`,dims:`round ${r+1} · ${now.length} tokens · ${P.length} unique pairs`}));
  ids=merge(ids,best.k,id);const ab=tokTxt(ids.find(t=>t.id===id).bs);M.push({k:best.k,a:best.a,b:best.b,ab,id});const after=ids,m1=[...M];
  out.push(st(`Replace every non-overlapping **${best.a}${best.b}** left to right with id **${id}** (e.g. a triple \`aaa\` becomes \`[${id}, a]\`). ${now.length} tokens shrink to ${after.length}, and the rule appends to the list.`,['out.append(new_id)','i += 2','merges[pair] = new_id'],S=>{S.text('h',x0,44,`Training text · after merge ${id}`,{b:1});row(S,'b',64,after,null,id);rules(S,m1,m1.length-1);leg(S)},false,{title:`Merge ${id}`,eq:`merge(${best.a}, ${best.b}) → ${id}   (non-overlapping, left-to-right)`,dims:`${now.length} → ${after.length} tokens · ${m1.length} rules`}));}
 const fin=ids,rank=new Map(M.map((m,idx)=>[m.k,{m,idx}]));let w=start(word);const w0=w,wordB=w0.length;
 out.push(st(`Now encode unseen text **${word}** (${wordB} UTF-8 bytes${wordB>word.length?' — multi-byte UTF-8!':''}). Only the learned merge table carries over from training.`,[{after:'def encode',text:'ids = list(text.encode("utf-8"))'}],S=>{S.text('h',x0,44,`Encode "${word}" as UTF-8 bytes`,{b:1});row(S,'w',64,w0);rules(S,M);leg(S)},false,{title:'Encode bytes',eq:`ids = list("${word}".encode("utf-8"))`,dims:`${wordB} UTF-8 bytes · ${M.length} merge rules`,q:{prompt:'Suppose merges learned `bc → 256` first and `ab → 257` second. Encoding `"abc"` should apply which merge first?',options:['`bc` (earliest learned / lowest rank)','`ab` (leftmost in the word)'],answer:0,why:'BPE encode always picks the lowest merge rank present, matching the exact order training built subwords.'}}));
 for(let step=0;step<8;step++){const adj=pairs(w).filter(p=>rank.has(p.k)).map(p=>({...p,...rank.get(p.k)})).sort((a,b)=>a.idx-b.idx);if(!adj.length)break;
  const win=adj[0],wBefore=w,winSet=matchIdx(wBefore,win.k),loseSet=new Set();adj.slice(1).forEach(p=>matchIdx(wBefore,p.k).forEach(ix=>loseSet.add(ix)));
  out.push(st(adj.length>1?`**Rank conflict!** ${adj.length} rules match at once. Pick the **lowest merge id** (${win.m.id}: \`${win.m.a}+${win.m.b}\`), even if a higher-id rule sits further left.`:`Check all adjacent pairs against the merge table. Only rule **${win.m.id}** (\`${win.m.a}+${win.m.b}\`) matches, so it goes next.`,['pair = min(zip(ids, ids[1:])'],S=>{S.text('h',x0,44,`Encode "${word}" · compare candidate ranks`,{b:1});row(S,'w',64,wBefore,winSet,null,loseSet);
   S.text('ct',x0,148,'Matching pairs in current sequence',{b:1,fs:13});
   adj.slice(0,4).forEach((c,i)=>S.box('cd'+i,x0,164+i*30,388,24,{t:`${c.m.a} + ${c.m.b}   rank ${c.m.id}   ${i===0?'← lowest rank (WINS)':'wait (higher rank)'}`,mono:1,fs:12,f:i===0?mix(2,32):'var(--surface2)',s:i===0?TODO:BAD,sw:i===0?2:1}));
   rules(S,M,win.idx);leg(S)},false,{title:`Rank ${win.m.id}`,eq:`pair* = argmin_{p ∈ adj(ids)} merges[p] = (${win.m.a}, ${win.m.b}) [id ${win.m.id}]`,dims:`${adj.length} candidate${adj.length>1?'s':''} · ${wBefore.length} tokens`}));
  w=merge(w,win.k,win.m.id);const wAfter=w;
  out.push(st(`Apply rule **${win.m.id}** (\`${win.m.a}+${win.m.b} → ${win.m.ab}\`). ${wBefore.length} tokens become ${wAfter.length}.`,['ids = merge(ids, pair, merges[pair])'],S=>{S.text('h',x0,44,`Encode "${word}" · applied rule ${win.m.id}`,{b:1});row(S,'w',64,wAfter,null,win.m.id);rules(S,M,win.idx);leg(S)},false,{title:`Apply ${win.m.id}`,eq:`ids = merge(ids, (${win.m.a}, ${win.m.b}), ${win.m.id})`,dims:`${wBefore.length} → ${wAfter.length} tokens`}))}
 const wFin=w;
 out.push(st(`No more adjacent pairs match, so encoding stops at **${wFin.length}** tokens (${f(wordB/wFin.length,2)} bytes/token). **Decode** simply looks up \`vocab[id]\` for each id, concatenates the raw bytes, and decodes UTF-8.`,['if pair not in merges:','vocab[new_id] = vocab[a] + vocab[b]','return b"".join(vocab[i] for i in ids)'],S=>{S.text('h',x0,44,`Decode lookup: ${wFin.length} token IDs → "${word}" (${wordB} UTF-8 bytes)`,{b:1});
  const cw=cwFor(wFin);row(S,'w',64,wFin);
  wFin.forEach((t,i)=>{const bw=Math.max(12,t.n*cw-4),cx=x0+t.at*cw+bw/2,hx=t.bs.map(b=>b.toString(16).padStart(2,'0')).join(' '),hFs=hx.length*6.8>bw-4?Math.max(8,(bw-4)/(hx.length*0.64)):10.5;
   S.line('da'+i,cx,122,cx,152,{arr:1,c:ACT});
   S.box('db'+i,x0+t.at*cw,156,bw,30,{t:hx,mono:1,fs:hFs,f:mix(3,28),s:'var(--line)',sw:1})});
  S.line('dj',x0,204,x0+sum(wFin.map(t=>t.n))*cw-4,204,{c:'var(--line)'});
  S.box('dout',x0,218,460,38,{t:`b"".join(vocab[i] for i in ids).decode("utf-8")  →  "${word}"`,mono:1,fs:12.5,f:mix(3,35),s:GOOD,sw:2});
  S.text('cmp',x0,280,`Encoded "${word}": ${wordB} B → ${wFin.length} tok (${f(wordB/wFin.length,2)} B/tok)`,{fs:12.5,c:INK2});
  S.text('cmp2',x0,302,`Training text: ${textB} B → ${fin.length} tok (${f(textB/fin.length,2)} B/tok)`,{fs:12.5,c:INK2});
  leg(S)},false,{title:'Decode',eq:'decode(ids) = b"".join(vocab[i] for i in ids).decode("utf-8")',dims:`${wordB} B → ${wFin.length} tok (${f(wordB/wFin.length,2)} B/tok)`}));
 return out}});

/* ---------- a2 ---------- */
const attn=(seed=7)=>{const r=rng(seed),x=rand(r,4,4,1.0),Wq=rand(r,4,4,1.2),Wk=rand(r,4,4,1.2),Wv=rand(r,4,4,1.0),Wo=rand(r,4,4,0.9),Q=mm(x,Wq),K=mm(x,Wk),V=mm(x,Wv);return{x,Wq,Wk,Wv,Wo,Q,K,V}};
X('a2_attention',{idea:'Each token asks a question (query), offers a label (key) and carries content (value). Attention compares every query with every key and mixes the values accordingly.',
params:[{id:'head',label:'Head to follow',kind:'toggle',options:[1,2],default:1},{id:'mask',label:'Causal mask',kind:'toggle',options:['on','off'],default:'on'}],
build({head,mask}){const{x,Wq,Wo,Q,K,V}=attn(),h=head-1,cut=A=>A.map(r=>r.slice(2*h,2*h+2)),q=cut(Q),k=cut(K),v=cut(V),sc=mm(q,tr(k)),ms=sc.map((r,i)=>r.map((a,j)=>mask==='on'&&j>i?-Infinity:a)),scaled=ms.map(r=>r.map(a=>isFinite(a)?a/Math.SQRT2:-Infinity)),w=scaled.map(r=>soft(r)),c=mm(w,v);
 const other=(()=>{const g=1-h,cu=A=>A.map(r=>r.slice(2*g,2*g+2)),a=mm(cu(Q),tr(cu(K))).map((r,i)=>soft(r.map((z,j)=>(mask==='on'&&j>i?-Infinity:z)/Math.SQRT2)));return mm(a,cu(V))})();
 const concat=range(4).map(i=>h?[...other[i],...c[i]]:[...c[i],...other[i]]),outM=mm(concat,Wo);
 const inf=t=>isFinite(t)?f(t):'−∞';
 const sLeg=(S,x,y,extra=[])=>S.legend('lg',x,y,[[mix(1,48),'positive (+)'],[mix(2,48),'negative (−)'],...extra],{itemW:136});
 const posQ=(i,j)=>[56+(j-2*h)*45,152+i*31],posK=(i,j)=>[192+i*45,58+(j-2*h)*31];
 const drawQK=(S,op=1,hotQ=null,hotK=null)=>{
  S.mat('Q',0,0,Q,{cw:42,ch:28,g:3,n:1,max:2.4,pos:(i,j)=>(j>>1)===h?posQ(i,j):posQ(i,2*h),o:(_,i,j)=>(j>>1)===h?op:0,s:(_,i,j)=>hotQ&&hotQ(i,j)?TODO:undefined});
  S.mat('K',0,0,K,{cw:42,ch:28,g:3,n:1,max:2.4,pos:(i,j)=>(j>>1)===h?posK(i,j):posK(i,2*h),o:(_,i,j)=>(j>>1)===h?op:0,s:(_,i,j)=>hotK&&hotK(i,j)?TODO:undefined});
  WORDS.forEach((t,i)=>{S.text('ql'+i,48,166+i*31,t,{a:'end',fs:12,c:INK2,o:op});S.text('kl'+i,213+i*45,45,t,{a:'middle',fs:12,c:INK2,o:op})});
  S.text('Qt',56,288,`Q_${head}`,{b:1,fs:13,o:op});S.text('Qsh',56,304,'(4×2)',{mono:1,fs:11.5,c:INK2,o:op});
  S.text('Kt',192,22,`K_${head}ᵀ (Keys →)`,{b:1,fs:13,o:op});S.text('Ksh',378,74,'(2×4)',{mono:1,fs:11.5,c:INK2,o:op})};
 const drawA=(S,A,title,shape,tx,hot,max=2.5,badFn=null)=>{
  S.mat('A',192,152,A,{cw:42,ch:28,g:3,n:1,max,t:tx,f:(z,i,j)=>!isFinite(z)?'var(--surface2)':heat(z,max,1),s:(z,i,j)=>badFn&&badFn(i,j)?BAD:hot&&hot(i,j)?TODO:undefined});
  S.text('At',192,288,title,{b:1,fs:13});S.text('Ash',192,304,shape,{mono:1,fs:11.5,c:INK2})};
 const qSat0Terms=range(4).map(d=>`${f(x[2][d])}·${f(Wq[d][0])}`).join(' + ').replace(/\+ −/g,'− ');
 const expsSat=scaled[2].map(z=>isFinite(z)?Math.exp(z):0),Zsat=sum(expsSat);
 const mixTerms0=range(4).filter(j=>w[2][j]>1e-4).map(j=>`${f(w[2][j],2)}·(${f(v[j][0])})`).join(' + ');
 const mixTerms1=range(4).filter(j=>w[2][j]>1e-4).map(j=>`${f(w[2][j],2)}·(${f(v[j][1])})`).join(' + ');
 const DIMS=`T=4 · d_in=4 · d_out=4 · H=2 · d_head=2`;
 return[
 /* 1. Input X */
 st('Four tokens, each a vector of 4 numbers (`d_in = 4`). One row per token. Throughout this lesson, **blue is positive** and **orange is negative**.',['b, num_tokens, _ = x.shape'],S=>{
  S.mat('X',206,96,x,{cw:48,ch:32,g:3,n:1,max:1.5,rl:WORDS,cl:['d0','d1','d2','d3'],rt:'Tokens ↓',ct:'d_in = 4 →',title:'Input X',shape:'(T=4, d_in=4)',shapeAlign:'middle'});
  S.text('dh',456,102,'Layer dimensions',{b:1,fs:13});
  [['T = 4 tokens',128],['d_in = 4  →  d_out = 4',156],['H = 2 heads',184],['d_head = d_out / H = 2',212]].forEach(([t,y],i)=>S.pill('dp'+i,456,y,t,{w:220}));
  sLeg(S,206,332)},false,{title:'Input X',eq:'X ∈ ℝ^(T × d_in)',dims:DIMS}),

 /* 2. Project Q, K, V with X @ W_Q shown explicitly */
 st(`Three learned matrices (\`W_Q, W_K, W_V\`, each \`4×4\`) project every row of \`X\` independently. For row \`sat\`, col 0: \`x_sat · W_Q[:, 0] = ${f(Q[2][0])}\`. Nothing crosses between tokens yet.`,['queries, keys, values = self.W_query(x)'],S=>{
  S.mat('X',56,42,x,{cw:34,ch:22,g:2,n:1,max:1.5,rl:WORDS,title:'X',ty:26,shape:'(4×4)',s:(_,i)=>i===2?TODO:undefined,fs:11});
  S.text('mul',209,86,'@',{a:'middle',b:1,fs:15});
  S.mat('Wq',226,42,Wq,{cw:34,ch:22,g:2,n:1,max:1.5,title:'W_Q (learned)',ty:26,shape:'(4×4)',s:(_,i,j)=>j===0?TODO:undefined,fs:11});
  S.text('eqs',380,86,'=',{a:'middle',b:1,fs:15});
  S.box('wk',398,42,338,94,{t:`Worked entry Q[sat, 0] = x_sat · W_Q[:, 0]\n${qSat0Terms}\n= ${f(Q[2][0],2)}   (same rule for W_K → K and W_V → V)`,mono:1,fs:11.5,f:'var(--surface2)',s:TODO,sw:1.5,r:6});
  [['Q',Q,'Q = X W_Q',56],['K',K,'K = X W_K',292],['V',V,'V = X W_V',528]].forEach(([id,A,t,x0],m)=>S.mat(id,x0,206,A,{cw:40,ch:24,g:2,n:1,max:2.4,rl:m?undefined:WORDS,title:t,ty:192,shape:'(4×4)',s:(_,i,j)=>m===0&&i===2&&j===0?TODO:undefined,fs:11.5}));
  sLeg(S,56,358,[[mix(2,20),'worked row/col',{s:TODO}]])},false,{title:'Project Q, K, V',eq:'Q = X W_Q,   K = X W_K,   V = X W_V',dims:'(4×4) @ (4×4) → (4×4) each'}),

 /* 3. Split heads */
 st(`Split the 4 columns into **H = 2** heads of **d_head = 2** columns (\`view\` + \`transpose\`, zero arithmetic). We follow **Head ${head}**; the dimmed head runs the same math in parallel on its own subspace.`,['queries = queries.view(','keys = keys.view(','values = values.view('],S=>{
  [['Q',Q,'Queries Q',56],['K',K,'Keys K',290],['V',V,'Values V',524]].forEach(([id,A,t,x0],m)=>{
   S.text(id+'_t',x0,76,t,{b:1,fs:13.5});
   S.pill(id+'_h1',x0+6,92,'H1 (4×2)',{w:78,h:20,fs:11,f:h===0?mix(1,28):'var(--surface2)',s:h===0?ACT:'var(--line)'});
   S.pill(id+'_h2',x0+104,92,'H2 (4×2)',{w:78,h:20,fs:11,f:h===1?mix(1,28):'var(--surface2)',s:h===1?ACT:'var(--line)'});
   S.mat(id,0,0,A,{cw:40,ch:28,g:3,n:1,max:2.4,pos:(i,j)=>[x0+j*43+(j>1?14:0),124+i*31],o:(_,i,j)=>(j>>1)===h?1:0.25,rl:m?undefined:WORDS,s:(_,i,j)=>(j>>1)===h?undefined:undefined});
   S.text(id+'_sh',x0+92,262,'(H=2, T=4, d_head=2)',{a:'middle',mono:1,fs:11.5,c:INK2})});
  sLeg(S,56,336,[[mix(1,28),`Head ${head} active`,{s:ACT}]])},false,{title:'Split heads',eq:'(b, T, d_out) → view(b, T, H, d_head) → transpose(1, 2)',dims:`(4, 4) → (2, 4, 2) · following Head ${head}`}),

 /* 4. Raw dot-product scores */
 st(`Multiply \`Q_${head}\` with \`K_${head}ᵀ\`. Row \`sat\`, column \`cat\` is one dot product: \`${f(q[2][0])}·${f(k[1][0])} + ${f(q[2][1])}·${f(k[1][1])} = ${f(sc[2][1],2)}\`. High scores mean query \`sat\` aligns with key \`cat\`.`,['attn_scores = queries @ keys.transpose(2, 3)'],S=>{
  drawQK(S,1,i=>i===2,i=>i===1);
  drawA(S,sc,`Scores S_${head}`,'(4×4)',z=>f(z),(i,j)=>i===2&&j===1,3.2);
  S.box('wk',412,146,326,118,{t:`Worked cell: S[sat, cat]\n= q_sat · k_cat\n= (${f(q[2][0])})(${f(k[1][0])}) + (${f(q[2][1])})(${f(k[1][1])})\n= ${f(q[2][0]*k[1][0],2)} + ${f(q[2][1]*k[1][1],2)} = ${f(sc[2][1],2)}`,mono:1,fs:12,f:'var(--surface2)',s:TODO,sw:1.5,r:6});
  sLeg(S,56,346,[[mix(2,20),'worked pair',{s:TODO}]])},false,{title:'Raw scores',eq:`S_${head} = Q_${head} K_${head}ᵀ`,dims:`Head ${head} · (4×2) @ (2×4) → (4×4)`}),

 /* 5. Causal mask */
 st(mask==='on'?'A causal language model must not see the future. Every cell with `j > i` (above the diagonal) is filled with **−∞** before softmax so its probability becomes `exp(−∞) = 0`.':'The causal mask is **OFF**! Every token reads future tokens (red cells). In training, `sat` can simply copy `down` instead of learning language.',['attn_scores = attn_scores.masked_fill(mask, -torch.inf)'],S=>{
  drawQK(S,0.75);
  drawA(S,ms,mask==='on'?'Masked scores':'Unmasked scores (LEAK!)',mask==='on'?'(4×4) · j>i → −∞':'(4×4) · mask OFF',inf,mask==='on'?(i,j)=>j>i:null,3.2,mask==='off'?(i,j)=>j>i:null);
  S.box('wk',412,146,326,118,{t:mask==='on'?'Causal mask M (upper triangle j > i)\nmask = self.mask[:T, :T].bool()\nTrue = block  →  masked_fill(-inf)\nRow i only attends to keys j ≤ i':'WARNING: Causal mask is OFF!\nUpper-triangle cells (j > i) stay live.\nToken "sat" (t=2) sees "down" (t=3)\nand cheats on next-token prediction.',mono:1,fs:11.5,f:mask==='on'?'var(--surface2)':mix(8,18),s:mask==='on'?TODO:BAD,sw:1.5,r:6});
  sLeg(S,56,346,[['var(--surface2)',mask==='on'?'−∞ (blocked)':'future leak',{s:mask==='on'?TODO:BAD}]])},false,{title:'Causal mask',eq:mask==='on'?'S_masked = S_h.masked_fill(mask, −∞)   (j > i blocked)':'S_masked = S_h   (NO MASK — future tokens leak!)',dims:`Head ${head} · mask (4×4) · True = block`,q:{prompt:'Why mask with `−∞` before softmax instead of setting future scores to `0`?',options:['`exp(0) = 1`, so future tokens would still receive positive weight','`0` causes division by zero in softmax'],answer:0,why:'Only `exp(−∞) = 0` guarantees exact zero probability mass on future positions.'}}),

 /* 6. Scale ÷ √d_head (split from Softmax!) */
 st(`Divide every score by **√d_head = √2 ≈ 1.414**. Because a dot product sums \`d_head\` terms, \`Var(q·k) = d_head\`. Dividing by \`√d_head\` brings variance back to 1 so softmax stays in its active gradient region.`,['torch.softmax(attn_scores / self.head_dim**0.5'],S=>{
  drawQK(S,0.5);
  drawA(S,scaled,'Scaled scores (÷ √2)','(4×4) · ÷ 1.414',inf,i=>i===2,2.4);
  S.box('wk',412,136,326,140,{t:`Scale by 1 / √d_head = 1 / √2 ≈ 0.707\nVar(q · k) = d_head  ⇒  Var(S / √d_h) = 1\n\nRow "sat" before:\n  [${range(4).map(j=>inf(ms[2][j])).join(', ')}]\nRow "sat" ÷ √2:\n  [${range(4).map(j=>inf(scaled[2][j])).join(', ')}]`,mono:1,fs:11.5,f:'var(--surface2)',s:ACT,sw:1.5,r:6});
  sLeg(S,56,346)},false,{title:'Scale ÷ √2',eq:'S_scaled = S_masked / √d_head = S_masked / √2',dims:`d_head = 2 · √d_head ≈ 1.414`}),

 /* 7. Row-wise Softmax with 1 worked row */
 st(`Apply **softmax** along each row so every row is a probability distribution summing to 1.00. For row \`sat\`, \`Z = Σ exp(s) = ${f(Zsat,2)}\`, giving weights \`[${w[2].map(z=>f(z,2)).join(', ')}]\`.`,['torch.softmax(attn_scores / self.head_dim**0.5'],S=>{
  drawQK(S,0.38);
  drawA(S,w,'Attention weights W_h','(4×4) · each row Σ = 1',z=>f(z,2),i=>i===2,1);
  S.box('wk',412,130,326,154,{t:`Worked row: "sat" (i = 2)\nexp(s): [${expsSat.map(v=>f(v,2)).join(', ')}]\nZ = Σ exp(s) = ${f(Zsat,2)}\n\nDivide each by Z:\n  the:  ${f(expsSat[0],2)} / ${f(Zsat,2)} = ${f(w[2][0],2)}\n  cat:  ${f(expsSat[1],2)} / ${f(Zsat,2)} = ${f(w[2][1],2)}\n  sat:  ${f(expsSat[2],2)} / ${f(Zsat,2)} = ${f(w[2][2],2)}\n  down: ${f(expsSat[3],2)} / ${f(Zsat,2)} = ${f(w[2][3],2)}  (Σ = 1.00)`,mono:1,fs:11.5,f:'var(--surface2)',s:TODO,sw:1.5,r:6});
  S.legend('lg',56,346,[[mix(1,50),'higher weight (0 → 1)'],['var(--surface2)','0.00 (masked)']],{itemW:170})},false,{title:'Softmax',eq:'W_h[i, j] = exp(S_scaled[i, j]) / Σ_k exp(S_scaled[i, k])',dims:`Weights (4×4) · row sum = 1.00`}),

 /* 8. Mix Values: Q/Kᵀ faded, token labels on V, worked weighted sum */
 st(`Multiply weights by values: \`Context_${head} = W_${head} @ V_${head}\`. This is the **only** place information moves between tokens. Row \`sat\` blends the value rows using its weights.`,['context = (attn_weights @ values)'],S=>{
  drawQK(S,0.16);
  S.mat('A',192,152,w,{cw:40,ch:28,g:3,n:1,max:1,t:z=>f(z,2),s:(_,i)=>i===2?TODO:undefined,title:'Weights W_h',ty:138,shape:'(4×4)'});
  S.text('m1',376,208,'@',{a:'middle',b:1,fs:16});
  S.mat('V',0,0,V,{cw:42,ch:28,g:3,n:1,max:2.4,pos:(i,j)=>(j>>1)===h?[436+(j-2*h)*45,152+i*31]:[436,152+i*31],o:(_,i,j)=>(j>>1)===h?1:0,rl:WORDS});
  S.text('Vt',436,138,`Values V_${head}`,{b:1,fs:13});S.text('Vsh',436,288,'(4×2)',{mono:1,fs:11.5,c:INK2});
  S.text('m2',544,208,'=',{a:'middle',b:1,fs:16});
  S.mat('C',566,152,c,{cw:44,ch:28,g:3,n:1,max:2.0,s:(_,i)=>i===2?TODO:undefined,title:`Context_${head}`,ty:138,shape:'(4×2)'});
  S.box('wk',44,316,672,54,{t:`Worked weighted sum for "sat" (row 2):\n  col 0: ${mixTerms0} = ${f(c[2][0],2)}\n  col 1: ${mixTerms1} = ${f(c[2][1],2)}`,mono:1,fs:11.5,f:'var(--surface2)',s:TODO,sw:1.5,r:6})},false,{title:'Mix values',eq:`Context_${head} = W_${head} V_${head}`,dims:`(4×4) @ (4×2) → (4×2) · Head ${head}`}),

 /* 9. Concat + W_O -> Output */
 st('Concatenate both heads back to `(4×4)` and multiply by the learned output projection **`W_O (4×4)`** so heads can mix information across subspaces. The output matches `X`’s exact shape.',['.transpose(1, 2).reshape(b, num_tokens, self.d_out)','return self.out_proj(context)'],S=>{
  const L=h?other:c,R=h?c:other;
  S.box('cbox',46,94,186,162,{f:'none',s:'var(--line)',dash:1,r:6});
  S.mat(h?'D':'C',54,116,L,{cw:40,ch:28,g:3,n:1,max:2.0,rl:WORDS});
  S.mat(h?'C':'D',142,116,R,{cw:40,ch:28,g:3,n:1,max:2.0});
  S.text('h1',74,104,'H1 (4×2)',{b:1,fs:12,c:h===0?ACT:INK2});S.text('h2',162,104,'H2 (4×2)',{b:1,fs:12,c:h===1?ACT:INK2});
  S.text('csh',139,270,'Concat (4×4)',{a:'middle',mono:1,fs:11.5,c:INK2});
  S.text('m1',248,176,'@',{a:'middle',b:1,fs:16});
  S.mat('Wo',266,116,Wo,{cw:40,ch:28,g:3,n:1,max:1.5,title:'W_O (out_proj)',ty:102,shape:'(4×4)',shapeAlign:'middle'});
  S.text('m2',454,176,'=',{a:'middle',b:1,fs:16});
  S.mat('X',474,116,outM,{cw:44,ch:28,g:3,n:1,max:2.4,title:'Output',ty:102,shape:'(T=4, d_out=4)',shapeAlign:'middle'});
  S.text('note',46,312,'W_O mixes features across Head 1 and Head 2; output shape (4×4) feeds straight into the residual sum.',{fs:12.5,c:INK2});
  sLeg(S,46,348)},false,{title:'Concat & W_O',eq:'Output = Concat(Head_1, Head_2) W_O',dims:'(4×4) @ (4×4) → (T=4, d_out=4)'})]}});

/* ---------- a3 ---------- */
X('a3_recipe',{idea:'Three small functions that every training script needs: a learning-rate schedule, a limit on the size of a step, and weight decay that skips the parameters it would hurt.',
params:[{id:'warm',label:'Warmup, share of the run',kind:'toggle',options:[0.05,0.1,0.3],default:0.1},{id:'max',label:'max_norm',kind:'toggle',options:[0.5,1,5],default:1}],
build({warm,max}){const initLR=0.05,minLR=0.10;
 const lr=p=>p<warm?initLR+(1-initLR)*(p/warm):minLR+(1-minLR)*0.5*(1+Math.cos(Math.PI*(p-warm)/(1-warm)));
 const wrong=p=>p<warm?initLR+(1-initLR)*(p/warm):minLR+(1-minLR)*0.5*(1+Math.cos(Math.PI*p));
 const pts=(m,fn,a,b)=>range(81).map(i=>{const p=a+(b-a)*i/80;return m(p,fn(p))});
 const ax=S=>{const m=S.axes('ax',92,68,576,222,[0,1],[0,1.08],{title:'Learning rate schedule',xl:'step / total_steps',yl:'LR (× peak)',yt:[[0,'0'],[minLR,'min (0.1)'],[0.55,'mid'],[1,'peak (1.0)']],xt:[[0,'0'],[warm,'T_w'],[0.5,'0.5 T'],[1,'T']]});
  const wx=m(warm,0)[0],my=m(0,minLR)[1];
  S.line('wv',wx,68,wx,290,{c:TODO,dash:1,w:1.5});
  S.line('ml',92,my,668,my,{c:'var(--line)',dash:1,w:1});
  return m};
 const g=[[1.2,-.9],[2.4,.6],[-.3,.4]],n=Math.sqrt(sum(g.flat().map(v=>v*v))),sc=Math.min(1,max/n),names=['W_query','W_key','bias'];
 const per=g.map(r=>{const m=Math.hypot(...r);return r.map(v=>v*Math.min(1,max/m))});
 const clippedAny=g.some(r=>Math.hypot(...r)>max);
 const nOrig=[Math.hypot(...g[1]),Math.hypot(...g[2])],angOrig=Math.atan2(nOrig[1],nOrig[0])*180/Math.PI;
 const drawGrad=(S,A,title,vecCol,badAng=false)=>{
  S.text('t',44,36,title,{b:1,fs:14});
  A.forEach((r,i)=>S.bars('g'+i,66+i*126,184,r,{max:2.6,h:84,w:34,g:10,title:names[i],ty:66,yt:i===0?[[-2,'−2'],[0,'0'],[2,'+2']]:undefined}));
  const vm=S.axes('va',488,78,224,196,[0,2.75],[0,2.75],{title:'2-D direction: (‖W_key‖, ‖bias‖)',ty:48,xl:'‖W_key‖',yl:'‖bias‖',xt:[[0,'0'],[1,'1'],[2,'2']],yt:[[0,'0'],[1,'1'],[2,'2']]});
  const rad=Math.min(max,2.65);
  const cPts=range(33).map(k=>{const a=k/32*Math.PI/2;return vm(rad*Math.cos(a),rad*Math.sin(a))});
  S.curve('circ',cPts,{c:TODO,w:1.8,dash:1});
  const o0=vm(0,0),oEnd=vm(nOrig[0],nOrig[1]);
  S.line('ray',o0[0],o0[1],oEnd[0],oEnd[1],{c:'var(--line)',w:2,dash:1});
  const cur=[Math.hypot(...A[1]),Math.hypot(...A[2])],cEnd=vm(cur[0],cur[1]);
  S.line('vec',o0[0],o0[1],cEnd[0],cEnd[1],{c:vecCol,w:3.2,arr:1});
  const angCur=Math.atan2(cur[1],cur[0])*180/Math.PI,dAng=angCur-angOrig;
  S.text('vl',500,106,max<=2.65?`clip radius = ${max}`:`radius ${max} (outside view)`,{fs:11.5,c:TODO});
  S.text('va_ang',488,334,badAng&&Math.abs(dAng)>0.5?`angle bent: ${f(angOrig,1)}° → ${f(angCur,1)}° (+${f(dAng,1)}°!)`:`angle: ${f(angCur,1)}° (unchanged)`,{b:1,fs:12.5,c:badAng&&Math.abs(dAng)>0.5?BAD:GOOD})};
 const P=[['tok_emb.weight','(50257, 768)','2-D',1],['att.W_query.weight','(768, 768)','2-D',1],['ff.fc1.weight','(3072, 768)','2-D',1],['norm1.scale','(768,)','1-D',0],['out_proj.bias','(768,)','1-D',0],['final_norm.scale','(768,)','1-D',0]];
 return[
 st(`**Warmup.** Random initial weights produce noisy gradients. The rate ramps linearly from \`initial_lr = 0.05\` up to \`peak_lr = 1.0\` at \`warmup_steps = ${warm}T\`.`,[['if step < warmup_steps','return initial_lr']],S=>{const m=ax(S);S.curve('w',pts(m,lr,0,warm),{c:'var(--s2)',w:3.5});const s0=m(0,initLR),e=m(warm,1);S.dot('d0',s0[0],s0[1],5,{f:'var(--s2)'});S.dot('d',e[0],e[1],7,{f:'var(--s2)'});S.text('dl',e[0]+12,e[1],'peak at warmup_steps',{fs:12.5,b:1});S.text('s0l',s0[0]+10,s0[1]-12,'initial_lr = 0.05',{fs:11.5,c:INK2})},false,{title:'Warmup',eq:'η(t) = η_0 + (η_peak − η_0) · (t / T_w)',dims:`T_w = ${warm}T · η_0 = 0.05 · η_peak = 1.0`}),

 st('**Cosine decay.** After `warmup_steps`, `progress = (step − T_w) / (T − T_w)` runs smoothly from `0` to `1`, carrying the rate along half a cosine wave down to `min_lr = 0.10`.',['progress = (step - warmup_steps)','0.5 * (1 + math.cos('],S=>{const m=ax(S);S.curve('w',pts(m,lr,0,warm),{c:'var(--s2)',w:3.5});S.curve('c',pts(m,lr,warm,1),{c:'var(--s1)',w:3.5});const e=m(1,minLR);S.dot('d',e[0],e[1],7,{f:'var(--s1)'});S.box('pf',374,90,280,44,{t:'progress = (step − T_w) / (T − T_w)\nprogress: 0 at T_w  →  1 at T',mono:1,fs:11.5,f:'var(--surface2)',s:ACT,sw:1,r:6});S.legend('lg',92,344,[['var(--s2)','warmup',{line:1}],['var(--s1)','cosine decay',{line:1}]],{itemW:130})},false,{title:'Cosine decay',eq:'η(t) = η_min + (η_peak − η_min) · ½(1 + cos(π · progress))',dims:`progress = (t − T_w)/(T − T_w) · η_min = 0.10`}),

 st(`**The classic mistake.** Measuring \`progress = step / total_steps\` from 0 means the cosine has already dropped **${f(100*(1-wrong(warm+1e-9))/(1-minLR),0)}%** by the end of warmup—leaving a cliff at \`T_w\`. Try \`warmup = 0.3\`.`,['progress = (step - warmup_steps)'],S=>{const m=ax(S);S.curve('w',pts(m,lr,0,warm),{c:'var(--s2)',w:3.5});S.curve('c',pts(m,lr,warm,1),{c:'var(--s1)',w:3.5});S.curve('x',[m(warm,1),...pts(m,wrong,warm+1e-6,1)],{c:BAD,dash:1,w:2.5});const e=m(warm,wrong(warm+1e-9));S.dot('d',e[0],e[1],6,{f:BAD});S.text('cl',e[0]+14,e[1]+6,`cliff! (${f(wrong(warm+1e-9),2)} instead of 1.00)`,{fs:12,b:1,c:BAD});S.legend('lg',92,344,[['var(--s1)','correct: (t − T_w)/(T − T_w)',{line:1}],[BAD,'bug: t / T',{dash:1}]],{itemW:210})},false,{title:'Warmup cliff',eq:'bug: p = t / T   vs   fix: p = (t − T_w) / (T − T_w)',dims:`drop at T_w = ${warm}T: 1.00 → ${f(wrong(warm+1e-9),2)}`}),

 st(`**Global L2 norm.** Concatenate all parameter gradients conceptually into one vector: \`‖g‖₂ = √(Σ g²) = ${f(n,2)}\`. The right plot tracks the direction between \`W_key\` and \`bias\`.`,['total = torch.sqrt('],S=>{drawGrad(S,g,'Raw gradients (before clipping)','var(--s1)');S.text('n',44,322,`global ‖g‖₂ = ${f(n,2)}   ·   max_norm = ${max}`,{b:1,fs:13})},false,{title:'Global norm',eq:'‖g‖₂ = √( Σ_p Σ_i g_{p,i}² )',dims:`‖g‖₂ = ${f(n,2)} · max_norm = ${max}`}),

 st(n>max?`**Global clipping.** Because \`${f(n,2)} > ${max}\`, every tensor multiplies by the **same** scalar \`${f(sc,2)}\`. The arrow slides inward along the exact same ray—shorter step, identical direction.`:`Because \`${f(n,2)} ≤ ${max}\`, \`scale ≥ 1\` so gradients are untouched. Lower \`max_norm\` to \`1\` or \`0.5\` to see clipping trigger.`,['scale = max_norm / (total + 1e-6)','g.mul_(scale)'],S=>{drawGrad(S,g.map(r=>r.map(v=>v*sc)),n>max?`Global clip (every tensor × ${f(sc,2)})`:'No clip needed (‖g‖₂ ≤ max_norm)','var(--s1)');S.text('n',44,322,`new ‖g‖₂ = ${f(Math.min(n,max),2)}   ·   scale = ${f(sc,2)}`,{b:1,fs:13,c:GOOD})},false,{title:'Global clip',eq:'scale = min(1, max_norm / (‖g‖₂ + 1e-6));   g ← scale · g',dims:`scale = ${f(sc,2)} · new ‖g‖₂ = ${f(Math.min(n,max),2)}`}),

 st(clippedAny?`**Per-tensor clipping (wrong).** Clamping each tensor individually shrinks \`W_key\` while leaving \`bias\` untouched, bending the gradient direction by **+${f(Math.atan2(Math.hypot(...per[2]),Math.hypot(...per[1]))*180/Math.PI-angOrig,1)}°**!`:`**No per-tensor clipping at max_norm = ${max}.** Every tensor already has norm ≤ ${max}, so per-tensor and global clipping happen to agree. Set \`max_norm = 1\` or \`0.5\` to see per-tensor clipping bend the update direction!`,['scale = max_norm / (total + 1e-6)'],S=>{drawGrad(S,per,clippedAny?'Clipped one by one (WRONG — bends direction!)':`Per-tensor clip (inactive at max_norm = ${max})`,clippedAny?BAD:'var(--s1)',clippedAny);S.text('n',44,322,clippedAny?`W_key / bias ratio: ${f(nOrig[0]/nOrig[1],1)}× before → ${f(Math.hypot(...per[1])/Math.hypot(...per[2]),1)}× after!`:`All tensor norms ≤ ${max} — lower max_norm to trigger clipping`,{b:1,fs:13,c:clippedAny?BAD:INK2})},false,{title:'Per-tensor bug',eq:clippedAny?'wrong: g_p ← g_p · min(1, max_norm / ‖g_p‖₂)':'no tensor exceeds max_norm = 5 (try max_norm = 1)',dims:`‖W_key‖=${f(nOrig[0],2)} · ‖bias‖=${f(nOrig[1],2)} · max_norm=${max}`}),

 st('**Weight decay.** All trainable parameters start in one list—a mix of 2-D weight matrices (thousands of entries) and 1-D norm scales / biases.',['def param_groups'],S=>{S.text('t',180,42,'All model parameters (before grouping)',{b:1,fs:14});P.forEach((p,i)=>S.box('p'+i,180,64+i*46,400,36,{t:`${p[0]}   ${p[1]}   [${p[2]}]`,mono:1,fs:12.5,f:'var(--surface2)',s:'var(--line)',sw:1}))},false,{title:'Parameters',eq:'θ ← (1 − η λ) θ − η · update(g)',dims:'6 parameter tensors · 2-D matrices vs 1-D vectors'}),

 st('Split by `p.dim() >= 2`. Decaying 2-D matrices regularizes weights toward 0, while skipping 1-D biases and norm scales keeps `norm.scale` near `1.0` instead of shrinking every layer.',['p.dim() >= 2','p.dim() < 2','return [{"params": decay'],S=>{S.text('t',46,42,'weight_decay = 0.05  (p.dim() >= 2)',{b:1,fs:13.5,c:ACT});S.text('t2',398,42,'weight_decay = 0.0  (p.dim() < 2)',{b:1,fs:13.5,c:GOOD});let a=0,b=0;
  P.forEach((p,i)=>S.box('p'+i,p[3]?46:398,64+(p[3]?a++:b++)*44,316,34,{t:`${p[0]}  ${p[1]}`,mono:1,fs:12,f:mix(p[3]?1:3,34),s:p[3]?ACT:GOOD,sw:1.5}));
  S.text('dt',46,226,'Why skip norm1.scale? Weight decay pulls γ toward 0 instead of 1:',{b:1,fs:12.5});
  S.text('dl1',190,262,'no decay (γ = 1.00)',{a:'end',fs:12,c:GOOD});S.box('db1',200,250,240,22,{f:mix(3,55),t:'1.00',mono:1,fs:12});
  S.text('dl2',190,296,'if decayed (γ → 0.90)',{a:'end',fs:12,c:BAD});S.box('db2',200,284,216,22,{f:mix(8,48),t:'0.90 (shrinks layer!)',mono:1,fs:12});
  S.line('dg',440,246,440,312,{c:'var(--line)',dash:1})},false,{title:'Decay groups',eq:'decay: p.dim() >= 2   |   no_decay: p.dim() < 2',dims:'3 matrices (λ=0.05) · 3 vectors (λ=0.0)',q:{prompt:'Which of these tensors should skip weight decay?',options:['`W_query.weight` (2-D)','`norm1.scale` and biases (1-D)','All attention weights'],answer:1,why:'Norm gains belong near 1, not 0; decaying 1-D gains and biases shrinks layer outputs unnecessarily.'}})]}});

/* ---------- a4 ---------- */
X('a4_incident',{idea:'Gradient accumulation builds one large batch from several small ones. Three small slips in that loop cost a whole run, and no error is raised.',
params:[{id:'acc',label:'Micro-batches per update',kind:'toggle',options:[2,4,8],default:4}],
build({acc}){const lr=p=>p>=1?.02:p<.05?p/.05:.02+.98*.5*(1+Math.cos(Math.PI*(p-.05)/.95)),pts=(m,fn)=>range(201).map(i=>m(i/200,fn(i/200)));
 const ax=S=>S.axes('ax',90,74,570,214,[0,1],[0,1.08],{title:'Learning rate over the run',xl:'optimizer updates (% of run)',yl:'LR (× peak)',yt:[[0,'0'],[0.02,'0.02'],[0.5,'0.5'],[1,'1.0']],xt:[[0,'0%'],[0.25,'25%'],[0.5,'50%'],[0.75,'75%'],[1,'100%']]});
 const r=rng(5),g=range(acc).map(()=>.7+r()*.6),mean=sum(g)/acc,totG=sum(g),yMax=Math.max(2,Math.ceil(totG+0.5));
 const yTicks=yMax<=3?[[0,'0'],[1,'1.0'],[2,'2.0'],[3,'3.0']]:yMax<=6?[[0,'0'],[1,'1.0'],[2,'2.0'],[4,'4.0'],[yMax,f(yMax,0)]]:[[0,'0'],[1,'1.0'],[3,'3.0'],[6,'6.0'],[yMax,f(yMax,0)]];
 const bw=Math.min(48,260/acc-6),yClip=274-(1.0/yMax)*184;
 const mb=S=>{S.text('t',64,40,`Micro-batch gradient norms (${acc} micro-batches)`,{b:1,fs:13.5});
  S.bars('g',78,274,g,{w:bw,g:6,h:184,max:yMax,val:acc<8?1:0,yt:yTicks,l:range(acc).map(i=>'m'+(i+1))});
  S.line('clL',72,yClip,78+acc*(bw+6),yClip,{dash:1,c:TODO,w:1.5})};
 const tl=(S,fix)=>{S.text('t',56,48,fix?'Fixed: evaluate() restores model.train()':'Broken: evaluate() leaves model in eval mode',{b:1,fs:14});
  range(4).forEach(i=>{const x=56+i*168,on=fix||i===0;
   S.box('tr'+i,x,94,112,64,{t:on?'train\n(dropout on)':'train\n(no dropout)',fs:12.5,f:on?mix(1,38):mix(8,40),s:on?ACT:BAD,sw:1.5});
   if(i<3)S.box('ev'+i,x+116,94,46,64,{t:'eval',fs:12.5,f:'var(--surface2)',s:'var(--line)',sw:1});
   S.text('m'+i,x+56,180,on?'training = True':'training = False',{a:'middle',fs:11.5,mono:1,c:on?GOOD:BAD})});
  S.legend('lg',56,246,[[mix(1,38),'dropout active (train)',{s:ACT}],[mix(8,40),'dropout stuck off (bug)',{s:BAD}],['var(--surface2)','eval() pass',{s:'var(--line)'}]],{itemW:215})};
 return[
 st('The intended schedule: short warmup, then cosine decay across **100% of optimizer updates**.',['progress = min(1.0,'],S=>{const m=ax(S);S.curve('ok',pts(m,lr),{w:3.5});S.box('cnt',448,54,250,48,{t:'At 25% of run:\nupdate = 25 / 100   →   LR = 0.87×',mono:1,fs:11.5,f:'var(--surface2)',s:ACT,sw:1.5,r:6});S.legend('lg',90,348,[['var(--s1)','intended LR(update)',{line:1}]],{itemW:180})},false,{title:'Intended LR',eq:'lr = lr_at(update, updates, peak_lr, warmup)',dims:`K = ${acc} micro-batches / update`}),

 st(`**Bug 1.** The broken loop increments \`step\` inside the micro-batch loop. With \`K = ${acc}\`, the schedule finishes **${acc}× too fast** and sits at the 0.02 floor after ${f(100/acc,0)}% of training.`,['lr_at(step, updates','step += 1'],S=>{const m=ax(S);S.curve('ok',pts(m,lr),{w:2,o:.35});S.curve('bad',pts(m,p=>lr(p*acc)),{c:BAD,w:3.5});const e=m(1/acc,.02);S.line('v',e[0],74,e[0],288,{dash:1,c:BAD,w:1.8});S.text('l',Math.min(e[0]+10,500),262,`floor at ${f(100/acc,0)}%!`,{b:1,c:BAD,fs:12.5});
  S.box('cnt',428,54,274,48,{t:`At 25% of run: update = 25 / 100\ninner step = 25 × ${acc} = ${25*acc}  (${acc}× too fast!)`,mono:1,fs:11.5,f:mix(8,18),s:BAD,sw:1.5,r:6});
  S.legend('lg',90,348,[['var(--s1)','intended',{line:1}],[BAD,`broken: lr_at(step) (${acc}× fast)`,{line:1}]],{itemW:210})},true,{title:'Bug 1: LR step',eq:`bug: step += 1 per micro-batch  ⇒  step = ${acc} · update`,dims:`K = ${acc} · floor hit at ${f(100/acc,0)}% of run`}),

 st('**Fix 1.** Set the learning rate once per outer `update` from `update` itself. Changing `accum` no longer distorts the schedule.',['lr_at(update, updates'],S=>{const m=ax(S);S.curve('ok',pts(m,lr),{w:3.5});S.curve('bad',pts(m,lr),{c:GOOD,w:3.5});
  S.box('cnt',448,54,250,48,{t:`At 25% of run: update = 25 / 100\nLR reads update = 25 (independent of K=${acc})`,mono:1,fs:11.5,f:mix(3,20),s:GOOD,sw:1.5,r:6});
  S.legend('lg',90,348,[[GOOD,'fixed: lr_at(update, updates)',{line:1}]],{itemW:220})},false,{title:'Fix 1: LR',eq:'lr = lr_at(update, updates, peak_lr, warmup)',dims:`K = ${acc} · schedule invariant to K`}),

 st(`**Bug 2.** Each \`loss.backward()\` **adds** into \`.grad\`. Both charts below share the **exact same y-scale**: summing ${acc} micro-batches builds a gradient **${acc}× too tall** (${f(totG,1)} vs mean ${f(mean,2)}), slamming into the \`1.0\` clip threshold.`,['loss = loss_on(model, x, y)','loss.backward()'],S=>{mb(S);
  S.text('t2',468,40,'Result in .grad (same y-scale!)',{b:1,fs:13.5});
  S.bars('sum',490,274,[totG],{w:78,g:18,h:184,max:yMax,f:()=>'var(--s8)',yt:yTicks,l:['sum (bug)']});
  S.line('clR',484,yClip,700,yClip,{dash:1,c:TODO,w:1.8});S.text('clt',588,yClip-12,'clip_grad_norm_(1.0)',{fs:11.5,b:1,c:TODO});
  S.text('note',64,332,`Unscaled sum = ${f(totG,2)} (${f(totG/mean,1)}× true large-batch gradient ${f(mean,2)})`,{fs:12.5,c:BAD,b:1})},true,{title:'Bug 2: Grad sum',eq:`bug: g' = Σ_{k=1..${acc}} g_k ≈ ${acc} · g_full`,dims:`sum = ${f(totG,2)} · true mean = ${f(mean,2)} · clip = 1.0`}),

 st(`**Fix 2.** Divide each micro-batch loss by \`K = ${acc}\` before \`backward()\`, restoring the true mean gradient (${f(mean,2)}). AdamW hid Bug 2 because \`K\` cancels in \`m / √v\`, while clipping still saw \`‖K·g‖ = ${f(totG,1)}\`.`,['/ len(micro_batches)'],S=>{mb(S);
  S.text('t2',468,40,'Result in .grad (same y-scale!)',{b:1,fs:13.5});
  S.bars('sum',490,274,[totG,mean],{w:78,g:22,h:184,max:yMax,f:(_,i)=>i===0?'var(--s8)':'var(--s1)',o:(_,i)=>i===0?0.35:1,yt:yTicks,l:['sum (bug)','mean (fix)']});
  S.line('clR',484,yClip,672,yClip,{dash:1,c:TODO,w:1.8});S.text('clt',678,yClip,'clip 1.0',{fs:11.5,b:1,c:TODO});
  S.box('ad',64,312,642,54,{t:`AdamW hides Bug 2:  (K·m) / √(K²·v) = m / √v   (scale K = ${acc} cancels!)\nClipping exposes it: ‖K·g‖₂ = ${f(totG,2)} > 1.0   (clips almost every step!)`,mono:1,fs:11.5,f:'var(--surface2)',s:ACT,sw:1.5,r:6})},false,{title:'Fix 2: / K',eq:`∇L_full = (1/${acc}) Σ ∇L_k   |   AdamW: (K·m)/√(K²·v) = m/√v`,dims:`mean = ${f(mean,2)} · clip = 1.0`}),

 st('**Bug 3.** `evaluate()` calls `model.eval()` and never restores `model.train()`. After the very first validation check, dropout stays silently off for the rest of training.',['model.eval()','return sum(loss_on(model'],S=>tl(S,false),true,{title:'Bug 3: Eval mode',eq:'evaluate() sets model.eval()  ⇒  dropout disabled forever',dims:'train → eval → train(no dropout!)'}),

 st('**Fix 3.** Add one line—`model.train()`—before `evaluate()` returns. All three bugs look innocent in code review; only an equivalence test against a single large batch catches them.',[{after:'def evaluate',text:'model.train()'}],S=>tl(S,true),false,{title:'Fix 3: train()',eq:'evaluate(): model.eval() → measure → model.train()',dims:'all 3 bugs verified against single large batch',q:{prompt:'Why did AdamW mostly hide Bug 2 (forgetting to divide the loss by `accum`)?',options:['AdamW normalises updates by gradient RMS, so a constant scale cancels out—except at grad clipping','PyTorch divides accumulated gradients automatically'],answer:0,why:'AdamW divides `m` by `sqrt(v)`, cancelling a constant factor, while gradient clipping still sees the `accum×` larger norm.'}})]}});

/* ---------- b1 ---------- */
X('b1_rope',{idea:'RoPE stores position as rotation. Each pair of numbers in a query or key is an arrow, and the arrow turns a little further with every position.',
params:[{id:'shift',label:'Move both tokens by',kind:'range',options:[0,1,2,5,10,20,40],default:5}],
build({shift}){const D=4,inv=range(D).map(i=>1/100**(i/D)),qv=[[.9,.5],[.7,-.6],[-.4,.9],[.8,.3]],kv=[[.6,.8],[.9,.2],[.2,.9],[.6,-.5]];
 const rot=(v,a)=>[v[0]*Math.cos(a)-v[1]*Math.sin(a),v[0]*Math.sin(a)+v[1]*Math.cos(a)];
 const R=(A,p)=>A.map((v,i)=>rot(v,p*inv[i])),score=(p,q)=>sum(R(qv,p).map((v,i)=>dot(v,R(kv,q)[i])));
 const ang=v=>Math.atan2(v[1],v[0]);
 const cx=i=>115+i*176,cy=182,rad=56;
 const clocks=(S,vs,arcs=null)=>range(D).forEach(i=>{
  S.box('c'+i,cx(i)-rad,cy-rad,2*rad,2*rad,{r:rad,f:'var(--surface2)',s:'var(--line)',sw:1.5});
  S.line('ch'+i,cx(i)-rad+4,cy,cx(i)+rad-4,cy,{c:'var(--rule)',w:1,dash:1});
  S.line('cv'+i,cx(i),cy-rad+4,cx(i),cy+rad-4,{c:'var(--rule)',w:1,dash:1});
  if(i===0){S.text('axh',cx(0)+rad-10,cy+11,'x_i',{a:'end',fs:10,c:INK2,mono:1});S.text('axv',cx(0)+14,cy-rad+11,'x_{i+4}',{fs:10,c:INK2,mono:1})}
  S.text('cl'+i,cx(i),cy+rad+16,`pair (${i}, ${i+D})`,{a:'middle',fs:12,c:INK2,mono:1});
  if(arcs){const[a1,a2,col,lbl]=arcs(i);if(Math.abs(a2-a1)>0.02){S.curve('ar'+i,arc(cx(i),cy,24,a1,a2,18),{c:col,w:2.2});if(lbl)S.text('al'+i,cx(i),cy+rad+34,lbl,{a:'middle',fs:11.5,c:col,b:1,mono:1})}}
  vs.forEach(([id,A,c])=>S.line(id+i,cx(i),cy,cx(i)+A[i][0]*rad*.92,cy-A[i][1]*rad*.92,{c,w:3,arr:1}))});
 const two=(S,p,q,t)=>{S.text('t',40,32,t,{b:1,fs:14});
  S.legend('lg',40,62,[['var(--s1)',`query (pos ${p})`,{line:1}],['var(--s2)',`key (pos ${q})`,{line:1}],[TODO,'Δα (angle gap)',{line:1}]],{itemW:168});
  const qp=R(qv,p),kq=R(kv,q);
  clocks(S,[['q',qp,'var(--s1)'],['k',kq,'var(--s2)']],i=>{const aq=ang(qp[i]),ak=ang(kq[i]),da=Math.atan2(Math.sin(ak-aq),Math.cos(ak-aq));return[aq,aq+da,TODO,`Δα=${f(Math.abs(da)*180/Math.PI,0)}°`]});
  range(D).forEach(i=>S.text('s'+i,cx(i),cy+rad+52,`q·k = ${f(dot(qp[i],kq[i]),2)}`,{a:'middle',b:1,fs:12,mono:1}));
  S.box('tot',40,318,680,40,{t:`total score = ${range(D).map(i=>f(dot(qp[i],kq[i]),2)).join(' + ').replace(/\+ −/g,'− ')} = ${f(score(p,q),2)}   (distance m − n = ${p-q})`,mono:1,fs:12.5,b:1,f:'var(--surface2)',s:ACT,sw:1.5,r:6})};
 const flat=qv.map(v=>v[0]).concat(qv.map(v=>v[1]));
 return[
 st('One head query of `d_head = 8` numbers. Half-split RoPE pairs entry `i` with `i + 4` (first half with second half). Same colour = same 2-D pair.',['x1, x2 = x[...'],S=>{S.text('t',40,40,'Query vector (half-split pairing)',{b:1,fs:14});
  S.text('h1',248,118,'first half  x1 = x[..., :4]',{a:'middle',fs:12,c:INK2,mono:1});S.text('h2',512,118,'second half  x2 = x[..., 4:]',{a:'middle',fs:12,c:INK2,mono:1});
  flat.forEach((v,i)=>{S.box('v'+i,116+i*66,138,58,40,{t:f(v),f:mix(i%4+1,45),mono:1,fs:13});S.text('i'+i,145+i*66,194,'d'+i,{a:'middle',fs:12,c:INK2,mono:1})});
  S.line('div',377,128,377,196,{c:'var(--line)',dash:1,w:1.5});
  S.text('n',116,238,'Pairs: (d0, d4), (d1, d5), (d2, d6), (d3, d7) — rotated independently as 2-D vectors',{fs:12.5,c:INK2})},false,{title:'Half-split',eq:'x1 = x[..., :d_h/2],   x2 = x[..., d_h/2:]',dims:'d_head = 8 · 4 orthogonal 2-D planes'}),

 st('Draw each pair `(x_i, x_{i+4})` as a 2-D arrow on its own clock face. A query of length 8 is four clock hands at position 0.',['x1, x2 = x[...'],S=>{S.text('t',40,36,'Query as four 2-D clock hands (position 0)',{b:1,fs:14});clocks(S,[['q',qv,'var(--s1)']])},false,{title:'Clock hands',eq:'pair i = (x_i, x_{i + d_h/2}) ∈ ℝ²',dims:'pos = 0 · 4 planes'}),

 st(`Each clock spins at its own inverse frequency \`θ_i = base^(-2i / d_h)\`. Fast clocks distinguish adjacent tokens; slow clocks distinguish distant paragraphs. (Shown with \`base = 100\` so every clock visibly moves; code uses \`10,000\`.)`,['inv_freq = 1.0 /','angles = positions[:, None]'],S=>{S.text('t',40,36,'Rotation speed per position',{b:1,fs:14});
  S.pill('fm',410,24,'θ_i = base^(−2i / d_h)   (base = 100)',{w:305,f:mix(1,16),s:ACT});
  clocks(S,[['q',qv,'var(--s1)']]);
  inv.forEach((v,i)=>{S.text('s'+i,cx(i),cy+rad+38,`θ_${i} = ${f(v,2)} rad`,{a:'middle',mono:1,fs:11.5,c:INK2});S.text('d'+i,cx(i),cy+rad+56,`${f(v*180/Math.PI,1)}° / pos`,{a:'middle',b:1,fs:12.5})})},false,{title:'Frequencies',eq:'θ_i = base^(−2i / d_h),   φ(m, i) = m · θ_i',dims:'base = 100 (code: 10,000) · d_head = 8'}),

 st('At **position 3**, each hand sweeps counterclockwise by `+3θ_i` (orange arc). Vector lengths never change—RoPE is a pure orthogonal rotation.',['rotated = torch.cat((-x2, x1)','x * cos + rotated * sin'],S=>{S.text('t',40,32,'Query rotated to position 3',{b:1,fs:14});
  S.legend('lg',40,62,[['var(--line)','pos 0 (start)',{line:1}],['var(--s1)','pos 3 (rotated)',{line:1}],[TODO,'swept +3θ_i',{line:1}]],{itemW:168});
  clocks(S,[['q0',qv,'var(--line)'],['q',R(qv,3),'var(--s1)']],i=>{const a0=ang(qv[i]);return[a0,a0+3*inv[i],TODO,`+${f(3*inv[i]*180/Math.PI,0)}°`]})},false,{title:'Rotate pos 3',eq:'RoPE(x, m) = x · cos(mθ) + (−x2, x1) · sin(mθ)',dims:'m = 3 · ‖R_m q‖₂ = ‖q‖₂'}),

 st('Now rotate a **key** at position 1 and compare with our **query** at position 3. In each plane, `q_i · k_i = ‖q_i‖‖k_i‖ cos(Δα_i)` depends only on the orange angle gap **Δα_i**.',['x * cos + rotated * sin'],S=>two(S,3,1,'Query at pos 3, key at pos 1'),false,{title:'Q·K score',eq:'(R_3 q)ᵀ (R_1 k) = Σ_i ‖q_i‖‖k_i‖ cos(Δα_i)',dims:'q pos = 3 · k pos = 1 · distance = 2'}),

 st(shift?`Shift **both** tokens by **+${shift}** (to ${3+shift} and ${1+shift}). Every hand turns, yet every single orange angle **Δα_i** stays identical—so the score is still **${f(score(3+shift,1+shift),2)}**!`:'Drag the shift slider above to move both tokens together: watch all four `Δα` arcs keep their exact span.',['angles = positions[:, None]'],S=>two(S,3+shift,1+shift,`Both shifted +${shift}: query at ${3+shift}, key at ${1+shift}`),false,{title:'Shift invariant',eq:'(R_{m+s} q)ᵀ (R_{n+s} k) = qᵀ R_{(n+s)−(m+s)} k = qᵀ R_{n−m} k',dims:`shift = +${shift} · distance = 2 · score = ${f(score(3+shift,1+shift),2)}`,q:{prompt:'If query moves from 3→103 and key moves from 1→101, what happens to `R(q) · R(k)`?',options:['It stays identical (depends only on 103 − 101 = 2)','It shrinks because high positions rotate faster'],answer:0,why:'Rotating both vectors by the same angle preserves every pairwise angle Δα_i and therefore the exact dot product.'}}),

 st(`Change the **distance** from 2 to 3 (key moves to position 0). Now every **Δα_i** widens and the score shifts from **${f(score(3,1),2)}** to **${f(score(3,0),2)}**—using zero learned parameters.`,['cos, sin = cos[offset:offset + seq_len]'],S=>two(S,3,0,'Distance changed: query at pos 3, key at pos 0'),false,{title:'Distance changes',eq:'(R_3 q)ᵀ (R_0 k) = qᵀ R_{−3} k   (distance 2 → 3)',dims:`q pos = 3 · k pos = 0 · score = ${f(score(3,0),2)}`})]}});

/* ---------- b2 ---------- */
X('b2_block',{idea:'Three parts separate a Llama block from a GPT-2 block: a simpler norm, a feed-forward layer with a gate, and normalised queries and keys.',
params:[{id:'size',label:'Size of the input',kind:'toggle',options:[1,4,20],default:4}],
build({size}){const base=[.5,-1.2,.8,.3,-.4,1.1],x=base.map(v=>v*size),ms=sum(x.map(v=>v*v))/6,rms=Math.sqrt(ms+1e-6),y=x.map(v=>v/rms),mx=Math.max(3,Math.ceil(size*1.3));
 const yTicksX=[[-mx,'−'+mx],[0,'0'],[mx,'+'+mx]],yTicks3=[[-3,'−3'],[0,'0'],[3,'+3']];
 const xin=[.9,-.7,1.1,-.4],a=[1.6,-2.2,.4,-.3,2.4,-1.1],b=[.8,1.4,-1.1,.9,-.7,1.2],sl=a.map(v=>v/(1+Math.exp(-v))),pr=sl.map((v,i)=>v*b[i]);
 const W3=[[.3,-.2,.4,.1],[-.2,.3,.1,-.3],[.4,.1,-.3,.2],[.1,-.3,.2,.3],[-.3,.4,.2,-.1],[.2,.1,-.4,.3]];
 const out4=range(4).map(j=>sum(pr.map((v,i)=>v*W3[i][j])));
 /* QK-Norm: genuine quadratic scaling q·k ~ size² */
 const q0=[.8,.5,-.4,.6],K0=[[.9,.6,-.3,.5],[.2,-.5,.6,-.1],[-.4,-.3,.5,-.6],[.5,.1,-.2,.4]];
 const rmsV=v=>Math.sqrt(sum(v.map(z=>z*z))/v.length+1e-6),normV=v=>{const r=rmsV(v);return v.map(z=>z/r)};
 const rawL=K0.map(k=>dot(q0.map(v=>v*size),k.map(v=>v*size))/2),wRaw=soft(rawL);
 const qN=normV(q0),KN=K0.map(normV),normL=KN.map(k=>dot(qN,k)/2),wNorm=soft(normL);
 const maxRawL=Math.max(3,Math.ceil(Math.max(...rawL.map(Math.abs))*1.15));
 return[
 /* 1. RMSNorm input */
 st(`**RMSNorm.** One token vector of 6 numbers scaled by **×${size}**. Watch the labeled y-axis (±${mx}): residual additions can make activations arbitrarily large.`,['x = x.float()'],S=>{
  S.bars('x',224,196,x,{w:36,g:10,h:104,max:mx,yt:yTicksX,l:range(6).map(i=>'x'+i),title:`Input x  (scale ×${size}, y-axis ±${mx})`,ty:42})},false,{title:'RMSNorm input',eq:'x ∈ ℝ^d   (cast to float32 before squaring)',dims:`d = 6 · scale = ×${size} · max|x| = ${f(Math.max(...x.map(Math.abs)),1)}`}),

 /* 2. RMS band */
 st(`Square all entries, average, take the square root: \`rms = ${f(rms,2)}\`. Unlike LayerNorm, RMSNorm **never subtracts the mean**—just one statistic and zero bias.`,['x.pow(2).mean(dim=-1'],S=>{
  S.bars('x',224,196,x,{w:36,g:10,h:104,max:mx,yt:yTicksX,l:range(6).map(i=>'x'+i),title:`Input x  (y-axis ±${mx})`,ty:42});
  const L=rms/mx*104;S.box('rms',218,196-L,278,2*L,{f:'none',s:TODO,dash:1,sw:2});
  S.text('rt',510,196-L,`±rms = ±${f(rms,2)}`,{b:1,fs:13,c:TODO})},false,{title:'Compute RMS',eq:`rms = √(mean(x²) + ε) = ${f(rms,2)}`,dims:`d = 6 · scale = ×${size} · rms = ${f(rms,2)}`}),

 /* 3. Divide by RMS (side by side with explicit y-axes — NO silent 8× zoom!) */
 st(`Divide by \`rms = ${f(rms,2)}\`. Comparing **Input** (±${mx}) against **Output** (±3) on explicit y-axes shows the true shrinkage: the pattern is preserved, and RMS is always **1.00** for any input scale.`,['x = x * torch.rsqrt(','return (x * self.scale)'],S=>{
  S.bars('xi',74,176,x,{w:24,g:6,h:76,max:mx,yt:yTicksX,o:()=>0.45,val:0,l:range(6).map(i=>'x'+i),title:`Input (y ±${mx})`,ty:52});
  S.line('ar',276,176,368,176,{arr:1,c:ACT,w:2.5});S.text('arl',322,158,`÷ ${f(rms,2)}`,{a:'middle',b:1,mono:1,fs:12.5,c:ACT});
  S.bars('x',426,176,y,{w:30,g:8,h:76,max:3,yt:yTicks3,l:range(6).map(i=>'y'+i),title:'Output y = x / rms  (y ±3)',ty:52});
  S.box('wk',74,298,622,56,{t:`Worked entry:  x₁ / rms = ${f(x[1],2)} / ${f(rms,2)} = ${f(y[1],2)}\nOutput RMS = 1.00 (try toggling input size ×1 / ×4 / ×20 — output never moves!)`,mono:1,fs:12,f:'var(--surface2)',s:ACT,sw:1.5,r:6})},false,{title:'Normalize',eq:`y = (x / rms) · γ,   rms = ${f(rms,2)}`,dims:`y-axis: ±${mx} → ±3 · output RMS = 1.00`}),

 /* 4. SwiGLU expand 4 -> 6 */
 st('**SwiGLU (4 → 6).** Two parallel bias-free projections widen `x` (`d = 4 → h = 6`). `fc1(x)` will become a multiplicative gate; `fc2(x)` carries linear content.',['self.fc1 = nn.Linear','self.fc2 = nn.Linear'],S=>{
  S.bars('xin',58,196,xin,{w:22,g:6,h:70,max:2.6,yt:[[-2,'−2'],[0,'0'],[2,'+2']],l:['0','1','2','3'],title:'x (d=4)',ty:68});
  S.line('a1',174,166,222,126,{arr:1});S.text('l1',192,130,'fc1',{a:'middle',mono:1,fs:11.5,c:INK2});
  S.line('a2',174,210,222,250,{arr:1});S.text('l2',192,248,'fc2',{a:'middle',mono:1,fs:11.5,c:INK2});
  S.bars('a',258,118,a,{w:24,g:6,h:50,max:2.6,n:1,yt:[[-2,'−2'],[0,'0'],[2,'+2']],t:v=>f(v),title:'fc1(x) — pre-gate (h=6)',ty:36});
  S.bars('b',258,288,b,{w:24,g:6,h:50,max:2.6,n:3,yt:[[-2,'−2'],[0,'0'],[2,'+2']],t:v=>f(v),title:'fc2(x) — content (h=6)',ty:204});
  S.box('nt',504,132,226,112,{t:'3 matrices vs 2:\nStandard FFN: 2 · d · 4d = 8d²\nSwiGLU:       3 · d · h  = 8d²\n⇒  h = (8/3) · d\nSame param count!',mono:1,fs:11.5,f:'var(--surface2)',s:'var(--line)',sw:1,r:6})},false,{title:'SwiGLU expand',eq:'g = fc1(x),   u = fc2(x)    (ℝ^d → ℝ^h)',dims:'d = 4 → h = 6 (≈ 8/3 · d)'}),

 /* 5. SiLU gate with SiLU curve inset */
 st('**SiLU gate.** `SiLU(z) = z · σ(z)` acts on `fc1(x)` only. Positive values pass almost linearly; negative values squash near zero, shutting those channels off.',['F.silu(self.fc1(x))'],S=>{
  S.bars('a',58,200,sl,{w:24,g:6,h:76,max:2.6,n:1,yt:[[-2,'−2'],[0,'0'],[2,'+2']],t:v=>f(v),title:'SiLU(fc1(x))  (h=6)',ty:64});
  const sm=S.axes('si',292,90,170,148,[-3,3],[-1,3],{title:'SiLU(z) = z·σ(z)',ty:64,y0:1,xt:[[-2,'−2'],[0,'0'],[2,'2']],yt:[[0,'0'],[2,'2']]});
  S.curve('sc',range(61).map(i=>{const z=-3+i*0.1;return sm(z,z/(1+Math.exp(-z)))}),{c:'var(--s1)',w:2.5});
  a.forEach((z,i)=>{const p=sm(z,sl[i]);S.dot('sd'+i,p[0],p[1],4,{f:'var(--s2)'})});
  S.bars('b',518,200,b,{w:24,g:6,h:76,max:2.6,n:3,yt:[[-2,'−2'],[0,'0'],[2,'+2']],t:v=>f(v),title:'fc2(x) content  (h=6)',ty:64})},false,{title:'SiLU gate',eq:'SiLU(z) = z · σ(z) = z / (1 + e⁻ᶻ)',dims:'dots = 6 entries of fc1(x)'}),

 /* 6. Elementwise product -> fc3 down-project (6 -> 4) */
 st('Multiply gate × content elementwise (`⊙`), then **`fc3`** projects back from `h = 6` down to model width `d = 4`. Closed gate entries silence their content channels.',['self.fc3(F.silu(self.fc1(x)) * self.fc2(x))'],S=>{
  S.bars('p',64,200,pr,{w:30,g:8,h:84,max:2.6,n:4,yt:[[-2,'−2'],[0,'0'],[2,'+2']],t:v=>f(v),title:'SiLU(fc1(x)) ⊙ fc2(x)   (h=6)',ty:60});
  S.line('ar',324,200,440,200,{arr:1,c:ACT,w:2.5});S.text('fl',382,182,'fc3 (6 → 4)',{a:'middle',mono:1,b:1,fs:12.5,c:ACT});
  S.bars('o',488,200,out4,{w:36,g:10,h:84,max:2.6,n:1,yt:[[-2,'−2'],[0,'0'],[2,'+2']],t:v=>f(v),l:['0','1','2','3'],title:'SwiGLU output   (d=4)',ty:60});
  S.text('sh',64,332,'Shape trace:  (b, T, 4)  →  fc1, fc2: (b, T, 6)  →  ⊙: (b, T, 6)  →  fc3: (b, T, 4)',{mono:1,fs:12,c:INK2})},false,{title:'SwiGLU down',eq:'SwiGLU(x) = (SiLU(x W_1) ⊙ (x W_2)) W_3',dims:'h = 6 → d = 4'}),

 /* 7. QK-Norm OFF: quadratic ×size² logit explosion */
 st(`**Without QK-Norm.** Scaling activations by **×${size}** scales BOTH \`q\` and \`k\` by ${size}, so dot-product logits grow **quadratically (×${size*size})**! Top logit hits **${f(Math.max(...rawL),1)}**, driving softmax to **${f(100*Math.max(...wRaw),1)}%** on one key.${size>1?' Gradients on the other keys vanish.':' Try ×4 or ×20 to watch quadratic collapse!'}`,['q, k = self.split(self.W_query(x))'],S=>{
  S.bars('lg',86,210,rawL,{w:42,g:12,h:96,max:maxRawL,n:2,t:v=>f(v,size>10?0:1),yt:[[-maxRawL,'−'+maxRawL],[0,'0'],[maxRawL,'+'+maxRawL]],l:['k0','k1','k2','k3'],title:`Raw logits q·k / √4  (×${size*size}!)`,ty:52});
  S.line('ar',316,210,384,210,{arr:1});S.text('sm',350,192,'softmax',{a:'middle',mono:1,fs:12,c:INK2});
  S.bars('w',430,264,wRaw,{w:54,g:16,h:150,max:1,n:2,yt:[[0,'0'],[0.5,'0.5'],[1,'1.0']],l:['k0','k1','k2','k3'],title:'Attention weights (NO QK-Norm)',ty:52});
  S.pill('np',86,330,`‖q‖_rms = ${f(rmsV(q0)*size,1)} · ‖k‖_rms = ${f(rmsV(K0[0])*size,1)}  ⇒  logits ×${size*size}`,{w:410,f:size>1?mix(8,18):'var(--surface2)',s:size>1?BAD:'var(--line)'})},false,{title:'Logit explosion',eq:`(s·q) · (s·k) / √d_h = s² · (q·k / √d_h)   (×${size*size})`,dims:`scale = ×${size} · max logit = ${f(Math.max(...rawL),1)} · max weight = ${f(100*Math.max(...wRaw),1)}%`}),

 /* 8. QK-Norm ON: bounded logits regardless of scale */
 st(`**With QK-Norm.** Normalising \`q\` and \`k\` per head over \`d_head\` fixes \`‖q̂‖_rms = ‖k̂‖_rms = 1\`, bounding every scaled logit to \`|q̂·k̂ / √d_h| ≤ √d_h = 2.0\`. Now input scale **×${size}** cannot saturate softmax!`,['q, k = self.q_norm(q), self.k_norm(k)'],S=>{
  S.bars('lg',86,210,normL,{w:42,g:12,h:96,max:2.5,n:1,t:v=>f(v,1),yt:[[-2,'−2'],[0,'0'],[2,'+2']],l:['k0','k1','k2','k3'],title:'QK-Norm logits  (|z| ≤ √4 = 2)',ty:52});
  S.line('ar',316,210,384,210,{arr:1});S.text('sm',350,192,'softmax',{a:'middle',mono:1,fs:12,c:INK2});
  S.bars('w',430,264,wNorm,{w:54,g:16,h:150,max:1,n:1,yt:[[0,'0'],[0.5,'0.5'],[1,'1.0']],l:['k0','k1','k2','k3'],title:'Attention weights (WITH QK-Norm)',ty:52});
  S.pill('np',86,330,`‖q̂‖_rms = 1.0 · ‖k̂‖_rms = 1.0  ⇒  identical at ×1, ×4, ×20!`,{w:430,f:mix(3,20),s:GOOD})},false,{title:'QK-Norm',eq:'q̂ = RMSNorm_q(q),  k̂ = RMSNorm_k(k)  ⇒  |q̂·k̂ / √d_h| ≤ √d_h',dims:`d_head = 4 · bound = ±2.0 · invariant to ×${size}`,q:{prompt:'If both query and key norms grow 10× during a high-LR spike, how much do unnormalised attention logits grow?',options:['10× (linearly)','100× (quadratically, pushing softmax into hard argmax with vanishing gradients)','They stay constant because of ÷ √d_head'],answer:1,why:'Dot products are bilinear: (10q)·(10k) = 100(q·k). QK-Norm removes both factors of 10 before the dot product.'}})]}});

/* ---------- b3 ---------- */
X('b3_kvcache',{idea:'Keys and values of old tokens never change, because a token cannot see what comes after it. So compute them once and keep them.',
params:[{id:'n',label:'Tokens to generate',kind:'toggle',options:[3,5],default:5}],
build({n}){const P=['Once','upon','a'],N=['time','there','was','a','fox'].slice(0,n),all=[...P,...N],cw=58,x0=120,T=all.length;
 const head=(S,t)=>S.text('t',36,22,t,{b:1,fs:14});
 const row=(S,m,cached,vy=124)=>{
  for(let j=0;j<m;j++){
   S.box('tk'+j,x0+j*cw,52,cw-6,26,{t:all[j],fs:12.5,f:j<3?'var(--surface2)':mix(4,40)});
   S.text('ti'+j,x0+j*cw+(cw-6)/2,41,'t'+j,{a:'middle',fs:10.5,c:INK2,mono:1});
   const old=cached&&j<m-(m===3?3:1);
   S.box('K'+j,x0+j*cw,86,cw-6,26,{t:'K'+j,fs:12.5,mono:1,f:mix(3,old?20:54),s:old?'var(--line)':TODO,sw:old?1:2});
   S.box('V'+j,x0+j*cw,vy,cw-6,26,{t:'V'+j,fs:12.5,mono:1,f:mix(4,old?20:54),s:old?'var(--line)':TODO,sw:old?1:2})}
  S.text('lk',x0-10,99,'K (cache)',{a:'end',fs:12,c:INK2});S.text('lv',x0-10,vy+13,'V (cache)',{a:'end',fs:12,c:INK2})};
 const cost=(S,a,b,cachedTok)=>{const maxWork=sum(range(n+1).map(i=>3+i));
  S.text('ct',36,246,'Tokens computed so far',{b:1,fs:12.5});
  S.text('c1',x0-10,272,'no cache',{a:'end',fs:12});S.box('b1',x0,262,Math.max(4,a/maxWork*280),20,{f:'var(--s2)'});S.text('n1',x0+Math.max(4,a/maxWork*280)+8,272,a,{b:1,fs:12.5,mono:1});
  S.text('c2',x0-10,300,'cache',{a:'end',fs:12});S.box('b2',x0,290,Math.max(4,b/maxWork*280),20,{f:'var(--s1)'});S.text('n2',x0+Math.max(4,b/maxWork*280)+8,300,b,{b:1,fs:12.5,mono:1});
  S.text('mt',492,246,'KV cache memory',{b:1,fs:12.5});
  S.box('m0',492,262,216,20,{f:'none',s:'var(--line)',sw:1.5});S.box('m1',492,262,216*cachedTok/T,20,{f:mix(3,55)});
  S.text('mn',492,298,`${cachedTok} / ${T} tok · 2·L·${cachedTok}·H·d_h·2B`,{fs:11.5,mono:1,c:INK2});
  S.legend('lg',36,348,[['var(--surface2)','prompt',{s:'var(--line)'}],[mix(4,40),'generated'],[mix(3,20),'cached (read)',{s:'var(--line)'}],[mix(3,54),'computed now',{s:TODO}]],{itemW:156})};
 const naive=m=>sum(range(m).map(i=>3+i));
 const out=[];
 /* 1. Prefill */
 out.push(st('**Prefill.** The 3-token prompt (`t0..t2`) runs once in parallel, producing `K0..K2` and `V0..V2` to seed the KV cache. Prefill does identical work with or without a cache.',['logits = model(idx, use_cache=True)','self.cache_k, self.cache_v = keys, values'],S=>{head(S,'Prefill (3 prompt tokens)');row(S,3,true);cost(S,3,3,3)},false,{title:'Prefill',eq:'cache_k, cache_v = K[:, :, :3], V[:, :, :3]',dims:'T_p = 3 · cache = (b, H, 3, d_h)'}));
 /* 2. Without cache */
 out.push(st('**Without a cache**, generating token `t3` ("time") re-runs all 4 tokens through every layer. All outlined columns are recomputed—even though `t0..t2` cannot change.',['if use_cache:'],S=>{head(S,'Decode t3 — NO cache (recomputes all 4!)');row(S,4,false);cost(S,naive(2),4,4)},false,{title:'No cache',eq:'naive step 4: run all 4 tokens (total = 3 + 4 = 7)',dims:'work: 7 tok vs cached: 4 tok'}));
 /* 3. With cache */
 out.push(st('**With a cache**, only the new token `t3` enters the model. Its `K3, V3` concatenate onto `dim=2` of the cached tensors; pale cells are read straight from memory.',['keys = torch.cat([self.cache_k, keys]','values = torch.cat([self.cache_v, values]'],S=>{head(S,'Decode t3 — WITH cache (only 1 new token)');row(S,4,true);cost(S,naive(2),4,4)},false,{title:'Cache append',eq:'K = cat([cache_k, K_new], dim=2)   →   (b, H, 4, d_h)',dims:'1 new token · cache grows 3 → 4'}));
 /* 4. Q3 -> K (FIXED ARROWS!) -> weights -> V -> next token */
 out.push(st('The single new query **`Q3`** dot-products against **all 4 keys `K0..K3`** (not `V`!) to produce a `1×4` weight row, which then blends **`V0..V3`** to predict the next token (`"there"`). Old queries are never needed again.',['attn_scores = (queries @ keys.transpose(2, 3))'],S=>{
  head(S,'Decode attention: Q3 @ Kᵀ → weights → @ V → next token');
  row(S,4,true,176);
  S.box('q',x0+3*cw,132,cw-6,26,{t:'Q3',fs:12.5,mono:1,b:1,f:mix(1,50),s:ACT,sw:2});
  range(4).forEach(j=>S.line('l'+j,x0+3*cw+26,132,x0+j*cw+26,114,{arr:1,c:ACT,w:1.8}));
  S.line('ak',x0+4*cw+4,99,392,99,{arr:1,c:ACT,w:1.8});
  const wv=[0.14,0.22,0.19,0.45];
  S.text('wt',400,72,'weights = softmax(Q3·Kᵀ / √d)  (1×4)',{b:1,fs:12,c:ACT});
  wv.forEach((v,j)=>S.box('w'+j,400+j*54,86,50,26,{t:f(v,2),mono:1,fs:12,f:mix(1,v*90),s:ACT,sw:1}));
  S.line('av1',506,114,506,172,{arr:1,c:ACT,w:1.6});
  S.line('av2',x0+4*cw+4,189,446,189,{arr:1,c:TODO,w:1.8});
  S.box('ctx',450,176,112,26,{t:'ctx = w @ V',mono:1,fs:12,f:mix(4,42),s:TODO,sw:1.5});
  S.line('anx',564,189,592,189,{arr:1,c:GOOD,w:1.8});
  S.box('nxt',596,176,122,26,{t:'next: "there"',fs:12.5,b:1,f:mix(3,38),s:GOOD,sw:1.5});
  cost(S,naive(2),4,4)},false,{title:'Q3 @ Kᵀ @ V',eq:'scores = Q3 K_{0:4}ᵀ (1×4)  →  ctx = softmax(scores/√d_h) V_{0:4}',dims:'Q: (1, d_h) · K, V: (4, d_h)'}));
 /* 5..T: generate ALL remaining tokens INCLUDING 'fox'! */
 for(let m=5;m<=T;m++){const mm=m;
  out.push(st(m===5?`Repeat for \`t4\` ("${all[4]}"). Stored keys grow to ${m}, while compute per step stays fixed at 1 token.`:`Step ${m-3}: decode \`t${m-1}\` ("${all[m-1]}"). Without a cache this single step would re-run ${m} tokens; with the cache it runs just 1.`,['next_idx = logits[:, -1].argmax','logits = model(next_idx, use_cache=True)'],S=>{head(S,`Decode t${mm-1} ("${all[mm-1]}") — cache = ${mm} tokens`);row(S,mm,true);cost(S,naive(mm-2),mm,mm)},false,{title:`Decode t${mm-1}`,eq:`append K_${mm-1}, V_${mm-1}  →  cache len = ${mm}`,dims:`work: ${mm} vs ${naive(mm-2)} naive · cache: ${mm} tok`}))}
 /* Mask step: 2-token decode chunk [t4, t5] on 4-token cache! */
 out.push(st('**Causal mask for a 2-token chunk.** Suppose 4 tokens (`k0..k3`) are cached and a 2-token chunk (`q4, q5`) arrives. Slice `self.mask[4:6, :6]`: `q4` attends to `k0..k4` and **blocks `k5`** (`mask = True → −∞`). Slicing from row 0 would blind both tokens to the cache!',['mask = self.mask[start:start + num_tokens'],S=>{
  head(S,'Causal mask: 2-token chunk [q4, q5] onto 4-token cache');
  const m=6;
  S.mat('M',106,82,range(m).map(i=>range(m).map(j=>j<=i?1:0)),{cw:38,ch:30,g:3,t:v=>v?'✓':'−∞',f:(v,i,j)=>v?mix(1,i>=4?50:25):'var(--surface2)',s:(v,i,j)=>i===4&&j===5?BAD:i===4||i===5?TODO:undefined,rl:range(m).map(i=>'q'+i),cl:range(m).map(j=>'k'+j),rt:'Queries ↓',ct:'Keys →',shape:'self.mask[4:6, :6]  (rows 4..5, cols 0..5)'});
  S.box('ok',388,88,334,114,{t:'Chunk [q4, q5] at start = 4 (T_total = 6):\n  mask = self.mask[4:6, :6]\n  row 4: sees k0..k4, BLOCKS k5 (True → −∞)\n  row 5: sees k0..k5\n\nUsing rows [0:2] instead hides k1..k5\nand silently corrupts output!',mono:1,fs:11.5,f:'var(--surface2)',s:TODO,sw:1.5,r:6});
  S.legend('lg',388,238,[[mix(1,50),'✓ = mask False (attend)'],['var(--surface2)','−∞ = mask True (blocked)',{s:BAD}]],{dir:'v',stepY:24})},false,{title:'Chunk mask',eq:'mask = self.mask[start : start + num_tokens, :T_total]   (True = block)',dims:'start = 4 · chunk = 2 · T_total = 6',q:{prompt:'A cache holds 4 tokens (`k0..k3`) and a 2-token chunk (`q4, q5`) arrives. Which slice of `self.mask` is right?',options:['`self.mask[0:2, :6]`','`self.mask[4:6, :6]` (so `q4` blocks `k5`, while both see `k0..k3`)','All-False mask (no masking needed after prefill)'],answer:1,why:'Rows `start : start + num_tokens` keep cached keys visible while blocking future tokens inside the new chunk (`q4` cannot see `k5`).'}}));
 /* Summary */
 out.push(st(`**Tally for ${n} new tokens** (ending at "${all[T-1]}"): **${naive(n+1)}** tokens processed without a cache vs **${T}** with it—quadratic \`O(N²)\` drops to linear \`O(N)\`. The price is linear KV-cache memory, which GQA and MLA shrink next.`,['def generate('],S=>{head(S,`Summary: ${T} total tokens ("Once ... ${all[T-1]}")`);row(S,T,true);cost(S,naive(n+1),T,T)},false,{title:'Summary',eq:'work: O(N·T_p + N²) → T_p + N   |   KV bytes = 2·B·L·T·H·d_h·2B',dims:`${T} cached vs ${naive(n+1)} naive (${f(naive(n+1)/T,1)}× fewer tokens)`}));
 return out}});

/* ---------- b4 ---------- */
X('b4_gqa',{idea:'The cache holds one key and one value per head. If several heads share them, the cache shrinks, and each head still asks its own question.',
params:[{id:'g',label:'Key/value groups',kind:'toggle',options:[8,4,2,1],default:2}],
build({g}){const s=8/g,w=68,x0=126,qx=i=>x0+i*w,kx=j=>x0+(j*s+(s-1)/2)*w;
 const regime=g===8?'MHA  (G = H = 8)':g===1?'MQA  (G = 1, 8× less KV)':`GQA  (G = ${g}, H = 8, ${8/g}× less KV)`;
 const badge=S=>S.pill('reg',478,16,regime,{w:248,f:g===8?'var(--surface2)':g===1?mix(4,30):mix(3,28),s:g===8?'var(--line)':g===1?TODO:GOOD,b:1});
 const qs=S=>{S.text('ql',114,68,'queries\n(H=8, T, d_h)',{a:'end',fs:11.5,c:INK2,mono:1});range(8).forEach(i=>S.box('q'+i,qx(i),60,58,28,{t:'Q'+i,fs:12.5,mono:1,f:mix(Math.floor(i/s)%8+1,40)}))};
 const ks=(S,n,y=176,shapeTxt=null)=>{const sh=shapeTxt||`G=${n}`;
  S.text('kl',114,y+7,`keys\n(${sh}, T, d_h)`,{a:'end',fs:11.5,c:INK2,mono:1});
  S.text('vl',114,y+41,`values\n(${sh}, T, d_h)`,{a:'end',fs:11.5,c:INK2,mono:1});
  for(let j=0;j<n;j++){const x=n===8?qx(j):kx(j);
   S.box('K'+j,x,y,58,28,{t:'K'+j,fs:12.5,mono:1,f:mix((n===8&&g!==8?Math.floor(j/s):j)%8+1,40)});
   S.box('V'+j,x,y+34,58,28,{t:'V'+j,fs:12.5,mono:1,f:mix((n===8&&g!==8?Math.floor(j/s):j)%8+1,28)})}};
 const mem=(S,n)=>{S.text('mt',x0,286,`Cache/token = ${n} × 2(K,V) × 24(d_h) × 2 B = ${n*96} B/tok  (${8/n}× vs MHA 768 B)`,{fs:12,mono:1,c:INK2});
  S.box('m0',x0,304,480,20,{f:'none',s:'var(--line)',sw:1.5});
  S.box('m',x0,304,480*n/8,20,{f:'var(--s1)'});
  S.text('mn',x0+492,314,`${n*96} B`,{b:1,fs:13,mono:1})};
 return[
 st('**MHA baseline (`G = H = 8`).** Every query head owns its own key and value, so all 8 pairs go into the KV cache: `8 × 2 × 24 × 2B = 768 bytes/token`.',['self.W_query = nn.Linear(d_in, d_out'],S=>{S.text('t',36,26,'Multi-Head Attention (8 KV sets)',{b:1,fs:14});badge(S);qs(S);ks(S,8,176,'H=8');range(8).forEach(i=>S.line('l'+i,qx(i)+29,90,qx(i)+29,174,{c:'var(--line)',w:1.5}));mem(S,8)},false,{title:'MHA baseline',eq:'head_i = Attn(Q_i, K_i, V_i)   (G = H = 8)',dims:'Q, K, V: (b, 8, T, 24) · 768 B/tok'}),

 st(g===8?'With `G = 8` groups nothing is shared (plain MHA). Toggle `Key/value groups` to 4, 2, or 1 to see GQA/MQA shrink `W_key` and `W_value`.':`Project only **G = ${g}** ${g>1?'key/value groups':'shared key/value group'}. \`W_key\` and \`W_value\` output \`${g} × d_h\` instead of \`8 × d_h\`, while \`W_query\` stays at 8 heads.`,['self.W_key = nn.Linear(d_in, num_kv_groups','self.W_value = nn.Linear(d_in, num_kv_groups'],S=>{S.text('t',36,26,`Grouped projections (${g} KV group${g>1?'s':''})`,{b:1,fs:14});badge(S);qs(S);ks(S,g);mem(S,g)},false,{title:'Shrink K, V',eq:`W_key, W_value: d_in → G · d_h   (G = ${g})`,dims:`Q: (b, 8, T, 24) · K, V: (b, ${g}, T, 24)`}),

 st(`**Cache before expanding!** Store the compact \`(b, ${g}, T, d_h)\` tensors in \`cache_k, cache_v\`: **${g*96} B/tok** vs 768 B/tok (**${8/g}× saving**).`,['self.cache_k, self.cache_v = keys, values'],S=>{S.text('t',36,26,'Stored in KV cache (compact!)',{b:1,fs:14});badge(S);qs(S);ks(S,g);range(g).forEach(j=>{S.box('ca'+j,kx(j)-5,171,68,72,{f:'none',s:TODO,sw:2,dash:1});S.text('cl'+j,kx(j)+29,161,'cached',{a:'middle',fs:10.5,b:1,c:TODO})});mem(S,g)},false,{title:'Cache groups',eq:`cache_k, cache_v ∈ ℝ^(b × ${g} × T × d_h)   (${g}×2×24×2B = ${g*96} B)`,dims:`saving = H / G = ${8/g}×`}),

 st(`Each group feeds **g = H / G = ${s}** neighbouring query heads (\`head_i\` reads \`K_{⌊i/${s}⌋}, V_{⌊i/${s}⌋}\`). Queries stay distinct, so heads still focus on different tokens.`,['group_size = self.num_heads // self.num_kv_groups'],S=>{S.text('t',36,26,`Group sharing: ${s} query head${s>1?'s':''} per KV group`,{b:1,fs:14});badge(S);qs(S);ks(S,g);range(8).forEach(i=>S.line('l'+i,qx(i)+29,90,kx(Math.floor(i/s))+29,174,{c:`var(--s${Math.floor(i/s)%8+1})`,w:2}));mem(S,g)},false,{title:'Group map',eq:`head_i = Attn(Q_i, K_{⌊i/${s}⌋}, V_{⌊i/${s}⌋})`,dims:`H = 8 · G = ${g} · group_size = ${s}`}),

 st('Expand with **`repeat_interleave(group_size, dim=1)`** (`K0, K0, ..., K1, K1, ...`) **after** caching—so expansion costs zero KV-cache memory while keeping compact `V` aligned with `K`.',['keys = keys.repeat_interleave(group_size','values = values.repeat_interleave(group_size'],S=>{S.text('t',36,26,'After repeat_interleave (for SDPA)',{b:1,fs:14});badge(S);qs(S);
  S.text('kl',114,186,'keys\n(H=8, T, d_h)',{a:'end',fs:11.5,c:INK2,mono:1});S.text('vl',114,220,'values\n(H=8, T, d_h)',{a:'end',fs:11.5,c:INK2,mono:1});
  range(8).forEach(i=>{const j=Math.floor(i/s);S.box(i%s?`Kc${i}`:'K'+i/s,qx(i),176,58,26,{t:'K'+j,fs:12.5,mono:1,f:mix(j%8+1,40),from:[kx(j),176]});S.box(i%s?`Vc${i}`:'V'+i/s,qx(i),208,58,26,{t:'V'+j,fs:12.5,mono:1,f:mix(j%8+1,26),from:[kx(j),210]});S.line('l'+i,qx(i)+29,90,qx(i)+29,174,{c:`var(--s${j%8+1})`,w:2})});
  mem(S,g)},false,{title:'repeat_interleave',eq:`K, V: (b, ${g}, T, d_h) → repeat_interleave(${s}, dim=1) → (b, 8, T, d_h)`,dims:`cache stays (b, ${g}, T, 24) · ${g*96} B/tok`}),

 st(g>1&&s>1?'**The classic bug:** plain `repeat` produces `0, 1, 0, 1, ...` instead of `0, 0, 1, 1, ...`. Every tensor shape matches, yet heads read the wrong KV groups and pretrained checkpoints output nonsense!':`At G = ${g}, \`repeat\` and \`repeat_interleave\` happen to produce the same order. Switch to \`G = 2\` or \`G = 4\` to see the mismatch.`,['keys = keys.repeat_interleave(group_size'],S=>{S.text('t',36,26,g>1&&s>1?'WRONG: plain repeat() scrambles group order!':`At G = ${g}, repeat agrees (try G = 2 or 4)`,{b:1,fs:14,c:g>1&&s>1?BAD:'var(--ink)'});badge(S);qs(S);
  S.text('kl',114,186,'repeat K\n(H=8, T, d_h)',{a:'end',fs:11.5,c:g>1&&s>1?BAD:INK2,mono:1});S.text('vl',114,220,'repeat V\n(H=8, T, d_h)',{a:'end',fs:11.5,c:g>1&&s>1?BAD:INK2,mono:1});
  range(8).forEach(i=>{const j=i%g,ok=j===Math.floor(i/s);S.box(i%s?`Kc${i}`:'K'+i/s,qx(i),176,58,26,{t:'K'+j,fs:12.5,mono:1,f:mix(j%8+1,40),s:ok?undefined:BAD,sw:ok?0:2});S.box(i%s?`Vc${i}`:'V'+i/s,qx(i),208,58,26,{t:'V'+j,fs:12.5,mono:1,f:mix(j%8+1,26),s:ok?undefined:BAD,sw:ok?0:2});S.line('l'+i,qx(i)+29,90,qx(i)+29,174,{c:ok?'var(--line)':BAD,w:2})});
  mem(S,g)},false,{title:'repeat vs interleave',eq:'repeat_interleave: [0,0,1,1]  ≠  repeat: [0,1,0,1]',dims:`G = ${g} · H = 8 · same shape, wrong weights!`,q:{prompt:'When does caching happen relative to `repeat_interleave`?',options:['Before `repeat_interleave`, so only `num_kv_groups` are stored','After `repeat_interleave`, so decode skips copying'],answer:0,why:'Caching after expansion would store all H heads and wipe out the entire memory saving of GQA.'}})]}});

/* ---------- b5 ---------- */
X('b5_incident',{idea:'Training never uses the cache, so no training metric can see a bug in it. This file has three, all on the cached path.',
params:[{id:'p',label:'Prompt length',kind:'toggle',options:[3,4,5],default:4}],
build({p}){const cw=60,x0=176,T=p+2,okPos=range(T),badPos=range(T).map(j=>j<p?j:0);
 const brackets=S=>{const pEnd=x0+p*cw-8,dStart=x0+p*cw,dEnd=x0+T*cw-8;
  S.line('bp',x0,58,pEnd,58,{c:ACT,w:2});S.text('bpt',(x0+pEnd)/2,48,`Prefill (t0..t${p-1})`,{a:'middle',fs:11.5,c:ACT,b:1});
  S.line('bd',dStart,58,dEnd,58,{c:TODO,w:2});S.text('bdt',(dStart+dEnd)/2,48,`Decode (t${p}..t${T-1})`,{a:'middle',fs:11.5,c:TODO,b:1})};
 const posScene=(S,P,t,bad,qPos)=>{
  S.text('t',36,24,t,{b:1,fs:14});brackets(S);
  S.pill('qp',x0+(T-1)*cw-16,258,`active Q = t${T-1}`,{w:104,f:mix(2,28),s:TODO,b:1});
  S.line('qpa',x0+(T-1)*cw+25,258,x0+(T-1)*cw+25,220,{arr:1,c:TODO,w:1.8});
  P.forEach((v,j)=>{const isQ=j===T-1;
   S.text('i'+j,x0+j*cw+25,74,'t'+j,{a:'middle',fs:12,c:isQ?TODO:INK2,b:isQ,mono:1});
   S.box('k'+j,x0+j*cw,86,50,32,{t:v,b:1,mono:1,f:bad(j)?mix(8,45):mix(1,32),s:bad(j)?BAD:isQ?TODO:undefined,sw:bad(j)||isQ?2:0});
   const exp=T-1-j,act=qPos-v,ok=act===exp;
   S.box('e'+j,x0+j*cw,140,50,30,{t:exp,mono:1,fs:12.5,f:mix(3,28)});
   S.box('d'+j,x0+j*cw,184,50,32,{t:f(act,0),mono:1,fs:12.5,b:!ok,f:ok?mix(3,35):mix(8,48),s:ok?undefined:BAD,sw:ok?0:2})});
  S.text('l1',x0-12,102,'rotated as pos',{a:'end',fs:12,c:INK2});
  S.text('l2',x0-12,155,'expected (q−k)',{a:'end',fs:12,c:INK2});
  S.text('l3',x0-12,200,'actual (q_pos−k_pos)',{a:'end',fs:12,c:INK2});
  if(qPos!==T-1)S.box('wn',36,304,688,46,{t:`Negative distances (${range(p).slice(1).map(j=>f(qPos-P[j],0)).join(', ')})! Query t${T-1} thinks cached prompt keys sit in the FUTURE.`,mono:1,fs:12,f:mix(8,18),s:BAD,sw:1.5,r:6});
  else S.legend('lg',36,326,[[mix(1,32),'true RoPE position'],[mix(3,35),'distance matches expected'],[mix(2,28),`active query Q = t${T-1}`,{s:TODO}]],{itemW:220})};
 const mat=(S,A,t,bad)=>{
  S.text('t',36,28,t,{b:1,fs:14});
  const mx=186,cwM=48,chM=34,divX=mx+p*(cwM+3)-2;
  S.text('bc1',mx+(p*(cwM+3)-3)/2,54,`cached (0..${p-1})`,{a:'middle',fs:11.5,c:ACT,b:1});
  S.text('bc2',divX+(3*(cwM+3))/2,54,`new chunk (${p}..${p+2})`,{a:'middle',fs:11.5,c:TODO,b:1});
  S.mat('M',mx,96,A,{cw:cwM,ch:chM,g:3,t:v=>v?'✓':'−∞',f:(v,i,j)=>bad(i,j)?mix(8,45):v?mix(1,40):'var(--surface2)',s:(v,i,j)=>bad(i,j)?BAD:undefined,rl:[`q t${p}`,`q t${p+1}`,`q t${p+2}`],cl:range(p+3).map(j=>'k'+j),rt:'Queries ↓',ct:'Keys →'});
  S.line('div',divX,62,divX,214,{c:TODO,dash:1,w:2});
  S.legend('lg',186,258,[[mix(1,40),'✓ = attend (mask False)'],['var(--surface2)','−∞ = block (mask True)'],[mix(8,45),'future leak!',{s:BAD}]],{itemW:185})};
 return[
 st(`**Healthy cache.** ${p} prefill tokens sit at \`0..${p-1}\`, then two decoded tokens sit at \`${p}, ${p+1}\`. Every relative distance \`q_pos − k_pos\` matches \`expected\`.`,['q = apply_rope(q, self.cos, self.sin, offset=start)'],S=>posScene(S,okPos,'Healthy cached RoPE',()=>false,T-1),false,{title:'Healthy RoPE',eq:'q_pos − k_pos = (T−1) − j   (exact relative distance)',dims:`prefill = ${p} · decode = 2 · active Q = t${T-1}`}),

 st(`**Bug 1.** \`apply_rope\` is called **without \`offset\`**, so every single-token decode gets position **0**. Query \`t${T-1}\` computes negative distances (\`0 − 1 = −1, ...\`) to the prompt!`,['q = apply_rope(q, self.cos, self.sin)','k = apply_rope(k, self.cos, self.sin)'],S=>posScene(S,badPos,'Bug 1: apply_rope missing offset=start',j=>j>=p,0),true,{title:'Bug 1: offset',eq:`bug: q_pos = 0  ⇒  q_pos − k_pos = 0 − j < 0  (wrong!)`,dims:`expected pos = ${T-1} · actual pos = 0`}),

 st('**Fix 1.** Pass `offset=start` (`self.pos if use_cache else 0`). Full-pass eval had `start = 0`, which is why validation never noticed.',['start = self.pos if use_cache else 0','k = apply_rope(k, self.cos, self.sin, offset=start)'],S=>posScene(S,okPos,'Fix 1: pass offset=start to apply_rope',()=>false,T-1),false,{title:'Fix 1: offset',eq:'q, k = apply_rope(..., offset=start)   (start = self.pos)',dims:`active Q = t${T-1} · all distances restored`}),

 st('**Bug 2.** A 3-token chunk arrives on top of the cached prompt. Because `start > 0`, `if start == 0:` skips the mask—letting new tokens read each other’s future (red cells)!',['if start == 0:','mask = torch.zeros(t, k.shape[2]'],S=>mat(S,range(3).map(()=>range(p+3).map(()=>1)),`Bug 2: chunk on ${p}-token cache has NO mask`,(i,j)=>j>p+i),true,{title:'Bug 2: chunk mask',eq:`bug: start = ${p} ≠ 0  ⇒  mask = all False (chunk leaks future!)`,dims:`chunk = 3 · cached = ${p} · 3 leaked cells`}),

 st('**Fix 2.** Compare true positions: `mask = q_pos[:, None] < k_pos[None, :]`. One line covers prefill, 1-token decode, and multi-token chunks.',['mask = q_pos[:, None] < k_pos[None, :]'],S=>mat(S,range(3).map(i=>range(p+3).map(j=>j<=p+i?1:0)),`Fix 2: universal mask (q_pos < k_pos)`,()=>false),false,{title:'Fix 2: mask',eq:'mask = q_pos[:, None] < k_pos[None, :]   (True = block)',dims:`q_pos = [${p}..${p+2}] · k_pos = [0..${p+2}]`}),

 st(`**Bug 3.** \`reset_cache()\` clears \`cache_k/v\` but forgets \`self.pos = 0\`. Shifted RoPE \`[${T}..${T+3}]\` alone is shift-invariant—what destroys chat #2 is \`start = ${T} ≠ 0\` **turning the causal mask off** for the entire 4×4 prompt!`,[['def reset_cache','self.cache_k = self.cache_v = None']],S=>{
  S.text('t',36,26,'Bug 3: second chat after reset_cache() — stale self.pos disables mask!',{b:1,fs:13.5});
  S.text('lp',36,68,`Stale RoPE positions (self.pos = ${T})`,{b:1,fs:12.5,c:BAD});
  range(4).forEach(j=>{S.text('ti'+j,56+j*64,90,'t'+j,{a:'middle',fs:11.5,c:INK2,mono:1});S.box('k'+j,36+j*64,102,52,32,{t:T+j,b:1,mono:1,f:mix(8,40),s:BAD,sw:1.5})});
  S.box('ex',36,158,314,132,{t:`Wait: RoPE shift alone is invariant:\n  (${T}+i) − (${T}+j) = i − j!\n\nWhy does chat #2 still output garbage?\nBecause start = self.pos = ${T} ≠ 0\nskips "if start == 0:" and leaves the\nentire 4×4 prompt UNMASKED  →`,mono:1,fs:11.5,f:mix(8,16),s:BAD,sw:1.5,r:6});
  S.mat('M',436,102,range(4).map(()=>range(4).map(()=>1)),{cw:48,ch:34,g:3,t:()=>'✓',f:(_,i,j)=>j>i?mix(8,48):mix(1,36),s:(_,i,j)=>j>i?BAD:undefined,rl:['q0','q1','q2','q3'],cl:['k0','k1','k2','k3'],rt:'Queries ↓',ct:'Keys →',title:`Broken 4×4 mask (start=${T} ≠ 0)`,ty:54,shape:'6 future cells UNMASKED!'});
  S.legend('lg',36,336,[[mix(1,36),'causal (j ≤ i)'],[mix(8,48),'unmasked future (j > i)',{s:BAD}]],{itemW:210})},true,{title:'Bug 3: reset',eq:`stale self.pos = ${T} ≠ 0  ⇒  mask = all False on 4×4 prompt!`,dims:`chat #2 · RoPE shifted +${T} · 6 future cells leaked`,q:{prompt:'Why does none of these three bugs show up in training or validation loss?',options:['Full-sequence forward passes run with `use_cache=False` and `start=0`','Dropout masks out positional errors during training'],answer:0,why:'Training never calls the cached decode path, so only an equivalence test against chunked cached decoding (twice across reset) catches them.'}}),

 st('**Fix 3.** Add `self.pos = 0` inside `reset_cache()`. Chat #2 starts cleanly at `[0, 1, 2, 3]` with the full lower-triangular causal mask restored.',[['def reset_cache','self.pos = 0']],S=>{
  S.text('t',36,26,'Fix 3: reset_cache() sets self.pos = 0',{b:1,fs:14});
  S.text('lp',36,68,'Fresh RoPE positions (self.pos = 0)',{b:1,fs:12.5,c:GOOD});
  range(4).forEach(j=>{S.text('ti'+j,56+j*64,90,'t'+j,{a:'middle',fs:11.5,c:INK2,mono:1});S.box('k'+j,36+j*64,102,52,32,{t:j,b:1,mono:1,f:mix(3,35),s:GOOD,sw:1.5})});
  S.box('ex',36,162,314,96,{t:'One unit test catches all 3 bugs:\n  1. full pass vs 1-token decode\n  2. full pass vs multi-token chunks\n  3. repeat after reset_cache()\nNo trained weights required!',mono:1,fs:11.5,f:mix(3,18),s:GOOD,sw:1.5,r:6});
  S.mat('M',436,102,range(4).map(i=>range(4).map(j=>j<=i?1:0)),{cw:48,ch:34,g:3,t:v=>v?'✓':'−∞',f:v=>v?mix(1,40):'var(--surface2)',rl:['q0','q1','q2','q3'],cl:['k0','k1','k2','k3'],rt:'Queries ↓',ct:'Keys →',title:'Restored 4×4 causal mask',ty:54,shape:'start = 0 · future blocked ✓'})},false,{title:'Fix 3: reset',eq:'reset_cache(): cache_k = cache_v = None;  self.pos = 0',dims:'chat #2 matches chat #1 identically'})]}});

/* ---------- b6 ---------- */
X('b6_qwen3',{idea:'All parts of act 2 in one real model. Follow a prompt through Qwen3 0.6B and watch the shapes, parallel Q/K/V lanes, cache size, and HF name mapping.',
params:[{id:'T',label:'Prompt length',kind:'toggle',options:[5,128,2048],default:5}],
build({T}){const pc=[['Embedding (tied w/ out_head)','151,936 × 1024',151936*1024],['Attention (×28 layers)','28 × (2·1024·2048 + 2·1024² + 256)',28*(2*1024*2048+2*1024*1024+256)],['SwiGLU MLP (×28 layers)','28 × 3 × 1024 × 3072',28*3*1024*3072],['RMSNorms (57 vectors)','28 × 2048 + 1024',28*2048+1024]];
 const tot=sum(pc.map(p=>p[2])),kvMB=T*28*2*8*128*2/1048576,kvStr=kvMB<1?f(kvMB*1024,0)+' KiB':f(kvMB,1)+' MiB';
 const nodes=[['tok_emb',18,78],['norm1',116,70],['Attn',204,76],['norm2',298,70],['SwiGLU',386,78],['final_norm',496,92],['out_head\n(tied)',612,126]];
 const pipe=(S,on)=>{
  S.box('blk',106,38,370,84,{f:'none',s:'var(--line)',dash:1,r:6});
  S.text('x28',291,134,'× 28 Pre-Norm blocks (with residual arcs)',{a:'middle',fs:11.5,c:INK2});
  /* residual arcs over (norm1+Attn) and (norm2+SwiGLU) */
  S.curve('ra1',[[108,82],[108,48],[289,48],[289,78]],{c:'var(--s1)',w:1.6,dash:1});S.text('rp1',289,60,'+',{a:'middle',b:1,fs:12,c:'var(--s1)'});
  S.curve('ra2',[[290,82],[290,48],[474,48],[474,78]],{c:'var(--s1)',w:1.6,dash:1});S.text('rp2',474,60,'+',{a:'middle',b:1,fs:12,c:'var(--s1)'});
  nodes.forEach(([lbl,x,w],i)=>{const hi=on.includes(i);
   S.box('p'+i,x,64,w,38,{t:lbl,fs:12,f:hi?mix(1,45):'var(--surface2)',s:hi?ACT:'var(--line)',sw:hi?2:1});
   if(i){const px=nodes[i-1][1]+nodes[i-1][2];S.line('a'+i,px+2,83,x-3,83,{arr:1,c:'var(--ink2)',w:1.4})}})};
 const flow=(S,rows,y=204)=>rows.forEach(([t,sh,c],i)=>{const stepW=676/rows.length,bx=42+i*stepW,bw=stepW-30;
  S.box('f'+i,bx,y,bw,50,{t,fs:12.5,f:mix(c,34),s:`var(--s${c})`,sw:1.2});
  S.text('s'+i,bx+bw/2,y+68,sh,{a:'middle',fs:12,mono:1,c:INK2});
  if(i)S.line('fa'+i,bx-26,y+25,bx-4,y+25,{arr:1})});
 return[
 /* 1. Embedding */
 st(`Token ids become vectors of \`d_model = 1024\`. Every block receives and returns \`(${T}, 1024)\`, so 28 identical blocks stack cleanly before \`final_norm\` and the tied output head.`,['x = self.tok_emb(idx)','for blk in self.blocks'],S=>{pipe(S,[0]);flow(S,[[`${T} token ids`,`(${T})`,4],['tok_emb lookup\n(151,936 × 1024)',`(${T}, 1024)`,1],['28 × Block',`(${T}, 1024)`,3]])},false,{title:'Embedding',eq:'x = tok_emb(idx)  ∈  ℝ^(b × T × 1024)',dims:`T = ${T} · d_model = 1024 · L = 28`}),

 /* 2. Queries */
 st(`**Queries** use 16 heads × \`head_dim = 128\` = **2048**, twice \`d_model = 1024\`! In Qwen3, \`head_dim\` is configured independently rather than \`emb_dim // n_heads\`.`,['q = self.W_query(x).view'],S=>{pipe(S,[2]);flow(S,[['x',`(${T}, 1024)`,1],['W_query\n(1024 → 2048)',`(${T}, 2048)`,1],['split 16 heads',`(16, ${T}, 128)`,1]]);
  S.box('nt',110,308,540,42,{t:'Trap: H · d_head = 16 × 128 = 2048  ≠  d_model (1024)!  Merge with H·d_head before out_proj.',mono:1,fs:11.5,f:mix(2,18),s:TODO,sw:1.5,r:6})},false,{title:'Queries (2048)',eq:'Q = W_query(x).view(b, T, 16, 128).transpose(1, 2)',dims:`H = 16 · d_head = 128 · H·d_head = 2048`}),

 /* 3. Keys & Values + KV cache formula */
 st(`**Keys and values** use only **G = 8** KV groups (2 query heads per group). For \`T = ${T}\` tokens across 28 layers in bf16, the KV cache takes **${kvStr}**.`,['k = self.W_key(x).view','v = self.W_value(x).view'],S=>{pipe(S,[2]);flow(S,[['x',`(${T}, 1024)`,1],['W_key, W_value\n(1024 → 1024)',`(${T}, 1024)`,3],['split 8 groups',`(8, ${T}, 128)`,3]]);
  S.box('kv',66,306,628,46,{t:`KV cache = 28 layers × 2 (K,V) × 8 groups × 128 d_h × 2 B (bf16) × ${T} tok\n         = ${T===5?'573,440 B = 560 KiB':`${f(T*114688/1048576,1)} MiB`}   (112 KiB per token across all 28 layers)`,mono:1,fs:11.5,f:'var(--surface2)',s:ACT,sw:1.5,r:6})},false,{title:'K, V & cache',eq:`KV bytes = 28 · 2 · 8 · 128 · 2B · ${T} = ${kvStr}`,dims:`G = 8 · 112 KiB/tok · T = ${T}`}),

 /* 4. 3 parallel Q / K / V lanes merging (T, 2048) -> (T, 1024) */
 st('**Three parallel lanes inside Attention.** `Q` and `K` go through `QK-Norm` **then** `RoPE`; `V` skips both. `K` and `V` are cached at 8 groups before `×2` expansion, and `out_proj` maps `(T, 2048) → (T, 1024)`.',['q, k = self.q_norm(q), self.k_norm(k)','q, k = apply_rope(q, cos, sin, offset)','self.cache = (k, v)'],S=>{pipe(S,[2]);
  const bx=(id,x,y,w,t,c,fs=10.5)=>S.box(id,x,y,w,32,{t,fs,mono:1,f:mix(c,34),s:`var(--s${c})`,sw:1.2});
  /* Q lane y=166 */
  bx('q0',16,166,108,`Q (16,${T},128)`,1);S.line('qa1',126,182,138,182,{arr:1});
  bx('q1',140,166,58,'q_norm',5);S.line('qa2',200,182,212,182,{arr:1});
  bx('q2',214,166,72,'RoPE(off)',2);S.line('qa3',288,182,444,218,{arr:1});
  /* K lane y=214 */
  bx('k0',16,214,108,`K (8,${T},128)`,3);S.line('ka1',126,230,138,230,{arr:1});
  bx('k1',140,214,58,'k_norm',5);S.line('ka2',200,230,212,230,{arr:1});
  bx('k2',214,214,72,'RoPE(off)',2);S.line('ka3',288,230,300,230,{arr:1});
  bx('k3',302,214,52,'cache',4);S.line('ka4',356,230,368,230,{arr:1});
  bx('k4',370,214,54,'×2→16',3);S.line('ka5',426,230,444,230,{arr:1});
  /* V lane y=262 */
  bx('v0',16,262,108,`V (8,${T},128)`,4);S.line('va1',126,278,300,278,{arr:1});
  S.text('vsk',213,270,'skips norm & RoPE',{a:'middle',fs:10.5,c:INK2});
  bx('v3',302,262,52,'cache',4);S.line('va4',356,278,368,278,{arr:1});
  bx('v4',370,262,54,'×2→16',4);S.line('va5',426,278,444,242,{arr:1});
  /* Merge right: SDPA -> Concat -> out_proj */
  S.box('sd',446,204,66,52,{t:'SDPA\ncausal',fs:11,mono:1,b:1,f:mix(1,45),s:ACT,sw:1.5});
  S.line('sa1',514,230,528,230,{arr:1});
  S.box('co',530,204,94,52,{t:`Concat\n(${T},2048)`,fs:11,mono:1,f:mix(1,28),s:ACT,sw:1.2});
  S.line('sa2',626,230,640,230,{arr:1});
  S.box('op',642,204,98,52,{t:`out_proj\n(${T},1024)`,fs:11,mono:1,f:mix(3,34),s:GOOD,sw:1.5});
  S.box('pf',16,312,724,46,{t:'Order proof: RMSNorm applies diagonal gain Γ = diag(γ_1..γ_d).\nR_m(Γ x) ≠ Γ(R_m x) whenever γ_i ≠ γ_{i+64}  ⇒  QK-Norm MUST precede RoPE.',mono:1,fs:11.5,f:'var(--surface2)',s:TODO,sw:1.2,r:6})},false,{title:'Q/K/V lanes',eq:'QK-Norm → RoPE(offset) → cache(G=8) → repeat_interleave(2) → SDPA → out_proj',dims:`(${T}, 2048) → out_proj → (${T}, 1024)`,q:{prompt:'Why must `q_norm` and `k_norm` run BEFORE `apply_rope` instead of after?',options:['Per-channel RMSNorm scales γ_i do not commute with 2-D RoPE rotations (`R_m Γ ≠ Γ R_m`)','`apply_rope` changes tensor shape so RMSNorm would crash'],answer:0,why:'RoPE mixes pairs `(x_i, x_{i+64})`, so applying diagonal scales Γ after rotation distorts the rotated vectors unless γ_i == γ_{i+64}.'}}),

 /* 5. SwiGLU */
 st('**SwiGLU** expands each token from `1024` to `3072` (`3× d_model`) via `fc1` (`gate_proj`) and `fc2` (`up_proj`), gates elementwise, and projects back to `1024` via `fc3` (`down_proj`).',['return self.fc3(F.silu(self.fc1(x)) * self.fc2(x))'],S=>{pipe(S,[4]);flow(S,[['x',`(${T}, 1024)`,1],['SiLU(fc1) ⊙ fc2\ngate_proj × up_proj',`(${T}, 3072)`,4],['fc3 (down_proj)',`(${T}, 1024)`,1]])},false,{title:'SwiGLU MLP',eq:'MLP(x) = fc3(SiLU(fc1(x)) ⊙ fc2(x))',dims:`(${T}, 1024) → (${T}, 3072) → (${T}, 1024)`}),

 /* 6. Pre-Norm Residual Stream WITH norm1 & norm2 on the branches! */
 st('**Pre-Norm residual highway.** Both `norm1` and `norm2` sit **on the branches**, never on the main stream `x`. Each block adds a small residual correction while preserving a clean identity gradient path.',['x = x + self.att(self.norm1(x)','return x + self.ff(self.norm2(x))'],S=>{pipe(S,[1,2,3,4]);
  S.line('st',44,218,722,218,{w:5,c:'var(--s1)',arr:1});
  S.text('xs',44,198,'residual stream x  (T, 1024)',{b:1,fs:12.5,c:'var(--s1)'});
  [['norm1','Attn',118,3],['norm2','SwiGLU',412,4]].forEach(([nm,fn,x,c],i)=>{
   S.line('u'+i,x,218,x,286,{c:'var(--ink2)',w:1.8});S.line('u'+i+'h',x,286,x+18,286,{arr:1,c:'var(--ink2)',w:1.8});
   S.box('nb'+i,x+20,268,78,36,{t:nm,mono:1,fs:12.5,f:mix(5,32),s:'var(--s5)',sw:1.5});
   S.line('m'+i,x+100,286,x+122,286,{arr:1,c:'var(--ink2)',w:1.8});
   S.box('bb'+i,x+124,268,94,36,{t:fn,b:1,fs:12.5,f:mix(c,38),s:`var(--s${c})`,sw:1.5});
   S.line('d'+i+'h',x+220,286,x+242,286,{c:'var(--ink2)',w:1.8});S.line('d'+i,x+242,286,x+242,223,{arr:1,c:'var(--ink2)',w:1.8});
   S.dot('pl'+i,x+242,218,11,{f:'var(--surface)',s:'var(--s1)',sw:2,t:'+',b:1,fs:14})});
  S.text('nt',44,344,'Branches normalize locally (norm1, norm2); the highway stays unscaled across all 28 layers.',{fs:12.5,c:INK2})},false,{title:'Residual stream',eq:'x ← x + Attn(norm1(x));   x ← x + SwiGLU(norm2(x))',dims:'Pre-Norm · identity skip path across 28 blocks'}),

 /* 7. Final norm + tied output head */
 st('After block 28, **`final_norm`** normalises the stream once before projecting to `151,936` vocabulary logits using the **same weight matrix as `tok_emb`** (weight tying—no `lm_head.weight` exists in the checkpoint).',['self.out_head.weight = self.tok_emb.weight','return self.out_head(self.final_norm(x))'],S=>{pipe(S,[0,5,6]);flow(S,[['block 28 out',`(${T}, 1024)`,1],['final_norm',`(${T}, 1024)`,5],['@ tok_embᵀ\n(tied weights)',`(1024, 151,936)`,4],['logits',`(${T}, 151,936)`,1]])},false,{title:'Tied head',eq:'logits = final_norm(x) @ tok_emb.weightᵀ',dims:`(${T}, 1024) → (${T}, 151,936) · tied`}),

 /* 8. Parameter breakdown with exact formulas */
 st(`Count all parameters and you get **${f(tot/1e6,0)}M** (0.6B). SwiGLU holds the largest share (44%), followed by Attention (30%) and the tied 152K vocabulary table (26%).`,['self.blocks = nn.ModuleList(Block(cfg)'],S=>{
  S.text('t',44,34,`Where Qwen3 0.6B's ${f(tot/1e6,0)}M parameters live`,{b:1,fs:14});
  pc.forEach(([lbl,fm,v],i)=>{const y=72+i*72,bw=Math.max(4,v/tot*500);
   S.text('pl'+i,44,y,lbl,{b:1,fs:13});S.text('pf'+i,280,y,fm,{mono:1,fs:11.5,c:INK2});
   S.box('pb'+i,44,y+12,bw,24,{f:`var(--s${i+1})`});
   S.text('pn'+i,44+bw+10,y+24,`${f(v/1e6,v<1e6?2:0)}M  (${f(100*v/tot,v<1e6?2:0)}%)`,{b:1,fs:12.5,mono:1})})},false,{title:'Param count',eq:'Total = 156M (emb) + 176M (attn) + 264M (MLP) + 0.06M (norms) ≈ 596M',dims:'310 checkpoint tensors (out_head tied)'}),

 /* 9. Compact HF <-> local name_map table */
 st('Loading real weights is purely a bijection in **`name_map`**: map every local parameter name to its Hugging Face key, watch `fc1 ↔ gate_proj` (SiLU branch) vs `fc2 ↔ up_proj`, and omit the tied `out_head`.',['def name_map(n_layers)','names[f"blocks.{i}.{ours}"]'],S=>{
  S.text('t',36,30,'Checkpoint bijection: our names  ↔  Hugging Face keys',{b:1,fs:14});
  S.text('h1',40,58,'Our parameter name',{b:1,fs:12,c:ACT});S.text('h2',374,58,'Hugging Face safetensors key',{b:1,fs:12,c:GOOD});
  const rows=[
   ['tok_emb.weight','model.embed_tokens.weight',0],
   ['blocks.i.norm1.scale','model.layers.i.input_layernorm.weight',0],
   ['blocks.i.att.W_{query,key,value,out}','model.layers.i.self_attn.{q,k,v,o}_proj.weight',0],
   ['blocks.i.att.{q,k}_norm.scale','model.layers.i.self_attn.{q,k}_norm.weight',0],
   ['blocks.i.ff.fc1.weight  (SiLU!)', 'model.layers.i.mlp.gate_proj.weight',1],
   ['blocks.i.ff.fc2.weight  (linear)','model.layers.i.mlp.up_proj.weight',1],
   ['blocks.i.ff.fc3.weight','model.layers.i.mlp.down_proj.weight',0],
   ['blocks.i.norm2.scale','model.layers.i.post_attention_layernorm.weight',0],
   ['final_norm.scale  (out_head tied)','model.norm.weight  (no lm_head.weight)',0]];
  rows.forEach(([a,b,hot],i)=>{const y=74+i*31;
   S.box('na'+i,36,y,296,25,{t:a,mono:1,fs:11,f:hot?mix(2,24):'var(--surface2)',s:hot?TODO:'var(--line)',sw:hot?1.5:1});
   S.line('nr'+i,336,y+12,366,y+12,{arr:1,c:hot?TODO:'var(--ink2)'});
   S.box('nb'+i,370,y,358,25,{t:b,mono:1,fs:11,f:hot?mix(2,24):mix(3,16),s:hot?TODO:'var(--line)',sw:hot?1.5:1})})},false,{title:'HF name_map',eq:'name_map(28): 2 global + 28 × 11 layer tensors = 310 keys',dims:'fc1 = gate_proj (SiLU) · out_head omitted (tied)'})]}});
})();
