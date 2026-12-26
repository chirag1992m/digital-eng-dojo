/* Act 3: cheaper, longer, wider. */
(()=>{const{X,st,f,rng,rand,tr,dot,mm,soft,sum,range,mix,heat}=Explain;
const INK2='var(--ink2)',GOOD='var(--good)',BAD='var(--bad)',TODO='var(--todo)',ACT='var(--act)';

/* ---------- c1 ---------- */
X('c1_mla',{idea:'GQA shares keys between heads. MLA instead stores one short vector per token, the latent, and rebuilds the keys and values of all heads from it when they are needed.',
params:[{id:'L',label:'Latent size',kind:'range',options:[8,16,32,64],default:32}],
build({L}){
 const h=v=>v*.70,yb=258,bx=(S,id,x,y,w,hh,t,c,o={})=>S.box(id,x,y,w,hh,{t,fs:12.5,f:mix(c,40),...o});
 const tok=(S,n,lat,cx=322)=>range(n).forEach(i=>{
  bx(S,'x'+i,64+i*48,yb-h(192),36,h(192),i?'':'192',1);
  S.text('xl'+i,82+i*48,yb+16,'t'+i,{a:'middle',fs:12,c:INK2});
  if(lat){
   const ch=Math.max(6,h(L)),cy=yb-ch;
   bx(S,'c'+i,cx+i*48,cy,36,ch,L>=32&&!i?String(L):'',2);
   S.text('cl'+i,cx+i*48+18,yb+16,'t'+i,{a:'middle',fs:12,c:INK2});
   if(L<32&&!i)S.text('cnum',cx+18,cy-10,String(L),{a:'middle',b:1,fs:12,c:'var(--s2)'});
  }});
 const headCol=(S,prefix,x,y,w,hh,c,lbl)=>{
  bx(S,prefix,x,y,w,hh,'',c);
  [1,2,3].forEach(k=>S.line(`${prefix}_s${k}`,x+1,y+k*hh/4,x+w-1,y+k*hh/4,{c:'var(--surface)',w:1.5}));
  if(lbl)S.text(prefix+'_l',x+w/2,y+hh+13,lbl,{a:'middle',fs:11.5,c:INK2})};
 const ttl=(S,a,b)=>{S.text('t1',64,52,a,{b:1,fs:13.5});if(b)S.text('t2',322,52,b,{b:1,fs:13.5})};
 const rows=[
  ['Multi-head attention (8 heads)',768,'2(K,V) × 192 × 2B = 768 B'],
  ['GQA (8 heads, 2 KV groups)',192,'2(K,V) × 2 × 24 × 2B = 192 B'],
  [`MLA (latent L = ${L})`,L*2,`1 × ${L} × 2B = ${L*2} B  (${f(768/(L*2),1)}× smaller)`]
 ];
 return[
 st('Three tokens (`t0..t2`), each a vector of 192 numbers. Plain MHA would project each into a 192-dim key **and** a 192-dim value and cache both (768 bytes per token in fp16).',['queries = self._heads(self.W_query(x))'],S=>{
  ttl(S,'Tokens x   (3, 192)');tok(S,3,0);
  S.box('mha_note',290,126,390,124,{f:'var(--surface2)',s:'var(--line)',sw:1,r:8});
  S.text('mn1',310,152,'Plain MHA caches BOTH per token:',{b:1,fs:13});
  S.text('mn2',310,180,'K: 8 heads × 24 = 192  (384 B)',{mono:1,fs:12.5,c:INK2});
  S.text('mn3',310,204,'V: 8 heads × 24 = 192  (384 B)',{mono:1,fs:12.5,c:INK2});
  S.text('mn4',310,232,'Total = 2 × 192 × 2 B = 768 B / tok / layer',{b:1,fs:12.5,c:BAD});
 },false,{title:'Input tokens',eq:'x ∈ ℝ^(T × d_in)   ⇒   MHA caches K, V ∈ ℝ^(T × d_out)',dims:'T=3, d_in=192, H=8 heads, d_h=24'}),

 st(`\`W_DKV\` compresses each token into one shared **latent** of ${L} numbers. One latent feeds keys, values, and every head.`,['self.W_DKV = nn.Linear','latent = self.W_DKV(x)'],S=>{
  ttl(S,'Tokens x   (3, 192)',`Latents c   (3, ${L})`);tok(S,3,1);
  S.line('a',210,192,312,yb-Math.max(6,h(L))/2,{arr:1,w:2});
  S.pill('al',226,154,'W_DKV',{fs:12,s:'var(--s2)',c:'var(--ink)',b:1});
  S.text('ad',260,184,`192 → ${L}`,{a:'middle',mono:1,fs:11.5,c:INK2});
  S.pill('sh',322,296,`shape: (b, 3, ${L})`,{fs:11.5});
 },false,{title:'Down-project',eq:'c = x W_DKV',dims:`(b, 3, 192) @ (192, ${L}) → (b, 3, ${L})`}),

 st('Only the compressed latents `c` enter `self.cache_c`. Full keys and values are never stored in memory.',['latent = torch.cat([self.cache_c, latent]','self.cache_c = latent'],S=>{
  ttl(S,'Tokens x','Cached latents (self.cache_c)');tok(S,3,1);
  const top=Math.min(yb-Math.max(6,h(L))-24,202);
  S.box('ca',310,top,164,yb-top+30,{f:'none',s:TODO,sw:2,dash:1,r:6});
  S.pill('cap',310,top-28,`self.cache_c: ${L*2} B/tok`,{fs:11.5,s:TODO,c:TODO,b:1});
  S.text('cn',310,316,`K and V are NOT cached (${f(768/(L*2),1)}× smaller than MHA)`,{fs:12.5,c:INK2});
 },false,{title:'Cache latent',eq:'cache_c ← concat([cache_c, c], dim=1)',dims:`cache_c: (b, T=3, L=${L})  ·  ${L*2} B/tok`}),

 st('When attention needs keys and values, `W_UK` and `W_UV` up-project the **whole cached latent** and `_heads()` slices both into `H = 8` heads of `d_h = 24`. They are used once and discarded.',['keys = self._heads(self.W_UK(latent))','values = self._heads(self.W_UV(latent))'],S=>{
  const ch=Math.max(6,h(L)),cy=194-ch/2;
  S.text('ct',46,120,`self.cache_c (3, ${L})`,{b:1,fs:13});
  S.box('ca',36,136,162,116,{f:'none',s:TODO,sw:1.5,dash:1,r:6});
  range(3).forEach(i=>{
   bx(S,'c'+i,48+i*48,cy,34,ch,L>=32&&!i?String(L):'',2);
   if(L<32&&!i)S.text('cnum',65,cy-10,String(L),{a:'middle',b:1,fs:11.5,c:'var(--s2)'});
   S.text('cl'+i,65+i*48,238,'t'+i,{a:'middle',fs:11.5,c:INK2});
  });
  S.line('ak',202,174,332,108,{arr:1,w:2,c:'var(--s3)'});
  S.pill('akl',226,104,'W_UK',{fs:12,s:'var(--s3)',c:'var(--ink)',b:1});
  S.line('av',202,212,332,276,{arr:1,w:2,c:'var(--s4)'});
  S.pill('avl',226,252,'W_UV',{fs:12,s:'var(--s4)',c:'var(--ink)',b:1});
  S.text('kt',342,36,'Keys K (sliced into 8 heads)',{b:1,fs:13});
  range(3).forEach(i=>headCol(S,'k'+i,342+i*42,50,32,116,3,'t'+i));
  S.text('kh',478,108,'← 8 heads × 24\n(b, 8, 3, 24)',{fs:11.5,mono:1,c:INK2});
  S.text('vt',342,202,'Values V (sliced into 8 heads)',{b:1,fs:13});
  range(3).forEach(i=>headCol(S,'v'+i,342+i*42,216,32,116,4,'t'+i));
  S.text('vh',478,274,'← 8 heads × 24\n(b, 8, 3, 24)',{fs:11.5,mono:1,c:INK2});
 },false,{title:'Up-project K, V',eq:'K = heads(c W_UK),   V = heads(c W_UV)',dims:`c: (b, 3, ${L}) → K, V: (b, H=8, 3, d_h=24)`}),

 st('From here it is ordinary multi-head attention: each head of the new query `Q` attends across all cached keys and values at full `d_h = 24` width.',['F.scaled_dot_product_attention(queries, keys'],S=>{
  S.text('qt',106,66,'Query Q',{b:1,fs:13});
  headCol(S,'q',106,84,34,148,1,'t2');
  S.text('qsh',123,262,'(b,8,1,24)',{a:'middle',mono:1,fs:11,c:INK2});
  S.line('a',150,158,266,158,{arr:1,w:2});
  S.text('al',208,142,'Q Kᵀ / √24',{a:'middle',mono:1,fs:12});
  S.text('kt',276,66,'Keys K (rebuilt)',{b:1,fs:13});
  range(3).forEach(i=>headCol(S,'k'+i,276+i*42,84,32,148,3,'t'+i));
  S.text('ksh',334,262,'(b,8,3,24)',{a:'middle',mono:1,fs:11,c:INK2});
  S.line('b',404,158,518,158,{arr:1,w:2});
  S.text('bl',461,142,'softmax @ V',{a:'middle',mono:1,fs:12});
  S.text('vt',528,66,'Values V (rebuilt)',{b:1,fs:13});
  range(3).forEach(i=>headCol(S,'v'+i,528+i*42,84,32,148,4,'t'+i));
  S.text('vsh',586,262,'(b,8,3,24)',{a:'middle',mono:1,fs:11,c:INK2});
  [0,1,2,3].forEach(h0=>S.text('hl'+h0,96,102+h0*37,`h${h0*2}..${h0*2+1}`,{a:'end',fs:11,mono:1,c:INK2}));
  S.pill('nt',96,308,'Every head attends in full d_h = 24; K and V are discarded after this step',{fs:12});
 },false,{title:'Head attention',eq:'Attn_h = softmax(Q_h K_hᵀ / √d_h) V_h',dims:'Q: (b, 8, 1, 24) · K, V: (b, 8, 3, 24)'}),

 st(`Per token and layer in fp16 (2 B/number): MHA stores 768 B, GQA (2 groups) stores 192 B, and MLA stores only **${L*2} B** (${f(768/(L*2),1)}× smaller than MHA).`,['def v3_cache_bytes'],S=>{
  S.text('t',50,44,'KV cache per token per layer (width 192, fp16 = 2 B)',{b:1,fs:14});
  rows.forEach(([t,v,eqt],i)=>{
   const bw=Math.max(4,v/768*390);
   S.text('rl'+i,50,92+i*82,t,{b:i===2?1:0,fs:13});
   S.box('rb'+i,50,108+i*82,bw,28,{f:`var(--s${i+1})`,r:3});
   S.text('rn'+i,50+bw+12,122+i*82,eqt,{mono:1,b:i===2?1:0,fs:12,c:i===2?'var(--ink)':INK2});
  });
 },false,{title:'Byte budget',eq:'MHA = 2·d_out·2B   |   GQA = 2·G·d_h·2B   |   MLA = L·2B',dims:`d_out=192, H=8, G=2, L=${L}  ·  ${f(768/(L*2),1)}× vs MHA`}),

 st('**Decoupled RoPE in DeepSeek V3.** RoPE rotates keys by position `R_s`, which does not commute with `W_UK` and would block absorbing `W_UK` into `W_Q`. V3 caches a tiny 64-dim positional key beside the 512-dim latent: **68.6 KiB** vs **3,904 KiB** for plain MHA (56.9× smaller).',['return n_layers * (latent_dim + rope_dim)'],S=>{
  S.text('t',44,28,'DeepSeek V3 cache per token (61 layers, 128 heads × 128)',{b:1,fs:13.5});
  S.box('l',44,48,430,38,{t:'latent c: 512  (content for all 128 heads)',fs:12.5,f:mix(2,40),s:TODO,sw:1.5});
  S.box('r',480,48,74,38,{t:'k_R: 64',fs:12.5,f:mix(5,45),s:TODO,sw:1.5});
  S.text('v3m',44,106,'V3 MLA:    61 × (512 + 64) × 2 B      =    70,272 B =   68.6 KiB / tok',{mono:1,b:1,fs:12,c:GOOD});
  S.text('mham',44,128,'Plain MHA: 61 × 2 × 128 × 128 × 2 B = 3,997,696 B = 3,904.0 KiB / tok  (56.9× larger)',{mono:1,fs:12,c:INK2});
  S.line('div',44,152,716,152,{c:'var(--line)'});
  S.text('dt',44,174,'Decoupled RoPE path (keeps content latent absorbable):',{b:1,fs:13});
  S.box('dx',44,234,54,44,{t:'x_s',mono:1,fs:13,f:mix(1,35)});
  S.line('du1',98,246,144,218,{arr:1});S.box('dwk',148,200,72,34,{t:'W_DKV',mono:1,fs:12,f:mix(2,30)});
  S.line('du2',220,217,254,217,{arr:1});S.box('dc',258,200,96,34,{t:'c (512) ★',mono:1,fs:12,f:mix(2,45),s:TODO,sw:1.5});
  S.line('du3',354,217,392,217,{arr:1});S.box('duk',396,200,118,34,{t:'W_UK → K_nope',mono:1,fs:11.5,f:mix(3,35)});
  S.line('dl1',98,266,144,296,{arr:1});S.box('dwr',148,280,72,34,{t:'W_KR',mono:1,fs:12,f:mix(5,30)});
  S.line('dl2',220,297,254,297,{arr:1});S.box('dro',258,280,96,34,{t:'RoPE(pos)',mono:1,fs:12,f:mix(5,35)});
  S.line('dl3',354,297,392,297,{arr:1});S.box('dkr',396,280,118,34,{t:'k_R (64) ★',mono:1,fs:12,f:mix(5,45),s:TODO,sw:1.5});
  S.line('dm1',514,217,560,246,{arr:1});S.line('dm2',514,297,560,268,{arr:1});
  S.box('dcat',564,230,152,54,{t:'K_h = [K_nope ; k_R]\n(cached items = ★)',fs:11.5,mono:1,f:mix(4,35)});
  S.text('dn',44,348,'Without R_s between c and W_UK, q(c W_UK)ᵀ = (q W_UKᵀ) cᵀ absorbs W_UK into W_Q.',{fs:12,c:INK2});
 },false,{title:'Decoupled RoPE',eq:'v3_bytes = L_layers × (d_c + d_rope) × 2 B = 68.6 KiB',dims:'L=61, H=128, d_h=128, d_c=512, d_rope=64',
  q:{prompt:'Why does DeepSeek V3 cache a separate 64-dim RoPE key instead of applying RoPE inside the shared latent?',options:['Position-dependent RoPE does not commute with `W_UK`, which would block matrix absorption into `W_Q`','RoPE only works on 64-dim vectors and fails on 512 dims'],answer:0,why:'Because `R_s` varies with position `s`, `W_UK` cannot fold across `R_s` into `W_Q`. Decoupling RoPE keeps the 512-dim content latent absorbable.'}})]}});

/* ---------- MoE, shared by c2 and c7 ---------- */
const moe=skew=>{const N=4,K=2,Tk=['the','cat','sat','on','a','mat'],r=rng(23),scores=rand(r,6,N,1.6).map(a=>a.map((v,e)=>+(v+(e===1?skew:0)).toFixed(1)+e*.001)),top=scores.map(a=>range(N).sort((x,y)=>a[y]-a[x]).slice(0,K)),prob=scores.map((a,i)=>soft(top[i].map(e=>a[e]))),load=range(N).map(e=>sum(top.map(t=>+t.includes(e)))/(6*K)),full=scores.map(a=>soft(a)),imp=range(N).map(e=>sum(full.map(a=>a[e]))/6);return{N,K,Tk,scores,top,prob,load,imp,full,aux:N*sum(load.map((l,e)=>l*imp[e]))}};
const ex=e=>576,ey=e=>64+e*72;
const moeDraw=m=>{const o={cw:50,ch:31,rl:m.Tk,cl:range(m.N).map(e=>'E'+(e+1)),rt:'Tokens ↓',ct:'Experts →',fs:12};const at=(i,j)=>[68+j*54,84+i*35];
 return{grid:(S,A,t,k,sh='(6, 4)')=>{S.mat('g',0,0,A,{...o,pos:at,title:t,tx:68,ty:34,shape:sh,t:(v,i,j)=>k&&!m.top[i].includes(j)?'':f(v,k===2?2:1),f:(v,i,j)=>k&&!m.top[i].includes(j)?'var(--surface2)':mix(j+1,40)})},
 experts:(S,lab,only)=>range(m.N).forEach(e=>S.box('e'+e,ex(e),ey(e),134,50,{t:lab?lab(e):'Expert '+(e+1),fs:12.5,f:mix(e+1,only===undefined||only===e?42:14),o:only===undefined||only===e?1:.45})),
 wires:(S,only)=>m.top.forEach((t,i)=>t.forEach((e,s)=>{if(only===undefined||only===e)S.line(`w${i}_${s}`,286,99+i*35,ex(e)-6,ey(e)+25,{c:`var(--s${e+1})`,w:.8+3.5*m.prob[i][s],arr:1})}))}};

X('c2_moe',{idea:'A mixture of experts has many feed-forward layers and sends each token to only a few. The model can store more knowledge without computing more per token.',
params:[{id:'bias',label:'Router',kind:'toggle',options:['fresh','favours expert 2'],default:'fresh'}],
build({bias}){
 const m=moe(bias==='fresh'?0:3.4),d=moeDraw(m),hot=m.load.indexOf(Math.max(...m.load));
 const winMat=m.full.map((a,i)=>a.map((_,e)=>m.top[i].includes(e)?m.prob[i][m.top[i].indexOf(e)]:0));
 const hotRows=range(6).filter(i=>m.top[i].includes(hot));
 const catTop=m.top[1],catFullSum=m.full[1][catTop[0]]+m.full[1][catTop[1]];
 return[
 st('Six tokens and four experts (`E1..E4`). The router `self.gate` is one linear projection giving every token a logit score for every expert.',['scores = self.gate(x_flat)'],S=>{
  d.grid(S,m.scores,'Router scores',0,'scores: (6, 4)');
  S.box('info',340,118,360,126,{f:'var(--surface2)',s:'var(--line)',sw:1,r:8});
  S.text('i1',360,148,'Router projection:',{b:1,fs:13});
  S.text('i2',360,178,'x_flat (6, d) @ W_gate (d, 4) → (6, 4)',{mono:1,fs:12.5});
  S.text('i3',360,210,'Stored params grow with N=4 experts.\nCompute per token grows only with top_k=2.',{fs:12.5,c:INK2});
 },false,{title:'Router scores',eq:'scores = x_flat W_gate',dims:'M = B·T = 6 tokens, N = 4 experts, top_k = 2'}),

 st('Each token keeps only its `top_k = 2` highest-scoring experts. The remaining experts do zero work for that token.',['scores.topk(self.top_k, dim=-1)'],S=>{
  d.grid(S,m.scores,'Top 2 winners per token',1,'topk_idx, topk_scores: (6, 2)');
  S.pill('p1',356,144,'12 active token-slots (6 tokens × 2)',{fs:12.5,s:'var(--line)'});
  S.text('p2',356,192,'Dropped entries are never dispatched\nand never multiplied by expert weights.',{fs:12.5,c:INK2});
 },false,{title:'Pick top-k',eq:'topk_scores, topk_idx = topk(scores, k=2, dim=−1)',dims:'topk_idx, topk_scores: (6, 2)  ·  12 active slots'}),

 st('**Top-k first, then softmax** over the 2 winners only — so every row sums to 1.00. Taking full softmax *before* top-k drops probability mass and shrinks the token output.',['topk_probs = topk_scores.softmax(dim=-1)'],S=>{
  d.grid(S,winMat,'Routing weights (winners only)',2,'topk_probs: (6, 2), row sum = 1');
  S.box('cmp',330,44,394,282,{f:'var(--surface2)',s:'var(--line)',sw:1,r:8});
  S.text('ct',348,70,'Row 1 ("cat") — order matters:',{b:1,fs:13});
  S.text('cs',348,96,`raw scores: [${m.scores[1].map(v=>f(v,1)).join(', ')}]`,{mono:1,fs:12,c:INK2});
  S.box('okb',348,118,358,86,{f:mix(3,18),s:GOOD,sw:1.5,r:6});
  S.text('ok1',362,140,'✓ Right: topk → softmax (winners only)',{b:1,fs:12.5,c:GOOD});
  S.text('ok2',362,164,`E${catTop[0]+1}: ${f(m.prob[1][0],2)}   +   E${catTop[1]+1}: ${f(m.prob[1][1],2)}`,{mono:1,fs:12.5});
  S.text('ok3',362,188,'sum = 1.00  (preserves token scale)',{mono:1,b:1,fs:12,c:GOOD});
  S.box('bdb',348,220,358,88,{f:mix(8,14),s:BAD,sw:1.5,r:6});
  S.text('bd1',362,242,'✗ Wrong: softmax → topk (full softmax first)',{b:1,fs:12.5,c:BAD});
  S.text('bd2',362,266,`E${catTop[0]+1}: ${f(m.full[1][catTop[0]],2)}   +   E${catTop[1]+1}: ${f(m.full[1][catTop[1]],2)}`,{mono:1,fs:12.5});
  S.text('bd3',362,290,`sum = ${f(catFullSum,2)} < 1  (token shrinks!)`,{mono:1,b:1,fs:12,c:BAD});
 },false,{title:'Top-k → softmax',eq:'topk_probs = softmax(topk_scores, dim=−1)',dims:`"cat" sum = 1.00  vs  ${f(catFullSum,2)} if softmax first`}),

 st('**Dispatch.** Every token is routed to its two chosen experts. Line thickness reflects the routing weight `topk_probs[row, slot]`.',['for e in range(self.num_experts)','(topk_idx == e).nonzero'],S=>{
  d.grid(S,winMat,'Routing weights',2,'(6, 4)');d.wires(S);d.experts(S);
 },false,{title:'Dispatch',eq:'rows, slots = (topk_idx == e).nonzero(as_tuple=True)',dims:'each token dispatched to k=2 of N=4 experts'}),

 st(`The loop runs over **experts**, not tokens. Expert E${hot+1} gathers its ${hotRows.length} assigned rows \`x_flat[rows]\` into one dense batch and runs one batched SwiGLU matmul on the GPU.`,['h = x_flat[rows]','self.fc3[e](F.silu('],S=>{
  d.grid(S,winMat,'Routing weights',2,'(6, 4)');
  d.experts(S,e=>e===hot?`E${e+1}: SwiGLU\n(${hotRows.length}, d)`:`E${e+1} waiting`,hot);
  S.text('gt',338,48,`Gathered batch x_flat[rows]`,{b:1,fs:12.5});
  S.text('gr',338,68,`rows = [${hotRows.join(', ')}]`,{mono:1,fs:11.5,c:INK2});
  hotRows.forEach((ri,k)=>{
   const gy=88+k*36;
   S.line('gw'+k,286,99+ri*35,342,gy+14,{c:`var(--s${hot+1})`,w:1.5,arr:1});
   S.box('gb'+k,348,gy,132,28,{t:`x[${ri}] "${m.Tk[ri]}"`,mono:1,fs:12,f:mix(hot+1,38)});
  });
  const midY=88+(hotRows.length*36-8)/2;
  S.line('gout',486,midY,ex(hot)-8,ey(hot)+25,{c:`var(--s${hot+1})`,w:3,arr:1});
  S.pill('gsh',348,88+hotRows.length*36+12,`h: (${hotRows.length}, d)`,{fs:11.5,s:`var(--s${hot+1})`});
 },false,{title:'Gather & batch',eq:'h = x_flat[rows]  →  fc3[e](silu(fc1[e](h)) * fc2[e](h))',dims:`E${hot+1}: rows (${hotRows.length},), slots (${hotRows.length},)  ·  h: (${hotRows.length}, d)`}),

 st('Every token gets back the weighted **sum** of its `k = 2` expert outputs. `out.index_add_(0, rows, ...)` adds each expert’s contribution into its row without overwriting the other.',['out.index_add_(0, rows'],S=>{
  S.text('gt',64,42,'Combining outputs for row 1 ("cat")',{b:1,fs:14});
  const t=m.top[1],p=m.prob[1];
  t.forEach((e,s)=>{
   S.box('e'+e,76,104+s*104,140,54,{t:`Expert E${e+1}\n(h_e)`,fs:13,f:mix(e+1,40)});
   S.text('m'+s,258,131+s*104,'× '+f(p[s],2),{b:1,mono:1,fs:13.5});
   S.line('w1_'+s,300,131+s*104,394,180,{arr:1,w:1+3.5*p[s],c:`var(--s${e+1})`});
  });
  S.box('plus',398,162,36,36,{r:18,t:'+',b:1,fs:18,f:mix(3,30),s:GOOD,sw:2});
  S.line('po',434,180,484,180,{arr:1,w:2.5,c:GOOD});
  S.box('o',490,152,186,56,{t:'out[1] ("cat")\nweighted sum',fs:13,f:mix(1,28)});
  S.pill('ia',108,278,'out.index_add_(0, rows, (h * topk_probs[rows, slots, None]).to(out.dtype))',{fs:11.5});
 },false,{title:'Weighted sum',eq:'out[row] += p_{row,s} · Expert_e(x_row)',dims:'out: (6, d)  ·  index_add_ sums k=2 experts per token'}),

 st(`**Load \`f_i\`** is each expert’s share of the 12 token slots. Fair share is \`1/N = 25%\`, and no single expert can exceed \`1/k = 50%\` because each token picks 2 distinct experts. Expert E${hot+1} holds **${f(100*m.load[hot],0)}%**. ${bias==='fresh'?'Toggle Router above to see a skewed router.':'With no balancing loss this rich-get-richer skew compounds.'}`,['load = F.one_hot(topk_idx'],S=>{
  S.bars('l',120,282,m.load.map(v=>100*v),{w:76,g:30,h:190,max:55,l:range(4).map(e=>'E'+(e+1)),t:v=>f(v,0)+'%',f:(_,e)=>`var(--s${e+1})`,title:'Load f_i: share of 12 token-slots',ty:38,yt:[[0,'0%'],[25,'25%'],[50,'50%']]});
  const yFair=282-25/55*190,yCap=282-50/55*190;
  S.line('fair',114,yFair,530,yFair,{dash:1,c:TODO,w:1.8});S.text('ft',538,yFair,'25% fair share (1/N)',{fs:12.5,b:1,c:TODO});
  S.line('cap',114,yCap,530,yCap,{dash:1,c:BAD,w:1.8});S.text('ct',538,yCap,'50% slot cap (1/k)',{fs:12.5,b:1,c:BAD});
 },false,{title:'Load f_i',eq:'f_i = (slots choosing E_i) / (M · k)   ≤   1/k = 50%',dims:`N=4, k=2, M·k=12 slots  ·  max E${hot+1} = ${f(100*m.load[hot],0)}%`}),

 st('**Importance `P_i` uses FULL softmax** over all 4 experts (unlike routing’s top-2 softmax), then averages each column across tokens. Because softmax is differentiable everywhere, gradients flow back to `self.gate` even for unpicked experts.',['importance = scores.float().softmax'],S=>{
  S.mat('fs',68,84,m.full,{cw:50,ch:31,g:4,rl:m.Tk,cl:range(4).map(e=>'E'+(e+1)),rt:'Tokens ↓',ct:'ALL N=4 experts →',title:'Full softmax(scores) — every row sums to 1',tx:68,ty:34,shape:'(6, 4)  grad flows through every cell',t:v=>f(v,2),f:(v,i,j)=>mix(j+1,12+v*70)});
  S.line('ma',306,192,382,192,{arr:1,w:2.5,c:GOOD});
  S.text('ml',344,174,'column\nmean',{a:'middle',fs:12,b:1,c:GOOD});
  S.bars('imp',420,282,m.imp,{w:54,g:18,h:170,max:.65,l:range(4).map(e=>'E'+(e+1)),t:v=>f(v,2),f:(_,e)=>`var(--s${e+1})`,title:'Importance P_i = mean_t softmax(scores)_i',ty:62,yt:[[0,'0'],[0.25,'.25'],[0.5,'.50']]});
 },false,{title:'Importance P_i',eq:'P_i = (1 / M) Σ_t softmax(scores_t)_i   [full softmax]',dims:'full softmax (6, 4) → column mean P: (4,)  (grad flows)'}),

 st(`**Balancing loss:** \`N × Σ (load_i × imp_i) = ${f(m.aux,2)}\` (minimum \`1.00\` when uniform). \`load\` is a discrete count with zero gradient, so the push on the router travels solely through \`importance\`.`,['importance = scores.float().softmax','self.aux_loss = self.num_experts'],S=>{
  S.bars('l',64,258,m.load,{w:36,g:10,h:140,max:.6,t:v=>f(v,2),f:(_,e)=>`var(--s${e+1})`,title:'load f_i (no grad)',ty:60,l:range(4).map(e=>'E'+(e+1)),yt:[[0,'0'],[0.25,'.25'],[0.5,'.5']]});
  S.text('x',256,194,'×',{a:'middle',b:1,fs:20});
  S.bars('i',284,258,m.imp,{w:36,g:10,h:140,max:.6,t:v=>f(v,2),f:(_,e)=>`var(--s${e+1})`,title:'imp P_i (grad flows)',ty:60,l:range(4).map(e=>'E'+(e+1))});
  S.text('eq',476,194,'=',{a:'middle',b:1,fs:20});
  S.box('prod',500,66,236,226,{f:'var(--surface2)',s:'var(--line)',sw:1,r:8});
  S.text('pt',516,90,'f_i × P_i products:',{b:1,fs:13});
  range(4).forEach(e=>S.text('pr'+e,516,120+e*26,`E${e+1}: ${f(m.load[e],2)} × ${f(m.imp[e],2)} = ${f(m.load[e]*m.imp[e],3)}`,{mono:1,fs:12.5,c:`var(--s${e+1})`}));
  const sm=sum(m.load.map((l,e)=>l*m.imp[e]));
  S.line('pdiv',514,226,722,226,{c:'var(--line)'});
  S.text('psum',516,246,`Σ = ${f(sm,3)}`,{mono:1,fs:12.5,c:INK2});
  S.text('paux',516,272,`4 × Σ = ${f(m.aux,2)}`,{mono:1,b:1,fs:14,c:m.aux<1.15?GOOD:BAD});
 },false,{title:'Balancing loss',eq:`L_aux = N · Σ (f_i · P_i) = 4 × ${f(sum(m.load.map((l,e)=>l*m.imp[e])),3)} = ${f(m.aux,2)}`,dims:`uniform min = 1.00  ·  current = ${f(m.aux,2)}`,
  q:{prompt:'Which factor carries the gradient back to the router weights?',options:['`load` (hard token counts)','`importance` (mean full-softmax probabilities)','Both equally'],answer:1,why:'`topk` counts are discrete and have zero gradient, so only `importance` pushes the router.'}})]}});

/* ---------- c3 ---------- */
X('c3_window',{idea:'Most of what a token needs is close by. Window layers look at the last few tokens only, and a full layer now and then takes care of the rest.',
params:[{id:'w',label:'Window',kind:'toggle',options:[2,3,4],default:3},{id:'r',label:'Window layers per global layer',kind:'toggle',options:[1,2,5],default:2}],
build({w,r}){
 const T=8,see=(i,j)=>j<=i&&i-j<w,o={cw:35,ch:27,g:3};
 const mat=(S,fn,t,mark,note)=>{
  S.mat('M',114,76,range(T).map(i=>range(T).map(j=>i-j)),{...o,title:t,tx:114,ty:30,rt:'Queries ↓',ct:'Keys →',shape:'(8, 8)   cell = dist = q_pos − k_pos',t:v=>v>=0?v:'',f:(v,i,j)=>fn(i,j)?mix(1,45):'var(--surface2)',o:(v,i,j)=>v<0?.35:1,rl:range(T).map(i=>'t'+i),cl:range(T).map(j=>'t'+j),s:mark});
  S.legend('lg',468,94,[[mix(1,45),'allowed (True)'],['var(--surface2)','blocked (False)']],{dir:'v',stepY:26});
  if(note)S.text('nt',468,176,note,{fs:13,c:INK2});
 };
 const reach=n=>Math.min(12,(w-1)*n+1);
 const stack=(S,win=w)=>{
  const L=range(6),g=i=>(i+1)%(r+1)===0;
  S.text('t',56,28,'Six layers (0-based idx 0..5, bottom to top)',{b:1,fs:13.5});
  L.forEach(i=>S.box('ly'+i,56,304-i*46,240,38,{t:`idx ${i}: ${g(i)?'global':`window ${win}`}`,mono:1,fs:12.5,f:mix(g(i)?2:1,40)}));
 };
 const nGlob=Math.floor(6/(r+1)),nLoc=6-nGlob,ratio=6*32000/(nLoc*1023+nGlob*32000);
 return[
 st('Rows are queries, columns are keys. Each cell is the **distance** `dist = q_pos − k_pos`. A global causal layer allows every `dist ≥ 0`.',['dist = q_pos - k_pos','mask = dist >= 0'],S=>mat(S,(i,j)=>j<=i,'Global causal mask',undefined,'SDPA mask:\nTrue = attend\nFalse = mask out'),false,{title:'Global causal',eq:'dist = q_pos − k_pos,   mask = (dist ≥ 0)',dims:'T=8, window=None (global)'}),

 st(`A sliding window adds \`dist < ${w}\`: each token attends to itself and the ${w-1} token${w>2?'s':''} before it. The causal triangle shrinks into a band of width ${w}.`,['mask = mask & (dist < self.window)'],S=>mat(S,see,`Sliding window W = ${w}`,undefined,`Window W = ${w}:\nself (dist = 0)\n+ ${w-1} prior token${w>2?'s':''}`),false,{title:'Band mask',eq:`mask = (dist ≥ 0) & (dist < ${w})`,dims:`T=8, window W=${w}  (self + ${w-1} prior)`}),

 st(`At decode step \`t7\`, the query reads only \`${range(w).map(i=>'t'+(8-w+i)).join(', ')}\`. Earlier tokens \`t0..t${7-w}\` can never be queried again by \`t8, t9, ...\`.`,['dist = q_pos - k_pos'],S=>mat(S,see,'Active keys for query t7',(v,i,j)=>i===7&&see(i,j)?TODO:undefined,`t7 reads ${w} keys:\n${range(w).map(i=>'t'+(8-w+i)).join(', ')}\n\nt0..t${7-w} will never\nbe needed again.`),false,{title:'Decode step t7',eq:`q_pos = 7  →  valid k_pos ∈ [${8-w}, 7]`,dims:`active = ${w} of 8  ·  evictable = ${8-w}`}),

 st(`So the rolling cache drops old entries and retains only the last **\`W − 1 = ${w-1}\`** keys. When \`t8\` arrives next, it appends itself and sees \`(${w-1}) + 1 = ${w}\` keys.`,['keep = k.shape[2] if self.window is None','k[:, :, start:], v[:, :, start:]'],S=>{
  S.text('t',70,48,'Global layer cache (grows forever)',{b:1,fs:13.5});
  range(T).forEach(j=>S.box('a'+j,70+j*74,66,64,38,{t:'t'+j,fs:13,f:mix(2,40)}));
  S.text('t2',70,152,`Window W = ${w} cache (trimmed after step t7)`,{b:1,fs:13.5});
  range(T).forEach(j=>{
   const keep=j>=T-w+1;
   S.box('b'+j,70+j*74,170,64,38,{t:'t'+j,fs:13,f:keep?mix(1,45):'var(--surface2)',o:keep?1:.4,dash:!keep,s:keep?ACT:'var(--line)'});
   S.text('bl'+j,102+j*74,222,keep?'keep':'evict',{a:'middle',fs:11.5,c:keep?ACT:INK2});
  });
  S.pill('kp',70,264,`Stored: last W − 1 = ${w-1} entries  (t${9-w}${w>2?'..t7':''})`,{fs:12.5,s:ACT,c:'var(--ink)',b:1});
  S.text('n',70,310,`Next token t8 appends itself → (${w-1} cached) + (1 new) = ${w} total keys.`,{fs:13,c:INK2});
 },false,{title:'Trim to W−1',eq:`keep = W − 1 = ${w-1},   cache ← k[:, :, −keep:]`,dims:`global: 8 entries  vs  window: ${w-1} entries`,
  q:{prompt:'For a sliding window of size `W = 4`, how many old keys should the KV cache keep after each decode step?',options:['`W = 4` keys','`W − 1 = 3` keys','`W + 1 = 5` keys'],answer:1,why:'The next incoming token appends itself before attention runs, so retaining `W − 1` old entries gives `(W − 1) + 1 = W` keys.'}}),

 st(`**Re-indexed decode.** After eviction, cache index \`0\` holds text token \`t${9-w}\`, NOT \`t0\`. When a 2-token chunk \`[t8, t9]\` arrives, \`k\` has length \`total = ${w+1}\`. Building \`q_pos = [${w-1}, ${w}]\` and \`k_pos = [0..${w}]\` from \`total\` keeps \`dist = q_pos − k_pos\` exact.`,['q_pos = torch.arange(total - num_tokens','k_pos = torch.arange(total'],S=>{
  const tot=w+1,toks=range(tot).map(j=>'t'+(9-w+j));
  S.text('t',54,32,`Chunk decode [t8, t9] after eviction (cached=${w-1}, new=2 → total=${tot})`,{b:1,fs:13.5});
  S.text('kl',54,68,'Concatenated keys k  (local k_pos vs original text token):',{fs:12.5,c:INK2});
  toks.forEach((tk,j)=>{
   const isNew=j>=w-1,bx0=54+j*92;
   S.box('ck'+j,bx0,86,82,46,{t:`${tk}\nk_pos=${j}`,mono:1,fs:11.5,f:mix(isNew?3:1,40),s:isNew?GOOD:ACT});
   S.text('ct'+j,bx0+41,146,isNew?'new':'cached',{a:'middle',fs:11,c:isNew?GOOD:INK2});
  });
  const dists=[w-1,w].map(qp=>range(tot).map(kp=>qp-kp));
  S.mat('dm',142,216,dists,{cw:66,ch:34,g:4,rl:[`t8 (q=${w-1})`,`t9 (q=${w})`],cl:range(tot).map(j=>`k=${j} (${toks[j]})`),rt:'Queries ↓',ct:'Local key index →',title:'Relative distance matrix: dist = q_pos − k_pos',tx:142,ty:172,shape:`mask = (0 ≤ dist < ${w})   — works regardless of evicted prefix!`,
   t:v=>`${v} ${v>=0&&v<w?'✓':'✗'}`,f:v=>v>=0&&v<w?mix(1,45):'var(--surface2)',s:v=>v>=w?BAD:v<0?'var(--line)':undefined});
 },false,{title:'Re-indexed decode',eq:`q_pos = [${w-1}, ${w}],  k_pos = [0..${w}],  0 ≤ q_pos − k_pos < ${w}`,dims:`cached=${w-1} + new=2 → total=${w+1}  (local 0 = text t${9-w})`}),

 st(`Stacking \`L = 3\` window layers grows the receptive field linearly: \`1 + L·(W − 1) = ${1+3*(w-1)}\` tokens. Information can hop across layers, though exact multi-hop recall still degrades.`,['if self.window is not None'],S=>{
  S.text('t',50,28,`Receptive field of t11 across 3 window layers (W = ${w})`,{b:1,fs:13.5});
  const rowNames=['tokens','layer 0','layer 1','layer 2'];
  range(4).forEach(l=>{
   const yy=276-l*60,rc=reach(3-l);
   S.text('ll'+l,80,yy+17,rowNames[l],{a:'end',fs:12,c:INK2});
   range(12).forEach(j=>S.box(`h${l}_${j}`,90+j*46,yy,42,34,{f:11-j<rc?mix(1,22+l*16):'var(--surface2)'}));
   S.text('rc'+l,652,yy+17,`reach = ${rc}`,{mono:1,b:l===0?1:0,fs:12,c:l===0?ACT:INK2});
  });
  range(12).forEach(j=>S.text('tk'+j,111+j*46,326,'t'+j,{a:'middle',mono:1,fs:11.5,c:INK2}));
  range(3).forEach(l=>{
   const x=90+(12-reach(3-l))*46+21,x2=90+(12-reach(2-l))*46+21;
   S.line('e'+l,x,274-l*60,x2,252-l*60,{c:TODO,w:2,arr:1});
  });
 },false,{title:'Multi-layer hops',eq:`receptive field = 1 + L · (W − 1) = 1 + 3 · ${w-1} = ${1+3*(w-1)}`,dims:`L=3 window layers, W=${w}  ·  t0..t11`}),

 st(`**Hybrid mix.** Repeat \`${r}\` window layer${r>1?'s':''} then 1 global layer (\`is_global(idx, ${r})\`, 0-based). Local layers handle syntax; global layers pull facts from any distance.`,['def is_global','return (layer_idx + 1) % (local_per_global + 1) == 0'],S=>{
  stack(S);
  const gIdx=range(6).filter(i=>(i+1)%(r+1)===0);
  S.box('card',334,92,374,154,{f:'var(--surface2)',s:'var(--line)',sw:1,r:8});
  S.text('c1',354,122,`Pattern ${r}:1  (0-based indices 0..5)`,{b:1,fs:13.5});
  S.text('c2',354,152,`(idx + 1) % ${r+1} == 0`,{mono:1,fs:13,c:ACT});
  S.text('c3',354,184,`Global layer indices: [${gIdx.join(', ')}]`,{mono:1,b:1,fs:13});
  S.text('c4',354,216,`Local window layers: ${6-gIdx.length}   ·   Global layers: ${gIdx.length}`,{fs:12.5,c:INK2});
 },false,{title:'Hybrid mix',eq:`is_global(idx, ${r})  ⟺  (idx + 1) % ${r+1} == 0`,dims:`idx 0..5  ·  ${nLoc} window + ${nGlob} global`}),

 st(`At 32,000 tokens with \`W = 1,024\` (retaining 1,023 keys), this \`${r}:1\` mix cuts total KV cache by **${f(ratio,1)}×** vs 6 global layers — almost all remaining bytes sit in the global layers.`,['return (layer_idx + 1) % (local_per_global + 1) == 0'],S=>{
  stack(S,1024);
  S.text('ct',332,28,'Cached tokens per layer at 32K context',{b:1,fs:13.5});
  range(6).forEach(i=>{
   const g=(i+1)%(r+1)===0;
   S.box('cb'+i,332,308-i*46,g?290:10,30,{f:mix(g?2:1,50)});
   S.text('cn'+i,g?630:352,323-i*46,g?'32,000':'1,023',{mono:1,fs:12,b:g?1:0,c:g?'var(--s2)':INK2});
  });
  S.pill('sv',332,348,`${nGlob}×32K + ${nLoc}×1,023  →  ${f(ratio,1)}× smaller cache`,{fs:11.5,s:GOOD,c:GOOD,b:1});
 },false,{title:'32K savings',eq:`saving = (6 × 32,000) / (${nLoc} × 1,023 + ${nGlob} × 32,000) = ${f(ratio,1)}×`,dims:`ctx=32,000, W=1,024 (keep 1,023), ratio ${r}:1`})]}});

/* ---------- c4 ---------- */
X('c4_sparse',{idea:'A window decides by distance. Sparse attention decides by content: a small, cheap scorer picks the few past tokens that matter, and real attention reads only those.',
params:[{id:'k',label:'Tokens kept (k)',kind:'toggle',options:[1,2,3],default:2}],
build({k}){
 const T=6,W=['key','is','7','and','so','key'],wl=W.map((w,i)=>`${i}:${w}`);
 const r=rng(11),q=rand(r,T,3),K=rand(r,T,3),raw=mm(q,tr(K)).map((a,i)=>a.map((v,j)=>Math.max(0,v)*1.2+(i===5&&j===2?1.7:0)+j*.01+.05));
 const ca=(i,j)=>j<=i,pick=raw.map((a,i)=>range(T).filter(j=>j<=i).sort((x,y)=>a[y]-a[x]).slice(0,k));
 const att=raw.map((a,i)=>soft(a.map((v,j)=>j<=i?v*1.7+(r()-.5)*.8:-Infinity)));
 const sp=att.map((a,i)=>{const z=sum(pick[i].map(j=>a[j]));return a.map((v,j)=>pick[i].includes(j)?v/z:0)});
 const o={cw:58,ch:33,g:3,rl:wl,cl:wl,rt:'Query t ↓',ct:'Key s →'};
 const M=(S,A,t,fn,tx,mk,leg,sh='(6, 6)')=>{
  S.mat('M',118,80,A,{...o,title:t,tx:118,ty:32,shape:sh,t:tx,f:fn,s:mk});
  if(leg)S.legend('lg',514,104,leg,{dir:'v',stepY:26});
 };
 const lp=soft(raw[5]),kl=sum(att[5].map((p,j)=>p*Math.log(p/lp[j])));
 return[
 st('**Indexer anatomy.** Before touching full attention, `LightningIndexer` runs a tiny scorer: `H_I = 4` query heads of `d_I = 32`, **one** shared key `k`, ReLU dot products scaled by `1/√d_I`, and a per-query weighted sum scaled by `1/√H_I`.',['self.W_q = nn.Linear','raw = F.relu(torch.einsum','return torch.einsum'],S=>{
  S.text('t',34,30,'LightningIndexer(x) → relevance scores I (b, t, s)',{b:1,fs:13.5});
  S.box('x',34,154,68,48,{t:'x\n(b,t,d)',mono:1,fs:11.5,f:mix(1,35)});
  S.line('x1',102,166,144,82,{arr:1});S.box('wq',148,60,114,44,{t:'W_q(x)\n(b,t,H_I,d_I)',mono:1,fs:11,f:mix(1,40)});
  S.line('x2',102,178,144,178,{arr:1});S.box('wk',148,156,114,44,{t:'W_k(x) shared\n(b,s,d_I)',mono:1,fs:11,f:mix(3,40)});
  S.line('x3',102,190,144,274,{arr:1});S.box('ww',148,252,114,44,{t:'W_w(x) / √H_I\n(b,t,H_I)',mono:1,fs:11,f:mix(4,40)});
  S.line('q2r',262,82,312,118,{arr:1});S.line('k2r',262,178,312,140,{arr:1});
  S.box('rl',316,96,158,62,{t:'ReLU(q · k / √d_I)\n(b, t, H_I, s)',mono:1,fs:11.5,f:mix(5,38)});
  S.line('r2s',474,127,518,170,{arr:1});S.line('w2s',262,274,518,194,{arr:1});
  S.box('sm',522,152,92,62,{t:'Σ_h w_h ·\nraw_h',mono:1,fs:11.5,f:mix(4,45)});
  S.line('s2o',614,183,646,183,{arr:1});
  S.box('out',650,152,88,62,{t:'scores I\n(b, t, s)',mono:1,fs:11.5,f:mix(2,45),s:TODO});
  S.pill('nt',118,328,'No values V, no softmax, 1 shared key k → far cheaper per token than full MHA',{fs:12});
 },false,{title:'Indexer anatomy',eq:'I[t,s] = Σ_h (W_w(x)_h / √H_I) · ReLU(q_{t,h} · k_s / √d_I)',dims:'H_I=4 heads, d_I=32  ·  output (b, T, T)'}),

 st('The indexer outputs one raw score matrix `(T, T)`. Notice row `5:key` peaks at column `2:7` — it spots the relevant past value by content.',['q = self.W_q(x)','raw = F.relu(torch.einsum'],S=>M(S,raw,'Indexer scores I',v=>heat(v,2.2),v=>f(v),undefined,[[heat(2.0,2.2),'high score'],[heat(0.3,2.2),'low score']],'I: (b, 6, 6)'),false,{title:'Raw scores',eq:'I = LightningIndexer(x.detach())',dims:'scores: (b, 6, 6)  ·  row 5 ("key") peaks at 2 ("7")'}),

 st('Hide future keys first: every entry above the diagonal (`s > t`) becomes `−∞`, so real past tokens always outrank the future.',['scores = scores.masked_fill(~causal, -torch.inf)'],S=>M(S,raw,'Causal scores',(v,i,j)=>ca(i,j)?heat(v,2.2):'var(--surface2)',(v,i,j)=>ca(i,j)?f(v):'−∞',undefined,[[heat(1.8,2.2),'causal candidate'],['var(--surface2)','future (−∞)']],'masked_fill(~causal, −∞)'),false,{title:'Causal mask',eq:'scores = scores.masked_fill(~causal, −∞)',dims:'s > t masked to −∞ before topk'}),

 st(`Each query keeps its top \`k = ${k}\` past keys. Row \`5:key\` ${pick[5].includes(2)?'selects `2:7` (3 tokens back) by content':'picks '+pick[5].map(j=>'`'+wl[j]+'`').join(', ')} — something a narrow local window would drop.`,['idx = scores.topk(min(k, t), dim=-1).indices'],S=>M(S,raw,`Top-${k} selection`,(v,i,j)=>pick[i].includes(j)?mix(4,55):'var(--surface2)',(v,i,j)=>ca(i,j)?f(v):'',(v,i,j)=>pick[i].includes(j)?TODO:undefined,[[mix(4,55),`kept (top-${k})`],['var(--surface2)','dropped']],`k = ${k} keys kept per query`),false,{title:'Top-k select',eq:`idx = topk(scores, min(${k}, T), dim=−1).indices`,dims:`k=${k}  ·  row 5 keeps [${pick[5].map(j=>wl[j]).join(', ')}]`}),

 st(k>1?`**Early-row trap (0-based row 0).** Row \`0:key\` has only 1 valid causal candidate, yet \`topk\` MUST return \`k = ${k}\` indices — so it pads with future \`−∞\` entries (red). Intersecting \`chosen & causal\` removes them.`:'With `k = 1`, even row 0 has 1 valid candidate. Switch `k` to 2 or 3 above to see future `-inf` entries slip into row 0!',['return chosen & causal'],S=>M(S,raw,'What topk actually returns',(v,i,j)=>pick[i].includes(j)?mix(4,55):j>i&&j<k&&i+1<k?mix(8,45):'var(--surface2)',(v,i,j)=>j>i&&j<k&&i+1<k?'future':ca(i,j)?f(v):'',(v,i,j)=>j>i&&j<k&&i+1<k?BAD:undefined,[[mix(4,55),'valid top-k'],[mix(8,45),'future −∞ leak (& causal)']],'chosen & causal fixes rows t < k − 1'),false,{title:'Early-row trap',eq:'allowed = scatter(False, −1, idx, True) & causal',dims:`row 0 has 1 valid key < k=${k}  →  & causal drops leaks`}),

 st('Real multi-head attention runs on the `allowed` pairs only, using its own `Q, K, V`. The indexer chose **which** tokens are read; attention still decides **how much** each counts.',['attn.masked_fill(~allowed[:, None], -torch.inf)'],S=>M(S,sp,'Sparse attention weights',v=>heat(v,1),v=>v?f(v,2):'',undefined,[[heat(0.85,1),'high attn weight'],[heat(0.25,1),'low attn weight'],['var(--surface2)','0 (masked)']],'weights: (b, H, 6, 6)'),false,{title:'Sparse attention',eq:'weights = softmax(masked_fill(QKᵀ/√d_h, ~allowed, −∞))',dims:`only ≤ k=${k} keys per query have non-zero weight`}),

 st(`**Two-stage warmup.** Because \`topk\` has no gradient, Stage 1 keeps attention dense (\`topk=None\`) and trains the indexer to match \`target = weights.mean(1)\` via KL divergence (**${f(kl,2)} nats** on row 5). Mask disallowed scores with \`-1e9\` (not \`-inf\`) and clamp \`target\` at \`1e-9\` so \`0 · (−∞)\` never blows up the loss.`,['target = weights.mean(1).detach()','logq = index_scores.masked_fill(~allowed, -1e9)','return (target * (logp - logq)).sum(-1).mean()'],S=>{
  S.box('st1',46,24,300,36,{t:'Stage 1 (warmup): topk=None + KL loss',fs:12,b:1,f:mix(4,32),s:TODO,sw:1.5});
  S.line('sa',348,42,396,42,{arr:1,w:2});
  S.box('st2',402,24,312,36,{t:`Stage 2 (sparse): topk=${k} using indexer`,fs:12,f:mix(3,28),s:'var(--line)'});
  const c={w:40,g:8,h:154,max:.85,l:wl,t:v=>f(v,2),ty:84,yt:[[0,'0'],[0.4,'.4'],[0.8,'.8']]};
  S.bars('a',58,282,att[5],{...c,n:1,title:'Target p = weights.mean(1)  [row 5]'});
  S.bars('b',426,282,lp,{...c,n:4,title:'Indexer q = softmax(I)  [row 5]'});
  S.pill('kln',148,332,`KL(p ‖ q) = ${f(kl,2)} nats   ·   -1e9 & clamp_min(1e-9) keep log finite`,{fs:12,s:'var(--s4)'});
 },false,{title:'KL warmup',eq:'target = weights.mean(1).detach(),   KL = Σ p (log p − log q)',dims:`weights (b,H,6,6) → target (b,6,6)  ·  KL = ${f(kl,2)} nats`}),

 st('**Two-way gradient isolation.** `x.detach()` blocks `L_index` from altering earlier layers, and `target.detach()` blocks it from bending main attention. Gradients flow **only** from `KL loss` back into the indexer weights.',['index_scores = self.indexer(x.detach())','target = weights.mean(1).detach()'],S=>{
  S.box('x',44,148,80,54,{t:'x',mono:1,b:1,fs:14,f:mix(1,28)});
  S.box('at',254,58,176,56,{t:'Main Attention\n(W_Q, W_K, W_V)',fs:12.5,f:mix(1,40)});
  S.box('ix',254,234,176,56,{t:'LightningIndexer\n(W_q, W_k, W_w)',fs:12.5,f:mix(4,40),s:GOOD,sw:2});
  S.box('kl',564,148,142,54,{t:'KL index_loss',b:1,fs:13,f:mix(5,40)});
  /* forward paths */
  S.line('f1',124,164,248,90,{arr:1,w:1.8});
  S.line('f2',124,186,248,254,{arr:1,w:1.8});
  S.line('f3',430,86,558,162,{arr:1,w:1.8});
  S.line('f4',430,254,558,184,{arr:1,w:1.8});
  /* backward gradient paths */
  S.line('g4',560,200,434,274,{arr:1,c:GOOD,w:3});
  S.text('g4t',522,262,'∇L_index flows\nto indexer only',{a:'middle',b:1,fs:12,c:GOOD});
  S.line('g2',248,274,192,244,{c:BAD,w:2,dash:1});
  S.line('g3',558,146,502,114,{c:BAD,w:2,dash:1});
  S.pill('d1',126,232,'✂ x.detach()',{fs:11.5,s:BAD,c:BAD,b:1});
  S.pill('d2',436,102,'✂ target.detach()',{fs:11.5,s:BAD,c:BAD,b:1});
  S.legend('lg',86,342,[['var(--ink2)','forward',{line:1}],[GOOD,'backward ∇L_index',{line:1}],[BAD,'gradient blocked by detach()',{dash:1}]],{itemW:206});
 },false,{title:'Gradient isolation',eq:'I = indexer(x.detach()),   target = weights.mean(1).detach()',dims:'∂L_index/∂θ ≠ 0 ONLY for indexer parameters',
  q:{prompt:'What goes wrong if you omit `.detach()` on `target = weights.mean(1)` inside `index_loss`?',options:['Nothing, because `weights` comes from softmax','Main attention `W_Q, W_K` bends to imitate the noisy indexer instead of learning language','The indexer stops receiving gradients'],answer:1,why:'KL divergence shrinks if *either* side moves toward the other; without detaching `target`, `index_loss` distorts the main attention heads.'}})]}});

/* ---------- c5 ---------- */
X('c5_deltanet',{idea:'Instead of a list of all past keys, keep one square matrix S. Writing adds to it, reading multiplies with it, and it never grows.',
params:[{id:'rule',label:'Write rule',kind:'toggle',options:['delta','plain sum'],default:'delta'},{id:'alpha',label:'Decay α',kind:'toggle',options:[1,0.8],default:1},{id:'beta',label:'Write β',kind:'toggle',options:[1,0.5],default:1}],
build({rule,alpha,beta}){
 const dl=rule==='delta',outer=(v,k)=>v.map(a=>k.map(b=>a*b)),add=(A,B)=>A.map((r,i)=>r.map((x,j)=>x+B[i][j])),mul=(A,v)=>A.map(r=>dot(r,v)),col=v=>v.map(x=>[x]);
 const F=[['Paris is in','France',[1,0,0],[2,0,1]],['Rome is in','Italy',[0,1,0],[0,2,-1]],['Correction: Paris is in','Texas',[1,0,0],[-1,1,2]]];
 let S0=range(3).map(()=>[0,0,0]);
 const hist=F.map(([a,b,k,v])=>{
  const old=S0,dec=old.map(r=>r.map(x=>x*alpha)),known=mul(dec,k),e=dl?v.map((x,i)=>x-known[i]):v,W=outer(e.map(x=>x*beta),k),S1=add(dec,W);
  S0=S1;return{a,b,k,v,old,dec,known,e,W,S1};
 });
 const mt=(S,id,x,A,t,n=1,y=118,ex={})=>S.mat(id,x,y,A,{cw:44,ch:32,g:3,n,max:2.5,title:t,tx:x,ty:y-14,...ex});
 const h=hist,L=h[2],rd=mul(L.S1,[1,0,0]),r2=mul(L.S1,[0,1,0]);
 const exactMatch=rd.every((x,i)=>Math.abs(x-L.v[i])<.01);
 const frame=(S,i)=>S.text('t',38,30,`Token ${i+1}: “${h[i].a} ${h[i].b}”   (α = ${alpha}, β = ${beta})`,{b:1,fs:13.5});
 return[
 st('Each token brings a unit-norm key `k` (what it is about) and a value `v` (what it says). One head of width `d = 3` keeps a fixed `3 × 3` matrix state `S`, initialised to zero.',['S = self.state if use_cache'],S=>{
  S.text('t',38,30,'Initial state before token 1',{b:1,fs:13.5});
  mt(S,'S',296,h[0].old,'State S_0',1,126,{cw:52,ch:36,rt:'value dim ↓',ct:'key dim →',shape:'(d_v=3, d_k=3)  — fixed size'});
 },false,{title:'Zero state S',eq:'S_0 = 0 ∈ ℝ^(d × d)',dims:'1 head, d=3  ·  fixed memory d² = 9 floats'}),

 st(`**First write.** The outer product \`β · (v kᵀ)\` places the value into the column pointed to by \`k = [1, 0, 0]\`. With \`β = ${beta}\`, ${beta===1?'100% of France is written':'50% of France is written'} into column 0.`,['S = S + (w[..., None] * v_t)[..., None] * k_t'],S=>{
  frame(S,0);
  mt(S,'v',44,col(h[0].v),'v_1',4,116,{shape:'(3,1)'});
  S.text('op1',100,164,'⊗',{a:'middle',b:1,fs:16});
  mt(S,'k',116,[h[0].k],'k_1ᵀ (‖k‖=1)',3,148,{cw:38,ch:32,shape:'(1,3)'});
  S.text('bt',266,164,`× ${beta} →`,{a:'middle',b:1,mono:1,fs:13});
  mt(S,'W',316,h[0].W,'W = β v_1 k_1ᵀ',4,116,{shape:'(3,3)'});
  S.text('p',482,164,'→',{a:'middle',b:1,fs:18});
  mt(S,'S',514,h[0].S1,'State S_1',1,116,{shape:'(3,3)'});
 },false,{title:'First write',eq:`S_1 = α S_0 + β (v_1 k_1ᵀ)`,dims:`v:(3,1), kᵀ:(1,3) → W, S:(3,3)  ·  α=${alpha}, β=${beta}`}),

 st(`**Decay + second write.** First scale \`S_old\` by \`α = ${alpha}\`, then add \`W = β v_2 k_2ᵀ\`. Because \`k_2 = [0, 1, 0]\` is orthogonal to \`k_1\`, Rome lands in column 1 without disturbing Paris.`,['S = S * a[..., None, None]','S = S + (w[..., None] * v_t)[..., None] * k_t'],S=>{
  frame(S,1);
  mt(S,'Sd',38,h[1].dec,`α · S_old  (α=${alpha})`,1,114,{cw:40,ch:30,shape:'(3,3)'});
  S.text('pl',186,160,'+',{a:'middle',b:1,fs:18});
  mt(S,'W',208,h[1].W,`W = β v_2 k_2ᵀ`,4,114,{cw:40,ch:30,shape:'(3,3)'});
  S.text('eq',356,160,'=',{a:'middle',b:1,fs:18});
  mt(S,'S',378,h[1].S1,'S_new',1,114,{cw:40,ch:30,shape:'(3,3)'});
  S.box('note',536,110,192,118,{f:'var(--surface2)',s:'var(--line)',sw:1,r:8});
  S.text('n1',550,136,'Two orthogonal keys:',{b:1,fs:12.5});
  S.text('n2',550,164,`Col 0: Paris (×${alpha})`,{mono:1,fs:12,c:'var(--s1)'});
  S.text('n3',550,188,`Col 1: Rome  (×${beta})`,{mono:1,fs:12,c:'var(--s4)'});
  S.text('n4',550,212,'k_1ᵀ k_2 = 0 (no bleed)',{mono:1,fs:11.5,c:GOOD});
 },false,{title:'Decay + write',eq:`S_new = α · S_old + W = ${alpha} · S_1 + ${beta} · (v_2 k_2ᵀ)`,dims:`k_1 ⊥ k_2 → separate columns in S (3, 3)`}),

 st('**O(1) read.** Multiply `S` by query `q = [1, 0, 0]ᵀ`. One matrix-vector product retrieves Paris’s value — identical cost after 10 tokens or 100,000 tokens.',['outs.append((S @ q_t'],S=>{
  S.text('t',38,30,'Query: “Paris is in …”   q = [1, 0, 0]ᵀ',{b:1,fs:13.5});
  mt(S,'S',160,h[1].S1,'State S_2',1,116,{shape:'(3,3)'});
  S.text('m',326,166,'@',{a:'middle',b:1,fs:16});
  mt(S,'q',356,col([1,0,0]),'q',1,116,{shape:'(3,1)'});
  S.text('m2',426,166,'=',{a:'middle',b:1,fs:16});
  mt(S,'y',458,col(mul(h[1].S1,[1,0,0])),'y = S q (Paris)',4,116,{shape:'(3,1)'});
  S.pill('un',160,280,'Because k_1ᵀk_1 = 1 and k_2ᵀk_1 = 0, S q picks out column 0 cleanly',{fs:12});
 },false,{title:'O(1) read',eq:'y_t = S_t q_t',dims:'(3, 3) @ (3, 1) → (3, 1)  ·  O(d²) per token'}),

 st(dl?`**Delta correction.** A new value arrives for key \`Paris\`. First read what \`S\` already knows (\`S k\`), subtract it to get \`error = v − S k\`, then write \`β · (error kᵀ)\`. Because \`kᵀ k = 1\`, reading back gives \`(1−β) S k + β v\` (${beta===1?'exact overwrite!':'50/50 blend at β=0.5'}).`:`**Plain sum (no subtraction).** Adds \`β · v kᵀ\` straight onto column 0 without erasing France first.`,dl?['v_t = v_t - (S @ k_t']:['if self.delta:'],S=>{
  frame(S,2);
  if(dl){
   mt(S,'v',24,col(L.v),'new v',4,112,{cw:38,ch:29,shape:'(3,1)'});
   S.text('m',72,158,'−',{a:'middle',b:1,fs:16});
   mt(S,'n',84,col(L.known),'S k',2,112,{cw:38,ch:29,shape:'(3,1)'});
   S.text('m2',132,158,'=',{a:'middle',b:1,fs:16});
   mt(S,'e',144,col(L.e),'error',5,112,{cw:38,ch:29,shape:'(3,1)'});
   S.text('ot',194,158,'⊗',{a:'middle',b:1,fs:14});
   mt(S,'k',208,[L.k],'kᵀ',3,142,{cw:32,ch:28,shape:'kᵀk=1'});
   S.text('b1',332,158,`×${beta}→`,{a:'middle',mono:1,b:1,fs:12});
   mt(S,'W',356,L.W,'W = β e kᵀ',5,112,{cw:40,ch:29,shape:'(3,3)'});
   S.text('p',508,158,'+αS→',{a:'middle',mono:1,b:1,fs:11.5});
   mt(S,'S',538,L.S1,'State S_3',1,112,{cw:40,ch:29,shape:'(3,3)'});
  }else{
   mt(S,'v',62,col(L.v),'new v',4,112,{cw:42,ch:29,shape:'(3,1)'});
   S.text('ot',120,158,'⊗',{a:'middle',b:1,fs:16});
   mt(S,'k',138,[L.k],'kᵀ',3,142,{cw:38,ch:29,shape:'kᵀk=1'});
   S.text('b1',292,158,`× ${beta} →`,{a:'middle',mono:1,b:1,fs:12.5});
   mt(S,'W',334,L.W,'W = β v kᵀ',5,112,{cw:42,ch:29,shape:'(3,3)'});
   S.text('p',498,158,'+αS→',{a:'middle',mono:1,b:1,fs:12});
   mt(S,'S',534,L.S1,'State S_3',1,112,{cw:42,ch:29,shape:'(3,3)'});
  }
  S.pill('chk',64,296,dl?`kᵀk = 1 check: S_new k = (1−${beta})Sk + ${beta}v  →  ${beta===1?'exact overwrite of v':'partial blend (β=0.5)'}`:`No subtraction: S_new k = ${alpha}Sk + ${beta}v  (old France leaks in!)`,{fs:11.5,s:dl?(beta===1?GOOD:TODO):BAD,c:dl?(beta===1?GOOD:TODO):BAD,b:1});
 },false,{title:'Delta correction',eq:dl?'e_t = v_t − S k_t,   S ← S + β (e_t k_tᵀ)':'S ← S + β (v_t k_tᵀ)   (no subtraction)',dims:`kᵀk = 1.0  ·  rule=${rule}, α=${alpha}, β=${beta}`,
  q:{prompt:'Why must keys `k_t` be L2-normalised (`k_tᵀ k_t = 1`) for the delta rule at `β = 1` to overwrite an old value cleanly?',options:['So `(v − S k) kᵀ k = v − S k`, cancelling `S k` completely','Otherwise `S` would not stay a square `d × d` matrix'],answer:0,why:'Reading back with `k` yields `S k + (v − S k)(kᵀ k)`. Only when `kᵀ k = 1` does `S k` cancel out cleanly to leave `v`.'}}),

 st(exactMatch?`Query Paris again: the answer matches **Texas** exactly, while Rome remains intact${alpha<1?' (faded by α)':''}. This is why DeltaNet recalls 98% of 48 updated facts.`:dl?`With \`β = 0.5\`, the state blended halfway between old France and new Texas instead of fully overwriting — useful when a model wants a running average. Switch \`β = 1\` for exact replacement.`:`With plain sum, querying Paris returns a corrupted mixture of France + Texas. Switch Write rule to \`delta\` above.`,['outs.append((S @ q_t'],S=>{
  S.text('t',38,30,'Query after update: “Paris is in …”',{b:1,fs:13.5});
  mt(S,'S',62,L.S1,'State S_3',1,116,{shape:'(3,3)'});
  S.text('m',224,166,'@',{a:'middle',b:1,fs:16});
  mt(S,'q',250,col([1,0,0]),'q',1,116,{shape:'(3,1)'});
  S.text('m2',314,166,'=',{a:'middle',b:1,fs:16});
  mt(S,'y',342,col(rd),'answer',4,116,{shape:'(3,1)'});
  mt(S,'w',434,col(L.v),'target: Texas',4,116,{shape:'(3,1)'});
  S.box('rm',556,118,164,100,{f:'var(--surface2)',s:'var(--line)',sw:1,r:8});
  S.text('rm1',570,144,'Rome still intact:',{b:1,fs:12.5});
  S.text('rm2',570,172,`S_3 [0,1,0]ᵀ =`,{mono:1,fs:11.5,c:INK2});
  S.text('rm3',570,196,`[${r2.map(v=>f(v,1)).join(', ')}]`,{mono:1,b:1,fs:12,c:GOOD});
  const vTxt=exactMatch?'exact match ✓':dl?'partial blend (β = 0.5)':'corrupted mixture ✗';
  const vCol=exactMatch?GOOD:dl?TODO:BAD;
  S.pill('v',342,276,vTxt,{fs:12.5,s:vCol,c:vCol,b:1});
 },false,{title:'Recall check',eq:`S_3 q_Paris = [${rd.map(v=>f(v,1)).join(', ')}]   vs   Texas = [${L.v.map(v=>f(v,1)).join(', ')}]`,dims:`rule=${rule}, α=${alpha}, β=${beta}`}),

 st('**The trade-off: fixed memory vs capacity.** State `S` never grows with context length, unlike a KV cache. But a `d × d` matrix only holds ~`d` orthogonal keys — non-orthogonal keys (`k_1ᵀ k_2 ≠ 0`) bleed into each other. That is why Qwen3-Next keeps 1 full attention layer for every 3 DeltaNet layers.',['self.state = S'],S=>{
  const p=S.axes('ax',66,76,304,200,[0,10],[0,10],{title:'Memory vs context length',xl:'tokens read',yl:'state size',xt:[[0,'0'],[5,'32K'],[10,'64K']],yt:[[1.4,'d²'],[9.5,'O(T)']]});
  S.curve('a',[p(0,0),p(10,9.5)],{c:'var(--s2)',w:3});
  S.curve('b',[p(0,1.4),p(10,1.4)],{c:'var(--s1)',w:3});
  S.text('al',260,114,'KV cache O(T)',{b:1,fs:12,c:'var(--s2)'});
  S.text('bl',248,236,'DeltaNet S: O(d²)',{b:1,fs:12,c:'var(--s1)'});
  /* right panel: non-orthogonal key interference */
  S.box('ip',420,44,310,278,{f:'var(--surface2)',s:'var(--line)',sw:1,r:8});
  S.text('it',438,70,'Non-orthogonal key interference',{b:1,fs:13});
  const cx=516,cy=192,R=64;
  S.box('cr',cx-R,cy-R,2*R,2*R,{r:R,f:'var(--surface)',s:'var(--line)',dash:1});
  S.line('k1',cx,cy,cx+R,cy,{c:'var(--s1)',w:3,arr:1});S.text('k1l',cx+R+8,cy,'k₁',{b:1,fs:12.5,c:'var(--s1)'});
  S.line('k2',cx,cy,cx+R*.707,cy-R*.707,{c:'var(--s2)',w:3,arr:1});S.text('k2l',cx+R*.707+8,cy-R*.707-4,'k₂ (45°)',{b:1,fs:12.5,c:'var(--s2)'});
  S.line('pj',cx+R*.707,cy-R*.707,cx+R*.707,cy,{c:BAD,w:1.5,dash:1});
  S.text('dot',438,274,'k₁ᵀ k₂ = 0.71 ≠ 0  ⇒  writing k₂',{mono:1,fs:11.5,c:BAD});
  S.text('dot2',438,296,'shifts k₁’s readout by 0.71 · e₂!',{mono:1,fs:11.5,c:BAD});
 },false,{title:'Memory vs capacity',eq:'S_new k_1 = S k_1 + β e_2 (k_2ᵀ k_1)   [cross-talk if k_2ᵀ k_1 ≠ 0]',dims:'O(d²) memory  ·  capacity ≈ d orthogonal keys/head'})]}});

/* ---------- c6 ---------- */
X('c6_muon',{idea:'A gradient matrix is usually strong in a few directions and weak in the rest. Muon evens them out before it takes a step.',
params:[{id:'r',label:'Weak direction, share of the strong one',kind:'range',options:[0.05,0.1,0.2,0.5],default:0.2}],
build({r}){
 const a=3.4445,b=-4.775,c=2.0315,poly=x=>a*x+b*x**3+c*x**5;
 const n0=Math.hypot(1,r),s=[[1/n0,r/n0]];for(let i=0;i<5;i++)s.push(s[i].map(poly));
 const U=.6,V=-.5,el=sg=>range(65).map(i=>{const t=i/64*2*Math.PI+V,p=[sg[0]*Math.cos(t),sg[1]*Math.sin(t)];return[p[0]*Math.cos(U)-p[1]*Math.sin(U),p[0]*Math.sin(U)+p[1]*Math.cos(U)]});
 const drawEllipse=(S,cx,cy,R,sg,t)=>{
  S.text('t',cx-R-4,30,t,{b:1,fs:13.5});
  S.box('u',cx-R,cy-R,2*R,2*R,{r:R,f:'none',s:'var(--line)',dash:1});
  S.text('ul',cx,cy-R-12,'unit circle (r = 1)',{a:'middle',fs:11.5,c:INK2});
  S.curve('e',el(sg).map(([x,y])=>[cx+x*R,cy-y*R]),{fill:mix(1,25)});
  [0,1].forEach(i=>{
   const d=i?[-Math.sin(U),Math.cos(U)]:[Math.cos(U),Math.sin(U)];
   S.line('d'+i,cx,cy,cx+d[0]*sg[i]*R,cy-d[1]*sg[i]*R,{c:`var(--s${i?2:1})`,w:3,arr:1});
  });
  S.legend('elg',cx-R-4,cy+R+26,[['var(--s1)',`σ₁ = ${f(sg[0],2)}`,{line:1}],['var(--s2)',`σ₂ = ${f(sg[1],2)}`,{line:1}]],{itemW:94});
 };
 const drawCurveAndBars=(S,prev,curr,stepIdx)=>{
  const p=S.axes('px',296,82,238,184,[0,1.15],[0,1.35],{title:'p(s) = 3.44s − 4.78s³ + 2.03s⁵',ty:30,xl:'input s',yl:'p(s)',xt:[[0,'0'],[0.5,'.5'],[1,'1']],yt:[[0,'0'],[0.5,'.5'],[1,'1']]});
  S.line('diag',p(0,0)[0],p(0,0)[1],p(1.15,1.15)[0],p(1.15,1.15)[1],{c:'var(--line)',dash:1,w:1.2});
  S.line('onep',p(0,1)[0],p(0,1)[1],p(1.15,1)[0],p(1.15,1)[1],{c:TODO,dash:1,w:1.2});
  S.curve('pc',range(56).map(k=>{const x=k/55*1.12;return p(x,poly(x))}),{c:'var(--s1)',w:2.5});
  [0,1].forEach(k=>{
   const pt=p(prev[k],curr[k]),col=`var(--s${k+1})`;
   S.line('vx'+k,pt[0],p(0,0)[1],pt[0],pt[1],{c:col,dash:1,w:1.3});
   S.line('hy'+k,p(0,0)[0],pt[1],pt[0],pt[1],{c:col,dash:1,w:1.3});
   S.dot('pt'+k,pt[0],pt[1],5,{f:col});
  });
  S.bars('s',604,266,curr,{w:44,g:18,h:184,max:1.35,f:(_,i)=>`var(--s${i+1})`,l:['σ₁','σ₂'],title:'After step '+stepIdx,ty:56});
  S.line('one',596,266-184/1.35,716,266-184/1.35,{dash:1,c:TODO});
  S.text('onet',722,266-184/1.35,'1',{fs:11.5,c:TODO});
 };
 return[
 st('A gradient matrix turns a unit circle (dashed) into an ellipse. The long axis `σ₁` dominates the update; the weak axis `σ₂` barely moves.',['update = p.grad.lerp(buf, mu)'],S=>{
  drawEllipse(S,180,192,102,[1,r],'Momentum matrix G');
  S.bars('s',450,276,[1,r],{w:74,g:42,h:170,max:1.25,f:(_,i)=>`var(--s${i+1})`,l:['σ₁ (strong)','σ₂ (weak)'],title:'Singular values',ty:58,yt:[[0,'0'],[0.5,'.5'],[1,'1']]});
  S.line('one',442,276-170/1.25,654,276-170/1.25,{dash:1,c:TODO});
  S.pill('fn',442,324,`‖G‖_F = √(1² + ${r}²) = ${f(n0,2)}`,{fs:12});
 },false,{title:'Skewed gradient',eq:'buf ← μ buf + (1−μ) g,   u = (1−μ) g + μ buf',dims:`σ₁ = 1.00, σ₂ = ${f(r,2)}  ·  ‖G‖_F = ${f(n0,2)}`}),

 st(`Divide by the Frobenius norm \`‖X‖_F = ${f(n0,2)}\`. Because \`‖X‖_F = √(Σ σ_i²) ≥ σ_max\`, every singular value now starts inside \`[0, 1]\` — required so the quintic polynomial never blows up.`,['X = X / (X.norm() + 1e-7)'],S=>{
  drawEllipse(S,180,192,102,s[0],'Normalised X_0 = G / ‖G‖_F');
  S.bars('s',450,276,s[0],{w:74,g:42,h:170,max:1.25,f:(_,i)=>`var(--s${i+1})`,l:['σ₁','σ₂'],title:'Singular values ≤ 1',ty:58,yt:[[0,'0'],[0.5,'.5'],[1,'1']]});
  S.line('one',442,276-170/1.25,654,276-170/1.25,{dash:1,c:TODO});
  S.pill('fn',442,324,`σ₁ / σ₂ unchanged (${f(1/r,1)}×), both ≤ 1.0`,{fs:12,s:GOOD,c:GOOD});
 },false,{title:'Frobenius norm',eq:'X_0 = X / (‖X‖_F + 1e−7)   ⇒   σ_i ≤ 1',dims:`‖G‖_F = ${f(n0,2)}  ·  σ₁ = ${f(s[0][0],2)}, σ₂ = ${f(s[0][1],2)}`,
  q:{prompt:'Why must `newton_schulz` divide `X` by its Frobenius norm `‖X‖_F` before iterating the polynomial?',options:['`‖X‖_F ≥ σ_max`, guaranteeing every singular value starts in `[0, 1]` where `p(s)` stays bounded','To force rectangular matrices to become square before `X @ X.T`'],answer:0,why:'For `s > 1.2`, the `2.0315 s⁵` term explodes; dividing by `‖X‖_F = √(Σ σ_i²)` cheaply guarantees `σ_max ≤ 1`.'}}),

 ...[1,2,3].map(i=>st(
  i===1?`**Newton-Schulz step 1.** Since \`X = U Σ Vᵀ\`, multiplying \`a X + (b A + c A²) X\` leaves \`U, V\` fixed and maps each singular value through \`p(s) = 3.4445s − 4.775s³ + 2.0315s⁵\`. Small \`σ₂\` jumps by ~3.4× while \`σ₁\` stays near 1.`
  :i===2?`**Step 2.** Follow the orange dot on \`p(s)\`: \`σ₂\` climbs from ${f(s[1][1],2)} to **${f(s[2][1],2)}** using pure matrix multiplies — zero SVD.`
  :`**Step 3.** \`σ₂\` reaches **${f(s[3][1],2)}**. Values intentionally oscillate slightly around 1 so small directions lift as fast as possible.`,
  ['A = X @ X.T','X = a * X + (b * A + c * A @ A) @ X'],
  S=>{drawEllipse(S,142,190,86,s[i],`Step ${i}: U p(Σ) Vᵀ`);drawCurveAndBars(S,s[i-1],s[i],i)},
  false,{title:`NS step ${i}`,eq:'A = X Xᵀ,   X ← a X + (b A + c A²) X = U p(Σ) Vᵀ',dims:`σ₁: ${f(s[i-1][0],2)}→${f(s[i][0],2)},  σ₂: ${f(s[i-1][1],2)}→${f(s[i][1],2)}`})),

 st(`**After 5 steps:** \`σ₁ = ${f(s[5][0],2)}\`, \`σ₂ = ${f(s[5][1],2)}\`. ${s[5][1]>.65?'The ellipse is nearly a circle — every direction gets a comparable step.':'Even an extreme 20:1 weak direction grew by '+f(s[5][1]/s[0][1],0)+'× in just 5 matmuls.'}`,['for _ in range(steps)'],S=>{
  drawEllipse(S,142,190,86,s[5],'Step 5 (orthogonalised)');
  drawCurveAndBars(S,s[4],s[5],5);
 },false,{title:'After 5 steps',eq:'X_5 ≈ U I Vᵀ   (all σ_i lifted toward ~1)',dims:`σ₁ = ${f(s[5][0],2)}, σ₂ = ${f(s[5][1],2)}  ·  weak axis ×${f(s[5][1]/s[0][1],1)}`}),

 st('**Decoupled decay & aspect-ratio scale.** Muon decays `p` by `1 − lr·wd`, then steps by `lr · √max(1, rows/cols) · NS(u)`. The aspect-ratio factor keeps the RMS update size consistent on tall rectangular layers like `fc1`.',['p.mul_(1 - lr * group["weight_decay"])','p.add_(update, alpha=-lr'],S=>{
  S.text('t0',44,30,'Before NS',{b:1,fs:13.5});S.text('t1',242,30,'After NS (step 5)',{b:1,fs:13.5});
  [[s[0],126,'e'],[s[5],324,'g']].forEach(([q,x,id])=>{
   S.box('c'+id,x-76,174-76,152,152,{r:76,f:'none',s:'var(--line)',dash:1});
   S.curve(id,el(q).map(([u,v])=>[x+u*76,174-v*76]),{fill:mix(1,25)});
  });
  S.line('ar',208,174,242,174,{arr:1,w:2.5});
  S.box('asp',434,54,292,248,{f:'var(--surface2)',s:'var(--line)',sw:1,r:8});
  S.text('at',452,82,'Aspect-ratio RMS step scaling',{b:1,fs:13});
  S.text('af',452,110,'scale = √max(1, rows / cols)',{mono:1,b:1,fs:12.5,c:ACT});
  [['W_query  (256, 256)','× 1.00',1],['ff.fc1  (1024, 256)','× √4 = 2.00',2],['ff.fc3  (256, 1024)','× 1.00',3]].forEach(([nm,sc,c0],idx)=>{
   S.box('ab'+idx,452,134+idx*48,256,36,{t:`${nm}   ${sc}`,mono:1,fs:12,f:mix(c0,28)});
  });
  S.pill('stf',44,324,'AdamW evens out single entries  |  Muon evens out matrix directions',{fs:12});
 },false,{title:'Aspect-ratio step',eq:'p ← p(1 − lr·wd) − lr · √max(1, rows/cols) · NS(u)',dims:`tall (rows > cols) gets √(rows/cols) RMS boost`}),

 st('**Parameter split.** Orthogonalising directions only fits dense 2-D hidden maps (`p.ndim == 2`, not `"emb"` or `"head"`). Embeddings (sparse row lookups), the vocab output head, and 1-D norms/biases stay with AdamW.',['hidden = p.ndim == 2 and "emb" not in name','(muon if hidden else adamw).append(p)'],S=>{
  const groups=[
   ['Muon  (hidden 2-D matrices)',[['att.W_query   (d, d)','dense hidden map'],['att.out_proj  (d, d)','dense hidden map'],['ff.fc1        (h, d)','dense hidden map'],['ff.fc3        (d, h)','dense hidden map']],1,46],
   ['AdamW  (emb / head / 1-D)',[['tok_emb       (V, d)','sparse token rows'],['out_head      (V, d)','vocab logit scale'],['norm1.scale   (d,)','1-D channel gain'],['biases        (d,)','1-D shift']],3,404]
  ];
  groups.forEach(([t,l,c0,x0],k)=>{
   S.text('t'+k,x0,44,t,{b:1,fs:13.5});
   l.forEach(([nm,why],i)=>{
    S.box(`p${k}${i}`,x0,68+i*64,310,50,{t:`${nm}\n${why}`,mono:1,fs:12,f:mix(c0,30),s:`var(--s${c0})`,sw:1});
   });
  });
 },false,{title:'Parameter split',eq:'hidden = (p.ndim == 2) & ("emb" ∉ name) & ("head" ∉ name)',dims:'2-D hidden maps → Muon   |   emb, head, 1-D → AdamW'})]}});

/* ---------- c7 ---------- */
X('c7_incident',{idea:'An MoE layer that runs, prints a balancing loss, and is wrong twice. One bug loses half the work. The other makes the loss decorative.',
params:[{id:'skew',label:'Router bias',kind:'toggle',options:['mild','strong'],default:'strong'}],
build({skew}){
 const m=moe(skew==='mild'?1.4:3.4),i=2,[e1,e2]=[...m.top[i]].sort((a,b)=>a-b),w=e=>m.prob[i][m.top[i].indexOf(e)],v={[e1]:[1,-1,2],[e2]:[-2,1,1]};
 const cell=(S,id,x,y,A,n,t,bad,op=1)=>{S.mat(id,x,y,[A],{cw:56,ch:34,n,max:2.5,title:t,tx:x,ty:y-14,t:z=>f(z),o:()=>op,s:()=>bad?BAD:undefined})};
 const p1=v[e1].map(z=>z*w(e1)),p2=v[e2].map(z=>z*w(e2)),base=S=>S.text('t',50,30,`Token "${m.Tk[i]}" routed to E${e1+1} and E${e2+1} (top_k = 2)`,{b:1,fs:13.5});
 const ld=(S,A,t)=>S.bars('l',262,344,A,{w:46,g:18,h:76,max:.6,l:['E1','E2','E3','E4'],t:v=>f(100*v,0)+'%',f:(_,e)=>`var(--s${e+1})`,title:t,ty:252});
 const graph=(S,cut)=>{
  S.box('rg',34,92,98,48,{t:'self.gate\nW_gate',fs:12,f:mix(1,40)});
  S.box('sc',168,92,82,48,{t:'scores\n(M, N)',mono:1,fs:11.5,f:mix(1,32)});
  S.box('ld',322,36,154,44,{t:'load f_i (count)\n∂f_i / ∂W = 0',fs:11.5,f:mix(2,32)});
  S.box('im',322,146,154,44,{t:'importance P_i\nmean softmax',fs:11.5,f:mix(cut?8:4,36),s:cut?BAD:GOOD,sw:2});
  S.box('ax',566,92,150,48,{t:`aux_loss = ${f(m.aux,2)}\nreq_grad=${cut?'False':'True'}`,mono:1,fs:11.5,f:mix(cut?8:5,36),s:cut?BAD:GOOD,sw:2});
  /* forward arrows */
  S.line('f0',132,110,164,110,{arr:1,w:1.8});
  S.line('f1',250,104,318,58,{arr:1,w:1.8});
  S.line('f2',250,126,318,162,{arr:1,w:1.8});
  S.line('f3',476,58,562,106,{arr:1,w:1.8});
  S.line('f4',476,162,562,126,{arr:1,w:1.8});
  if(cut){
   S.box('ng',274,20,226,184,{f:'none',s:BAD,sw:1.5,dash:1,r:8});
   S.pill('ngb',204,158,'✂ no_grad()',{fs:11.5,s:BAD,c:BAD,b:1,f:'var(--surface)'});
   S.text('st',50,222,'∂L_aux / ∂W_gate = 0  (neither branch carries gradient under no_grad!)',{b:1,fs:12.5,c:BAD});
  }else{
   /* backward gradient arrows flowing ONLY through importance */
   S.line('g1',564,136,480,178,{arr:1,c:GOOD,w:3});
   S.line('g2',318,178,252,136,{arr:1,c:GOOD,w:3});
   S.line('g3',164,128,136,128,{arr:1,c:GOOD,w:3});
   S.text('st',50,222,'∇ flows back:  aux_loss → importance P_i → scores → W_gate  (load stays constant)',{b:1,fs:12.5,c:GOOD});
  }
 };
 return[
 st('Top-2 routing: token `"sat"` is computed by experts `E'+(e1+1)+'` and `E'+(e2+1)+'`, each scaled by its softmax routing weight.',['h = x_flat[rows]','self.fc3[e](F.silu('],S=>{
  base(S);
  cell(S,'a',84,104,p1,e1+1,`part 1: E${e1+1} × ${f(w(e1),2)}`);
  cell(S,'b',450,104,p2,e2+1,`part 2: E${e2+1} × ${f(w(e2),2)}`);
 },false,{title:'Two weighted parts',eq:'part_e = p_{row,s} · Expert_e(x_row)',dims:`"sat" → E${e1+1} (w=${f(w(e1),2)}) & E${e2+1} (w=${f(w(e2),2)})`}),

 st(`Inside the loop, expert \`E${e1+1}\` runs first and writes \`part 1\` into \`out[rows]\`.`,['out[rows] = '],S=>{
  base(S);
  cell(S,'a',84,104,p1,e1+1,`part 1: E${e1+1} × ${f(w(e1),2)}`);
  cell(S,'b',450,104,p2,e2+1,`part 2: E${e2+1} × ${f(w(e2),2)}`);
  S.line('ar1',170,146,310,242,{arr:1,w:2.5,c:`var(--s${e1+1})`});
  S.pill('lb1',74,188,'out[rows] = part 1',{fs:11.5});
  cell(S,'o',270,262,p1,1,`out["sat"] after E${e1+1}`);
 },true,{title:'First write',eq:'out[rows] = part_1',dims:`loop e=${e1}: writes E${e1+1} into out["sat"]`}),

 st(`**Bug 1 (the loss): overwrite.** Next, expert \`E${e2+1}\` writes to the same row with \`=\`, wiping out \`part 1\`. The layer pays compute for 2 experts and returns only 1 scaled by \`${f(w(e2),2)}\`. Shape tests pass.`,['out[rows] = '],S=>{
  base(S);
  cell(S,'a',84,104,p1,e1+1,`part 1: E${e1+1} — WIPED!`,1,.42);
  cell(S,'b',450,104,p2,e2+1,`part 2: E${e2+1} × ${f(w(e2),2)}`);
  S.line('ar1',170,146,310,242,{c:BAD,w:1.5,dash:1,o:.45});
  S.line('ar2',536,146,400,242,{arr:1,w:3,c:BAD});
  S.pill('lb2',492,188,'= OVERWRITES!',{fs:12,s:BAD,c:BAD,b:1});
  cell(S,'o',270,262,p2,1,`out["sat"] (only E${e2+1} left!)`,1);
 },true,{title:'Bug 1: overwrite',eq:'out[rows] = part_2   (BUG: erases part_1!)',dims:`paid for 2 experts, returned 1 × ${f(w(e2),2)}  ·  shape still (b, t, d)`}),

 st('**Fix 1 (the loss):** replace `=` with `out.index_add_(0, rows, ...)`. Now both expert contributions add cleanly into the token’s output row.',['out.index_add_(0, rows'],S=>{
  base(S);
  cell(S,'a',84,104,p1,e1+1,`part 1: E${e1+1} × ${f(w(e1),2)}`);
  cell(S,'b',450,104,p2,e2+1,`part 2: E${e2+1} × ${f(w(e2),2)}`);
  S.line('ar1',170,146,342,190,{arr:1,w:2.5,c:GOOD});
  S.line('ar2',536,146,384,190,{arr:1,w:2.5,c:GOOD});
  S.box('pl',345,174,36,36,{r:18,t:'+',b:1,fs:18,f:mix(3,30),s:GOOD,sw:2});
  S.line('ar3',363,210,363,234,{arr:1,w:2.5,c:GOOD});
  S.pill('lb3',396,192,'index_add_(0, rows, ...)',{fs:11.5,s:GOOD,c:GOOD,b:1});
  cell(S,'o',270,262,p1.map((z,j)=>z+p2[j]),1,'out["sat"] = part 1 + part 2 ✓');
 },false,{title:'Fix 1: index_add_',eq:'out.index_add_(0, rows, part_e)  ⇒  out = part_1 + part_2',dims:'both weighted experts summed accurately'}),

 st(`**Bug 2 (the load): \`no_grad()\` cuts the graph.** Both \`load\` and \`importance\` run inside \`torch.no_grad()\`. \`aux_loss\` prints ${f(m.aux,2)}, yet \`requires_grad\` is \`False\` — so \`∂L_aux / ∂W_gate = 0\` even if you raise its weight 50×.`,['with torch.no_grad():','importance = scores.float()'],S=>{
  graph(S,true);ld(S,m.load,'Load stays skewed (E1..E4)');
 },true,{title:'Bug 2: no_grad()',eq:'with no_grad(): P = softmax(scores).mean(0)  ⇒  ∂L_aux/∂W_gate = 0',dims:`aux_loss = ${f(m.aux,2)}  ·  requires_grad = False`,
  q:{prompt:'Why does PyTorch NOT raise an error when calling `(lm_loss + 1.0 * aux_loss).backward()` even though `aux_loss.requires_grad` is `False`?',options:['`lm_loss` still requires grad, so the sum stays differentiable while `aux_loss` silently contributes zero gradient','PyTorch automatically re-enables gradients inside `.backward()`'],answer:0,why:'Adding a constant tensor to a differentiable loss leaves `total.requires_grad == True`, so training runs without error while balancing does nothing.'}}),

 st('**Fix 2 (the load):** remove `torch.no_grad()` so `importance` stays attached to `scores`. Only `load` is non-differentiable; now `∂L_aux / ∂W_gate = N Σ f_i (∂P_i / ∂W_gate)` pushes busy experts down.',['importance = scores.float()','self.aux_loss = self.num_experts'],S=>{
  graph(S,false);ld(S,[.25,.25,.25,.25],'Balanced load target (E1..E4)');
 },false,{title:'Fix 2: keep grad',eq:'∂L_aux / ∂W_gate = N · Σ_i f_i · (∂P_i / ∂W_gate)  ≠  0',dims:'requires_grad = True  ·  load driven toward 25%'})]}});

/* ---------- c8 ---------- */
X('c8_gated_nope',{idea:'Softmax must sum to 1, so idle heads dump weight onto token 0. A learned sigmoid gate lets a head say nothing, and periodic NoPE layers help extrapolate past training length.',
params:[{id:'gated',label:'Output gate',kind:'toggle',options:['on','off'],default:'on'},{id:'mixMode',label:'Position mix',kind:'toggle',options:['all RoPE','3:1 RoPE/NoPE','all NoPE'],default:'3:1 RoPE/NoPE'}],
build({gated,mixMode}){
 const on=gated==='on',W=['<bos>','the','cat','sat','on','mat'],chL=['c0','c1','c2','c3','c4','c5'];
 const wIdle=[.74,.05,.04,.06,.05,.06],wClean=[.14,.18,.16,.20,.15,.17],gateV=[.08,.91,.12,.85,.05,.72],ctxV=[1.2,-.8,.6,1.1,-.9,.7],outV=ctxV.map((v,i)=>on?v*gateV[i]:v);
 const isN=i=>mixMode==='all NoPE'?true:mixMode==='all RoPE'?false:(i+1)%4===0;
 const stack=S=>{
  S.text('t',50,28,`Eight layers (0-based idx 0..7 · ${mixMode})`,{b:1,fs:13.5});
  range(8).forEach(i=>{
   const y=322-i*34,np=isN(i);
   S.box('ly'+i,50,y,252,28,{t:`idx ${i}: ${np?'NoPE (no rotation)':'RoPE'}`,mono:1,fs:12,f:mix(np?3:1,42)});
  });
 };
 const ext={'all RoPE':[1.52,2.15,3.10],'3:1 RoPE/NoPE':[1.54,1.72,1.98],'all NoPE':[1.63,1.69,1.76]};
 const rc={'all RoPE':[100,15,12.5],'3:1 RoPE/NoPE':[100,16,13],'all NoPE':[100,100,99]};
 return[
 st('Softmax forces every row of attention weights to sum to 1. When a head has nothing useful to read, it parks unused probability on position 0 — an **attention sink** (`sink_mass` is measured at `t ≥ 16` where many keys exist).',['self.sink_mass = weights[:, :, 16:, 0].mean()'],S=>{
  S.bars('w',104,274,wIdle,{w:62,g:24,h:174,max:.85,l:W,t:v=>f(100*v,0)+'%',f:(_,i)=>i?'var(--s1)':'var(--s8)',title:'Idle head without a gate: 74% dumped on <bos>',ty:44,yt:[[0,'0%'],[0.4,'40%'],[0.8,'80%']]});
  S.pill('sk',104,324,'sink_mass = weights[:, :, 16:, 0].mean()  (skips t < 16 with few causal keys)',{fs:11.5});
 },false,{title:'Attention sink',eq:'Σ_j softmax(q_t · k_j / √d_h) = 1  ⇒  unused mass lands on pos 0',dims:'pos 0 share = 74%  ·  measured at t ≥ 16'}),

 st('**Gated Attention** computes a per-channel sigmoid gate `g = σ(W_gate(x) + b)` directly from the current token `x` (with `bias=True` so channels can learn a default open/closed threshold).',['self.W_gate = nn.Linear(d_in, d_out'],S=>{
  /* top gate pipeline x -> W_gate -> sigma */
  S.box('gx',366,26,56,34,{t:'x',mono:1,b:1,fs:13,f:mix(1,35)});
  S.line('ga1',422,43,454,43,{arr:1,w:1.8});
  S.box('gw',458,26,120,34,{t:'W_gate(x) + b',mono:1,fs:12,f:mix(4,35)});
  S.line('ga2',578,43,610,43,{arr:1,w:1.8});
  S.box('gs',614,26,96,34,{t:'σ(·) ∈ (0,1)',mono:1,fs:12,f:mix(4,48),s:TODO});
  S.line('ga3',662,60,662,88,{arr:1,w:1.8,c:TODO});
  S.bars('c',62,222,ctxV,{w:30,g:8,h:84,max:1.5,n:1,l:chL,title:'Attention output y',ty:82,yt:[[-1,'−1'],[0,'0'],[1,'1']]});
  S.text('m',340,214,'⊙',{a:'middle',b:1,fs:22});
  S.bars('g',398,222,gateV,{w:30,g:8,h:84,max:1,n:4,l:chL,title:'Gate g = σ(W_gate(x) + b)',ty:82,yt:[[0,'0'],[0.5,'.5'],[1,'1']]});
 },false,{title:'Output gate',eq:'g = σ(x W_gate + b) ∈ (0, 1)^(b, t, d_out)',dims:'W_gate: (d_in → d_out, bias=True)  ·  per-channel gate'}),

 st(on?'Multiply `y` elementwise by `g` before `out_proj`. Channels with small gates (`c0, c2, c4`) shrink near zero — the head stays quiet cleanly without touching token 0.':'With the gate **off**, every channel passes straight into `out_proj`. Switch Output gate **on** above to watch idle channels close.',['y = y * torch.sigmoid(self.W_gate(x))','return self.out_proj(y)'],S=>{
  S.bars('c',62,216,ctxV,{w:30,g:8,h:86,max:1.5,n:1,l:chL,title:'Before gate: y',ty:64,yt:[[-1,'−1'],[0,'0'],[1,'1']]});
  S.line('ar',316,204,376,204,{arr:1,w:2.2});
  S.text('arl',346,188,on?'⊙ g':'unchanged',{a:'middle',mono:1,fs:12,b:1});
  S.bars('o',414,216,outV,{w:30,g:8,h:86,max:1.5,n:on?3:2,l:chL,title:on?'After gate: y ⊙ g (idle closed)':'No gate (unchanged)',ty:64,yt:[[-1,'−1'],[0,'0'],[1,'1']]});
  S.pill('op',414,328,'→ return self.out_proj(y)',{fs:12,s:on?GOOD:INK2});
 },false,{title:'Apply gate',eq:on?'out = (y ⊙ σ(W_gate(x) + b)) W_O':'out = y W_O   (gate off)',dims:`gated=${gated}  ·  channels [c0, c2, c4] ${on?'suppressed':'unchanged'}`,
  q:{prompt:'Why does adding `sigmoid(W_gate(x))` shrink attention sinks on token 0?',options:['Heads can output near-zero directly instead of parking unused softmax mass on token 0','Sigmoid replaces softmax inside attention'],answer:0,why:'Softmax still sums to 1, but the output gate lets a head zero out its contribution cleanly.'}}),

 st(on?'Because idle heads no longer need a trash-can token, attention weight on position 0 collapses across layers.':'Without the gate, token 0 stays overloaded as the sink. Flip Output gate to **on** above.',['self.sink_mass = weights[:, :, 16:, 0].mean()'],S=>{
  S.bars('w',104,274,on?wClean:wIdle,{w:62,g:24,h:174,max:.85,l:W,t:v=>f(100*v,0)+'%',f:(_,i)=>i?'var(--s1)':(on?'var(--s3)':'var(--s8)'),title:on?'With output gate: sink mass drops 74% → 14%':'Without gate: sink mass stays at 74%',ty:44,yt:[[0,'0%'],[0.4,'40%'],[0.8,'80%']]});
 },false,{title:'Sink collapses',eq:'sink_mass = weights[:, :, 16:, 0].mean()',dims:`gated=${gated}  ·  pos 0 share = ${on?'14%':'74%'}`}),

 st(`**Length extrapolation.** RoPE rotates \`q_m · k_n\` by relative phase \`(m − n) θ_j\`. Past training length 128, unseen phase wraps push \`all RoPE\` loss up sharply, while \`3:1 RoPE/NoPE\` and \`all NoPE\` stay flat. Currently highlighting **${mixMode}**.`,['if self.use_rope:','q = apply_rope(q, self.cos, self.sin)'],S=>{
  const p=S.axes('ax',82,70,510,214,[128,384],[1.4,3.3],{title:'Validation loss past training length 128',xl:'eval context length',yl:'val loss (nats)',xt:[[128,'128 (train)'],[256,'256 (2×)'],[384,'384 (3×)']],yt:[[1.5,'1.5'],[2.0,'2.0'],[2.5,'2.5'],[3.2,'3.2']]});
  S.line('tr',p(128,1.4)[0],70,p(128,3.3)[0],284,{dash:1,c:TODO});
  S.text('tl',p(128,3.25)[0]+8,80,'train = 128',{fs:12,c:TODO});
  [['all RoPE','var(--s8)',0],['3:1 RoPE/NoPE','var(--s1)',-2],['all NoPE','var(--s3)',6]].forEach(([k,c,dy],j)=>{
   const sel=k===mixMode;
   S.curve('e'+j,[128,256,384].map((x,i)=>p(x,ext[k][i])),{c,w:sel?4:2,o:sel?1:.45});
   const end=p(384,ext[k][2]);
   S.text('el'+j,end[0]+8,end[1]+dy,`${k} (${f(ext[k][2],2)})`,{fs:12,b:sel?1:0,c:sel?c:INK2});
  });
 },false,{title:'Length scaling',eq:'RoPE angle = (m − n) θ_j   (wraps when m − n > T_train)',dims:`selected: ${mixMode}  ·  eval 128 → 384 (3×)`}),

 st(`**NoPE cadence (0-based \`idx 0..7\`).** Dropping RoPE on every 4th layer (\`is_nope_layer(idx, 3)\`) places unrotated layers at indices **${mixMode==='all RoPE'?'none':mixMode==='all NoPE'?'0..7':'3, 7'}**.`,['def is_nope_layer','return (layer_idx + 1) % (rope_per_nope + 1) == 0'],S=>{
  stack(S);
  S.box('cd',336,96,382,164,{f:'var(--surface2)',s:'var(--line)',sw:1,r:8});
  S.text('c1',356,126,`Cadence: ${mixMode}`,{b:1,fs:13.5});
  S.text('c2',356,156,'is_nope_layer(idx, 3) ⟺ (idx + 1) % 4 == 0',{mono:1,fs:12,c:ACT});
  S.text('c3',356,196,mixMode==='all RoPE'?'Sharp local syntax, weak past training length.':mixMode==='all NoPE'?'No phase wrap at any length, softer local syntax.':'3:1 hybrid: RoPE for crisp local syntax,\nNoPE layers for long-range extrapolation.',{fs:12.5,c:INK2});
 },false,{title:'NoPE cadence',eq:'is_nope_layer(idx, 3)  ⟺  (idx + 1) % 4 == 0',dims:`idx 0..7 (${mixMode})  ·  ${mixMode==='all RoPE'?'0':mixMode==='all NoPE'?'8':'2'} NoPE layers`}),

 st('**Zero-shot 8× recall extrapolation** (trained at gap 24, tested at gap 192). `all NoPE` stays at 99%, while `all RoPE` collapses to guessing (12.5%). Notice **`3:1 RoPE/NoPE` also drops here**: because 3 RoPE layers easily solve gap 24 alone, gradient descent leaves the single NoPE layer unused for retrieval until long-context training is added.',['return self.out_proj(y)'],S=>{
  const p=S.axes('ax',82,70,492,214,[24,192],[0,108],{title:'Zero-shot recall past training gap 24',xl:'filler gap (tokens)',yl:'accuracy (%)',xt:[[24,'24 (train)'],[96,'96 (4×)'],[192,'192 (8×)']],yt:[[12.5,'12.5%'],[50,'50%'],[100,'100%']]});
  S.line('ch',82,p(24,12.5)[1],574,p(192,12.5)[1],{dash:1,c:'var(--line)'});
  S.text('cht',90,p(24,12.5)[1]-10,'random guessing (1/8 = 12.5%)',{fs:11.5,c:INK2});
  [['all NoPE','var(--s3)',0],['3:1 RoPE/NoPE','var(--s1)',-13],['all RoPE','var(--s8)',9]].forEach(([k,c,dy],j)=>{
   const sel=k===mixMode;
   S.curve('c'+j,[24,96,192].map((x,i)=>p(x,rc[k][i])),{c,w:sel?4:2,o:sel?1:.45});
   const e=p(192,rc[k][2]);
   S.text('l'+j,e[0]+8,e[1]+dy,`${k} (${rc[k][2]}%)`,{fs:12,b:sel?1:0,c:sel?c:INK2});
  });
  S.box('why',246,126,314,72,{f:'var(--surface2)',s:TODO,sw:1.5,r:6});
  S.text('w1',260,148,'Why 3:1 drops without long-ctx training:',{b:1,fs:12,c:TODO});
  S.text('w2',260,174,'3 RoPE layers solve gap 24 alone, leaving\nthe NoPE layer untrained for retrieval.',{fs:11.5,c:INK2});
 },false,{title:'8× recall gap',eq:'zero-shot gap 24 → 192 (8×):  all NoPE 99%  vs  RoPE 12.5%',dims:'3:1 needs multi-stage long-ctx training to activate NoPE'})]}});

/* ---------- c9 ---------- */
X('c9_mtp',{idea:'Predict more than one future token at every position. A small causal head fuses the previous hidden state with the next token embedding—giving denser training gradients and a free speculative drafter.',
params:[{id:'lam',label:'MTP weight λ',kind:'toggle',options:[0.1,0.3,1],default:0.3},{id:'hit',label:'Draft t+2',kind:'toggle',options:['accepted','rejected'],default:'accepted'}],
build({lam,hit}){
 const T=['The','cat','sat','on','a','mat'],ok=hit==='accepted',cw=84,x0=102;
 const row=(S,id,y,A,c=1,mark)=>A.forEach((t,j)=>S.box(id+j,x0+j*cw,y,cw-8,34,{t,fs:13,f:mix(c,38),s:mark&&mark(j)?TODO:undefined}));
 return[
 st('Ordinary next-token prediction gives every position `j` one target: hidden state `h_j` predicts `x_{j+1}` only.',['main = F.cross_entropy(main_logits'],S=>{
  S.text('t',x0,32,'Next-token prediction (NTP)',{b:1,fs:14});
  range(5).forEach(j=>S.text('ix'+j,x0+j*cw+38,64,'j='+j,{a:'middle',mono:1,fs:11.5,c:INK2}));
  row(S,'x',80,T.slice(0,5),1);S.text('lx',x0-10,97,'input x_j',{a:'end',fs:12,c:INK2});
  range(5).forEach(j=>S.line('a'+j,x0+j*cw+38,116,x0+j*cw+38,162,{arr:1,w:1.8}));
  row(S,'y',166,T.slice(1,6),3);S.text('ly',x0-10,183,'target x_{j+1}',{a:'end',fs:12,c:INK2});
 },false,{title:'NTP baseline',eq:'L_main = CE(logits^(0), targets)',dims:'T = 5 positions  ·  1 target per position'}),

 st('**DeepSeek-V3 MTP module.** Fuse `norm_h(h_t)` and `norm_e(emb(x_{t+1}))` by concatenating `(b,t,d) + (b,t,d) → (b,t,2d)`, projecting back to `(b,t,d)`, running one causal block, and applying the shared `final_norm + out_head`.',['fused = self.proj(torch.cat([self.norm_h(h_prev), self.norm_e(next_emb)], dim=-1))','return self.block(fused)'],S=>{
  S.text('t',24,34,'Sequential MTP head: (b, t, d) → (b, t, 2d) → (b, t, d) → logits (b, t, V)',{b:1,fs:13});
  S.box('h',24,96,136,48,{t:'norm_h(h_t)\n(b, t, d)',mono:1,fs:11.5,f:mix(1,40)});
  S.box('e',24,208,136,48,{t:'norm_e(emb(x_{t+1}))\n(b, t, d)',mono:1,fs:10.5,f:mix(3,40)});
  S.line('l1',160,120,192,164,{arr:1});S.line('l2',160,232,192,188,{arr:1});
  S.box('ct',196,146,88,60,{t:'concat\n(b, t, 2d)',mono:1,fs:11.5,f:mix(4,34)});
  S.line('l3',284,176,308,176,{arr:1});
  S.box('p',312,146,82,60,{t:'W_proj\n(b, t, d)',mono:1,fs:11.5,f:mix(4,48)});
  S.line('l4',394,176,418,176,{arr:1});
  S.box('b',422,146,84,60,{t:'1 Block\n(b, t, d)',mono:1,fs:11.5,f:mix(5,40)});
  S.line('l5',506,176,530,176,{arr:1});
  S.box('hd',534,146,112,60,{t:'final_norm\n+ out_head',mono:1,fs:11.5,f:mix(2,34)});
  S.line('l6',646,176,670,176,{arr:1});
  S.box('o',674,146,66,60,{t:'logits\nt + 2',mono:1,fs:11.5,f:mix(2,50)});
 },false,{title:'MTP fusion block',eq:'h^(1) = Block(W_proj [LN(h_t) ; LN(emb(x_{t+1}))])  →  out_head(LN(h^(1)))',dims:'(b,t,d)+(b,t,d) → (b,t,2d) → (b,t,d) → (b,t,V)'}),

 st('Both `tok_emb` and `final_norm + out_head` are **shared** with the main backbone. Notice the MTP module receives the **shifted token `x_{t+1}`** alongside `h_t`, preserving exact causal conditioning without duplicating vocabulary tables.',['self.proj = nn.Linear(2 * dim, dim','self.block = Block(dim'],S=>{
  S.box('emb',44,148,124,64,{t:'shared\ntok_emb',fs:13,b:1,f:mix(3,40)});
  S.box('bb',258,70,176,64,{t:'Main backbone\n(produces h_t)',fs:12.5,f:mix(1,40)});
  S.box('mt',258,224,176,64,{t:'MTP module\n(proj + 1 block)',fs:12.5,f:mix(5,40)});
  S.box('hd',516,144,176,72,{t:'shared\nfinal_norm + out_head',fs:12.5,b:1,f:mix(4,40)});
  S.line('a1',168,166,252,106,{arr:1,w:2});S.text('l1',198,118,'x_t',{mono:1,fs:12,c:INK2});
  S.line('a2',168,194,252,254,{arr:1,w:2,c:TODO});S.pill('l2',106,242,'x_{t+1} (shift +1)',{fs:11,s:TODO,c:TODO,b:1});
  S.line('a3',346,134,346,220,{arr:1,w:2});S.text('l3',356,178,'h_t',{mono:1,b:1,fs:12});
  S.line('a4',434,104,510,164,{arr:1,w:2});S.text('l4',474,116,'t+1',{mono:1,fs:11.5,c:INK2});
  S.line('a5',434,256,510,196,{arr:1,w:2});S.text('l5',474,244,'t+2',{mono:1,fs:11.5,c:INK2});
 },false,{title:'Shared tables',eq:'tok_emb & out_head shared  ·  MTP receives shifted emb(x_{t+1})',dims:'0 extra vocab params  ·  only W_proj + 1 block added'}),

 st('**Target alignment.** Depth 1 (`k = 1`) has length `T − 1` and aligns with `targets[:, 1:]`. Depth 2 (`k = 2`) has length `T − 2` and aligns with `targets[:, 2:]`. Every extra depth drops one position from the end.',['for k, lg in enumerate(mtp_logits, start=1):','targets[:, k:].flatten()'],S=>{
  S.text('t',x0,28,'Aligned targets across lookahead depths (T = 5)',{b:1,fs:13.5});
  range(5).forEach(j=>S.text('ix'+j,x0+j*cw+38,56,'j='+j,{a:'middle',mono:1,fs:11.5,c:INK2}));
  row(S,'x',72,T.slice(0,5),1);S.text('l0',x0-10,89,'input',{a:'end',fs:12,c:INK2});S.text('s0',540,89,'len T = 5',{mono:1,fs:11.5,c:INK2});
  row(S,'y1',132,T.slice(1,6),3);S.text('l1',x0-10,149,'main (t+1)',{a:'end',fs:12,c:INK2});S.text('s1',540,149,'targets[:, 0:]  (T)',{mono:1,fs:11.5,c:INK2});
  row(S,'y2',192,T.slice(2,6),4);S.text('l2',x0-10,209,'MTP 1 (t+2)',{a:'end',fs:12,c:INK2});S.text('s2',540,209,'targets[:, 1:]  (T−1)',{mono:1,b:1,fs:11.5,c:'var(--s4)'});
  row(S,'y3',252,T.slice(3,6),5);S.text('l3',x0-10,269,'MTP 2 (t+3)',{a:'end',fs:12,c:INK2});S.text('s3',540,269,'targets[:, 2:]  (T−2)',{mono:1,b:1,fs:11.5,c:'var(--s5)'});
 },false,{title:'Target alignment',eq:'depth k logits (len T−k)  ↔  targets[:, k:]',dims:'T=5: main=5, MTP 1=4 (targets[:,1:]), MTP 2=3 (targets[:,2:])',
  q:{prompt:'If `targets` has shape `(b, T)`, which slice aligns with depth-1 MTP logits of length `T − 1`?',options:['`targets[:, 1:]`','`targets[:, :-1]`'],answer:0,why:'Position `j` of the depth-1 MTP head already saw `x_j` and `x_{j+1}` (`targets[:, j]`), so it predicts `targets[:, j + 1]`.'}}),

 st(`**Weighted loss with \`/ D\`.** Average the \`D\` MTP cross-entropies first (\`extra / D = 1.95\`), scale by \`λ = ${lam}\`, and add to main loss (1.50) → **${f(1.5+lam*1.95,2)}**. Dividing by \`D\` keeps the total MTP weight independent of lookahead depth.`,['return main + lam * (extra / len(mtp_logits))'],S=>{
  S.bars('ls',90,276,[1.5,lam*1.95,1.5+lam*1.95],{w:96,g:42,h:174,max:3.6,l:['main CE',`(λ/D)·Σ MTP`,'total loss'],f:(_,i)=>`var(--s${[1,5,4][i]})`,title:`Loss balance (λ = ${lam})`,ty:48,yt:[[0,'0'],[1,'1'],[2,'2'],[3,'3']]});
  S.box('fm',496,98,228,156,{f:'var(--surface2)',s:'var(--line)',sw:1,r:8});
  S.text('f1',512,126,'L = L_main + (λ / D) Σ L_k',{mono:1,b:1,fs:12});
  S.text('f2',512,158,'L_main       = 1.50',{mono:1,fs:12,c:'var(--s1)'});
  S.text('f3',512,184,'(1/D) Σ L_k  = 1.95',{mono:1,fs:12,c:'var(--s5)'});
  S.text('f4',512,210,`× λ (${lam})      = ${f(lam*1.95,2)}`,{mono:1,fs:12,c:'var(--s5)'});
  S.text('f5',512,238,`Total        = ${f(1.5+lam*1.95,2)}`,{mono:1,b:1,fs:13,c:'var(--s4)'});
 },false,{title:'Loss weighting',eq:`L = L_main + (λ / D) · Σ_{k=1..D} L_MTP,k`,dims:`λ=${lam}, main=1.50, mean_MTP=1.95 → total=${f(1.5+lam*1.95,2)}`}),

 st('**Built-in speculative drafter.** The main backbone already produced `h_last` and greedy token `t1 = "on"`. One tiny call to `model.mtp[0](h_last, tok_emb(t1))` drafts `t2 = "a?"` with zero separate draft model.',['h_draft = model.mtp[0](h_last, model.tok_emb(t1))','t2 = model.out_head(model.final_norm(h_draft))'],S=>{
  S.text('t',70,34,'Drafting t2 inside the same model',{b:1,fs:14});
  row(S,'p',74,['The','cat','sat'],1);
  S.box('t1',x0+3*cw,74,cw-8,34,{t:'on (t1)',fs:13,f:mix(3,50)});
  S.box('t2',x0+4*cw,74,cw-8,34,{t:'a? (t2)',fs:13,f:mix(4,50),s:TODO,dash:1});
  S.box('hl',102,164,122,48,{t:'h_last\n(1, 1, d)',mono:1,fs:11.5,f:mix(1,36)});
  S.box('et',242,164,132,48,{t:'tok_emb(t1)\n(1, 1, d)',mono:1,fs:11.5,f:mix(3,36)});
  S.line('d1',163,212,240,256,{arr:1});S.line('d2',308,212,286,256,{arr:1});
  S.box('mp',216,258,136,44,{t:'model.mtp[0]',mono:1,b:1,fs:12,f:mix(5,42)});
  S.line('d3',352,280,410,280,{arr:1});
  S.box('oh',416,258,162,44,{t:'final_norm + out_head',mono:1,fs:11.5,f:mix(4,40)});
  S.line('d4',578,280,624,280,{arr:1});
  S.box('dr',628,258,86,44,{t:'t2 = "a?"',mono:1,b:1,fs:12,f:mix(4,52),s:TODO});
  S.text('n',102,336,'Next: feed [The, cat, sat, on, a?] into ONE parallel backbone pass.',{fs:13,c:INK2});
 },false,{title:'Self-draft t2',eq:'h_draft = mtp[0](h_last, emb(t1)),   t2 = argmax(head(LN(h_draft)))',dims:'prefix L=3 + t1 → drafts t2 via 1 tiny block'}),

 st(ok?'**Accepted!** One backbone pass over `[..., t1, t2]` checks `logits_new[:, -2]` against `t2` AND predicts `t3` at `-1` in parallel. Both match, so we emit `[t1, t2]` and keep `h_new[:, -1:]` + `t3` — **2 exact tokens per pass**!':'**Rejected.** `logits_new[:, -2]` picked `"the"` instead of drafted `"a"`. We emit `[t1]` and carry forward `h_new[:, -2:-1]` + `verified_t2 = "the"` — exact greedy output with zero wasted backbone passes.',['verified_t2 = logits_new[:, -2].argmax','if bool((verified_t2 == t2).all()):'],S=>{
  S.text('t',70,26,ok?'Accepted: 2 exact tokens from 1 parallel backbone pass':'Rejected: 1 exact token, 0 wasted passes (exact greedy)',{b:1,fs:13.5,c:ok?GOOD:BAD});
  /* cand input row with -3, -2, -1 indices */
  S.text('li',x0-10,82,'cand',{a:'end',fs:12,c:INK2});
  ['','','−3','−2 (t1)','−1 (t2)'].forEach((ix,j)=>ix&&S.text('ci'+j,x0+j*cw+38,54,ix,{a:'middle',mono:1,b:1,fs:11.5,c:j>=3?ACT:INK2}));
  row(S,'p',66,['The','cat','sat'],1);
  S.box('t1',x0+3*cw,66,cw-8,34,{t:'on ✓',fs:13,f:mix(3,50)});
  S.box('t2',x0+4*cw,66,cw-8,34,{t:ok?'a ✓':'a ✗',fs:13,f:ok?mix(3,50):mix(8,45),s:ok?GOOD:BAD});
  /* parallel backbone bar + h_new slices */
  range(5).forEach(j=>S.line('pa'+j,x0+j*cw+38,102,x0+j*cw+38,136,{arr:1,w:1.5}));
  S.text('lh',x0-10,160,'h_new',{a:'end',mono:1,fs:12,c:INK2});
  S.box('bb',x0,138,5*cw-8,44,{f:'var(--surface2)',s:'var(--line)',sw:1.5,r:6});
  S.text('bbl',x0+112,160,'ONE parallel backbone pass',{a:'middle',fs:12,c:INK2});
  S.box('hm2',x0+3*cw+2,142,cw-12,36,{t:'h[:,−2:−1]',mono:1,fs:11,f:ok?'var(--surface)':mix(1,45),s:ok?'var(--line)':ACT,sw:ok?1:2});
  S.box('hm1',x0+4*cw+2,142,cw-12,36,{t:'h[:,−1:]',mono:1,fs:11,f:ok?mix(3,45):mix(8,22),s:ok?GOOD:BAD,sw:ok?2:1,dash:!ok});
  /* logits verification row */
  S.line('lg2',x0+3*cw+38,184,x0+3*cw+38,220,{arr:1,w:2,c:ok?GOOD:BAD});
  S.line('lg1',x0+4*cw+38,184,x0+4*cw+38,220,{arr:1,w:2,c:ok?GOOD:INK2,dash:!ok});
  S.text('llg',x0-10,248,'logits_new',{a:'end',mono:1,fs:12,c:INK2});
  S.box('v2',x0+2*cw+44,224,140,48,{t:ok?'logits[:,−2] → "a"\n== t2 (verified ✓)':'logits[:,−2] → "the"\n≠ "a" (rejected ✗)',mono:1,fs:11,f:ok?mix(3,35):mix(8,32),s:ok?GOOD:BAD,sw:1.5});
  S.box('v1',x0+4*cw+28,224,132,48,{t:ok?'logits[:,−1] → "mat"\n= next t3 ✓':'logits[:,−1]\n(discarded)',mono:1,fs:11,f:ok?mix(1,38):'var(--surface2)',s:ok?GOOD:'var(--line)',dash:!ok});
  /* return tuple pill */
  S.pill('ret',102,312,ok?'return ( [t1, t2],  h_new[:, -1:],  t3="mat",  True )':'return ( [t1],  h_new[:, -2:-1],  verified_t2="the",  False )',{fs:12,s:ok?GOOD:BAD,c:ok?GOOD:BAD,b:1});
 },false,{title:'Parallel verify',eq:ok?'logits[:, −2] == t2  ⇒  emit [t1, t2], keep (h[:, −1:], t3)':'logits[:, −2] ≠ t2  ⇒  emit [t1], keep (h[:, −2:−1], verified_t2)',dims:ok?'2 exact tokens / 1 pass  ·  accepted=True':'1 exact token, 0 wasted passes  ·  accepted=False'})]}});
})();
