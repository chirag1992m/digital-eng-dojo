/* Acts 4 and 5: post-training and inference. */
(()=>{const{X,st,f,rng,rand,tr,dot,mm,soft,sum,range,mix,heat}=Explain;
const INK2='var(--ink2)',GOOD='var(--good)',BAD='var(--bad)',TODO='var(--todo)',ACT='var(--act)';
const cells=(S,id,x,y,A,o={})=>A.forEach((t,j)=>S.box(id+j,x+j*(o.w??70),y,(o.w??70)-6,o.h??34,{t,fs:o.fs??13,f:o.f?o.f(t,j):'var(--surface2)',s:o.s?o.s(t,j):undefined,sw:o.sw,o:o.o?o.o(t,j):1,mono:o.mono,b:o.b}));
const lab=(S,id,x,y,t)=>S.text(id,x,y,t,{a:'end',fs:12.5,c:INK2});
const brk=(S,id,x1,x2,y,lbl,o={})=>{const c=o.c||INK2,up=!!o.up,dy=up?-6:6;
 S.line(id+'h',x1,y,x2,y,{c,w:1.5});S.line(id+'l',x1,y,x1,y-dy,{c,w:1.5});S.line(id+'r',x2,y,x2,y-dy,{c,w:1.5});
 S.text(id+'t',(x1+x2)/2,y+(up?-13:14),lbl,{a:'middle',fs:o.fs??11.5,c,b:o.b??0})};

/* ---------- d1_lora ---------- */
X('d1_lora',{idea:'Two tricks behind most fine-tuning. Score only the answer, not the prompt. And do not change the big matrices: learn a small correction next to them.',
params:[{id:'rank',label:'Rank',kind:'toggle',options:[1,2,4],default:2},{id:'train',label:'LoRA state',kind:'toggle',options:['at the start','after training'],default:'after training'}],
build({rank,train}){
 const ids=['Q:','2','+','3','A:','5','end','pad'],P=5,L=7,c=80,x0=90,trd=train!=='at the start',alpha=2*rank,scale=alpha/rank;
 const r=rng(7),W=rand(r,4,5,0.9),A=rand(r,4,rank,0.8),B=rand(r,rank,5,0.9).map(q=>q.map(v=>trd?v:0));
 const AB=mm(A,B),D=AB.map(row=>row.map(v=>scale*v));
 const xv=[1.0,-0.5,0.5,0.0],h0=mm([xv],W)[0],xA=mm([xv],A)[0],dh=mm([xA],B)[0].map(v=>scale*v),h1=h0.map((v,i)=>v+dh[i]);
 const mo={cw:34,ch:26,g:2,fs:11,t:v=>f(v,1)};
 const idxHdr=(S,id,n,y,off=0)=>range(n).forEach(j=>S.text(id+j,x0+j*c+(c-6)/2,y,String(j+off),{a:'middle',fs:11.5,c:INK2,mono:1}));
 const vecStr=v=>'['+v.map(z=>f(z,1)).join(', ')+']';
 return[
 st('One training example: a prompt of 5 tokens (`0..4`), an answer of 2 (`5..6`, ending with `end`), and 1 padding token (`7`) to fill the batch.',
  ['def make_targets'],S=>{
   S.text('t',x0,44,'Prompt, answer, padding',{b:1});
   lab(S,'iL',x0-10,82,'idx');idxHdr(S,'ix',8,82);
   lab(S,'l1',x0-10,119,'ids');cells(S,'i',x0,100,ids,{w:c,h:38,f:(_,j)=>j<P?'var(--surface2)':j<L?mix(1,40):mix(8,14)});
   brk(S,'bp',x0,x0+5*c-6,158,'prompt (0..4)',{c:INK2});
   brk(S,'ba',x0+5*c,x0+7*c-6,158,'answer (5..6)',{c:'var(--s1)',b:1});
   brk(S,'bd',x0+7*c,x0+8*c-6,158,'pad (7)',{c:BAD});
   S.legend('lg',x0,248,[['var(--surface2)','prompt (not scored)',{s:'var(--line)'}],[mix(1,45),'answer (scored)'],[mix(8,25),'padding (ignored)']],{itemW:175});
  },false,{eq:'ids = [prompt (0..4) | answer (5..6) | pad (7)]',dims:'t = 8 · prompt_len = 5 · total_len = 7'}),

 st('A language model predicts the next token. Shifting gives `inputs = ids[:, :-1]` and `targets = ids[:, 1:]`: position `j` of `targets` holds token `pos = j + 1` of `ids`.',
  ['inputs, targets = ids[:, :-1], ids[:, 1:].clone()'],S=>{
   S.text('t',x0,42,'Shifted inputs and targets',{b:1});
   lab(S,'jL',x0-10,76,'j');idxHdr(S,'jx',7,76);
   lab(S,'l1',x0-10,111,'in');cells(S,'i',x0,94,ids.slice(0,-1),{w:c,h:34,f:(_,j)=>j<P?'var(--surface2)':mix(1,40)});
   range(7).forEach(j=>S.line('a'+j,x0+j*c+(c-6)/2,132,x0+j*c+(c-6)/2,162,{arr:1,c:j===4||j===5?GOOD:'var(--line)',w:j===4||j===5?2:1.5}));
   lab(S,'l2',x0-10,185,'target');cells(S,'t',x0,168,ids.slice(1),{w:c,h:34,f:(_,j)=>j+1>=P&&j+1<L?mix(1,35):'var(--surface2)'});
   lab(S,'pL',x0-10,220,'pos=j+1');idxHdr(S,'px',7,220,1);
   brk(S,'bp',x0,x0+4*c-6,246,'pos 1..4: prompt');
   brk(S,'ba',x0+4*c,x0+6*c-6,246,'pos 5..6: answer',{c:'var(--s1)',b:1});
   brk(S,'bd',x0+6*c,x0+7*c-6,246,'pos 7: pad',{c:BAD});
  },false,{eq:'inputs = ids[:, :-1],   targets = ids[:, 1:].clone()',dims:'(b, t=8) → (b, t−1=7)'}),

 st('Keep only positions with `prompt_len <= pos < total_len` and set the rest to `−100` (ignored by cross-entropy). Watch the boundary at `j = 4`: input `A:` is the **last prompt token**, but its target is the **first answer token** `5`, so it counts.',
  ['pos = torch.arange(1, ids.shape[1]','answer = (pos >= prompt_lens','targets[~answer] = ignore_index'],S=>{
   S.text('t',x0,42,'Answer-only masked targets',{b:1});
   lab(S,'jL',x0-10,76,'j');idxHdr(S,'jx',7,76);
   lab(S,'l1',x0-10,111,'in');cells(S,'i',x0,94,ids.slice(0,-1),{w:c,h:34,f:(_,j)=>j<P?'var(--surface2)':mix(1,40),s:(_,j)=>j===4?GOOD:undefined});
   range(7).forEach(j=>S.line('a'+j,x0+j*c+(c-6)/2,132,x0+j*c+(c-6)/2,162,{arr:1,c:j===4||j===5?GOOD:'var(--line)',w:j===4||j===5?2.5:1.2}));
   lab(S,'l2',x0-10,185,'target');cells(S,'t',x0,168,ids.slice(1).map((t,j)=>j+1>=P&&j+1<L?t:'−100'),{w:c,h:34,f:(_,j)=>j+1>=P&&j+1<L?mix(3,45):'var(--surface2)',o:(_,j)=>j+1>=P&&j+1<L?1:.5});
   lab(S,'pL',x0-10,220,'pos=j+1');idxHdr(S,'px',7,220,1);
   brk(S,'ba',x0+4*c,x0+6*c-6,246,'5 ≤ pos < 7 (scored)',{c:GOOD,b:1});
   S.pill('bdg',x0,292,'j = 4 boundary: input "A:" (last prompt) → predicts "5" (first answer) → KEEP',{f:mix(3,20),s:GOOD,c:'var(--ink)',fs:12});
  },false,{eq:'answer = (pos >= prompt_len) & (pos < total_len);   targets[~answer] = −100',dims:'2 of 7 target positions scored'}),

 st('**LoRA.** The base weight matrix `W` is frozen (`requires_grad = False`). Its forward pass `h₀ = x @ W` runs unchanged.',
  ['p.requires_grad = False','self.linear(x)'],S=>{
   S.mat('W',36,108,W,{...mo,n:1,max:1,title:'W (frozen)',shape:'d_in × d_out = 4 × 5'});
   S.box('card',264,96,460,152,{f:'var(--surface2)',s:'var(--line)',sw:1,r:8});
   S.text('ct',284,120,'Frozen base path:  h₀ = x @ W',{b:1,fs:13.5});
   S.text('cx',284,152,`x  (1×4) = ${vecStr(xv)}`,{mono:1,fs:12.5,c:INK2});
   S.text('ch',284,182,`h₀ (1×5) = ${vecStr(h0)}`,{mono:1,fs:12.5});
   S.pill('fr',284,210,'W.requires_grad = False (0 gradient stored)',{f:mix(1,20),s:'var(--s1)',fs:11.5});
  },false,{eq:'h₀ = x Wᵀ     (W frozen: ∂L/∂W not computed)',dims:'x: (1, 4) · W: (4, 5) → h₀: (1, 5)'}),

 st(`Beside \`W\` stand two thin matrices, \`A\` (\`4×${rank}\`) and \`B\` (\`${rank}×5\`), scaled by \`α/r = ${alpha}/${rank} = ${f(scale,0)}\`. ${trd?'Both carry small concrete numbers; at runtime we compute `(x @ A) @ B` so we never materialise a full `d_in × d_out` matrix.':'`A` uses random Kaiming init while **`B` starts at 0**, so `A @ B = 0` at step 0 yet `∂L/∂B = (α/r)(xA)ᵀ(∂L/∂h)` is nonzero immediately.'}`,
  ['self.A = nn.Parameter','nn.init.kaiming_uniform_','self.B = nn.Parameter(torch.zeros'],S=>{
   const xA0=252,xMul=xA0+rank*36+12,xB=xMul+16,yB=108+((4-rank)*28)/2,xSc=xB+5*36+8;
   S.mat('W',36,108,W,{...mo,n:1,max:1,title:'W (frozen)',shape:'4 × 5'});
   S.text('p',232,163,'+',{b:1,fs:20,a:'middle'});
   S.mat('A',xA0,108,A,{...mo,n:4,max:1,title:'A (Kaiming)',shape:`4 × ${rank}`});
   S.text('x',xMul,163,'×',{b:1,fs:18,a:'middle'});
   S.mat('B',xB,yB,B,{...mo,n:5,max:1,title:trd?'B (trained)':'B = 0 (init)',shape:`${rank} × 5`});
   S.pill('sc',xSc,152,`· (α/r = ${f(scale,0)})`,{f:mix(4,28),s:'var(--s4)',c:'var(--ink)',fs:11.5,b:1});
   S.box('run',36,278,688,68,{f:'var(--surface2)',s:'var(--line)',sw:1,r:8});
   S.text('rt',54,298,'Runtime order (never forms a 4×5 ΔW during training):',{b:1,fs:12.5,c:INK2});
   S.text('rf',54,324,`x@A (1×${rank}) = ${vecStr(xA)}  →  ((x@A)@B)·${f(scale,0)} (1×5) = ${vecStr(dh)}`,{mono:1,fs:11.5});
  },false,{eq:`h = x Wᵀ + (α / r) · ((x @ A) @ B)     [α = ${alpha}, r = ${rank}]`,dims:`W: 4×5 · A: 4×${rank} · B: ${rank}×5`,q:{prompt:'Why is B initialised to zero while A uses random (Kaiming) weights?',options:['So Δh = 0 at step 0, while ∂L/∂B = (α/r)(xA)ᵀ(∂L/∂h) is nonzero on step 1','Setting both A = 0 and B = 0 gives the same gradients'],answer:0,why:'If both A and B were zero, ∂L/∂A ∝ Bᵀ = 0 and ∂L/∂B ∝ Aᵀ = 0 — neither matrix would ever move.'}}),

 st(trd?`Multiplying out \`(α/r) · (A @ B)\` gives a \`4×5\` update of **rank ≤ ${rank}**: every row is a linear combination of the ${rank} rows of \`B\`. At inference you can fold \`W_merged = W + (α/r)(A @ B)\` for zero extra latency.`:'With `B = 0`, the effective correction `(α/r) · (A @ B)` is zero everywhere, so the model starts identical to the base model. Switch to “after training” above.',
  ['return self.scale * (x @ self.A @ self.B)','self.linear(x) + self.lora(x)'],S=>{
   S.mat('W',36,108,W,{...mo,n:1,max:1,title:'W (frozen)',shape:'4 × 5'});
   S.text('p',232,163,'+',{b:1,fs:20,a:'middle'});
   S.mat('D',254,108,D,{...mo,n:5,max:1.5,title:`(α/r) · (A @ B)  [rank ≤ ${rank}]`,shape:'4 × 5'});
   S.box('res',462,96,264,158,{f:'var(--surface2)',s:'var(--line)',sw:1,r:8});
   S.text('rt',478,120,'Worked output for x:',{b:1,fs:13});
   S.text('r1',478,148,`h₀ = ${vecStr(h0)}`,{mono:1,fs:11.5,c:INK2});
   S.text('r2',478,172,`Δh = ${vecStr(dh)}`,{mono:1,fs:11.5,c:'var(--s5)'});
   S.text('r3',478,196,`h  = ${vecStr(h1)}`,{mono:1,fs:11.5,b:1});
   S.pill('mg',478,220,'Merge at inference: W + ΔW',{f:mix(3,22),s:GOOD,fs:11});
  },false,{eq:`ΔW = (α / r) · (A @ B),   W_merged = W + ΔW`,dims:`rank(ΔW) ≤ ${rank} · scale α/r = ${f(scale,0)}`}),

 st('For a `192 × 768` linear layer, full fine-tuning trains `147,456` weights (`100%`). LoRA trains `r · (192 + 768) = 960 · r`: `10.4%` at rank 16, `2.6%` at rank 4, and `0.65%` at rank 1. Unloading the adapter restores the exact base model.',
  ['def add_lora(','setattr(module, name, LinearWithLoRA'],S=>{
   S.text('t',70,48,'Trainable parameters for one 192 × 768 layer',{b:1});
   [['full (192×768)',147456,1,'100%'],['rank 16',15360,4,'10.4%'],['rank 4',3840,4,'2.6%'],['rank 1',960,4,'0.65%']].forEach(([t,v,n,pct],i)=>{
    const w=Math.max(4,v/147456*390);
    lab(S,'l'+i,180,98+i*56,t);
    S.box('b'+i,192,86+i*56,w,24,{f:`var(--s${n})`,r:3});
    S.text('n'+i,192+w+10,98+i*56,`${v.toLocaleString('en-US')}  (${pct})`,{b:1,fs:13});
   });
  },false,{eq:'params(LoRA) = r · (d_in + d_out)   vs   params(full) = d_in · d_out',dims:'192 × 768 = 147,456 params · 960 · r for LoRA'})]}});

/* ---------- d2_dpo ---------- */
X('d2_dpo',{idea:'You have pairs of answers and know which one people preferred. DPO turns “A is better than B” into a loss, without training a separate reward model.',
params:[{id:'beta',label:'beta',kind:'range',options:[0.05,0.1,0.3,0.5,1],default:0.3}],
build({beta}){
 const pr=['Help','me:'],cw=['Sure',',','here','it','is'],rj=['No','idea',',','sorry','.'];
 const lpc=[-.9,-.2,-.6,-.4,-.1],lpr=[-1.4,-.8,-.3,-.7,-.2],c=sum(lpc),r=sum(lpr),refc=-2.0,refr=-3.0,c2=-6.2,r2=-19;
 const L=m=>Math.log(1+Math.exp(-beta*m)),sig=m=>1/(1+Math.exp(-m));
 const m1=c-r-(refc-refr),m2=c2-r2-(refc-refr);
 const seq=(S,k,y,w,l,n,t)=>{
  S.text(k+'T',40,y-14,t,{b:1,fs:13.5});
  const all=[...pr,...w],cw0=64;
  cells(S,k,40,y,all,{w:cw0,h:34,f:(_,j)=>j<2?'var(--surface2)':mix(n,38),o:(_,j)=>j<2?.6:1});
  all.forEach((_,j)=>S.text(k+'v'+j,40+j*cw0+(cw0-6)/2,y+48,j<2?'mask 0':f(l[j-2]),{a:'middle',fs:12,c:j<2?INK2:'var(--ink)',mono:j>=2}));
  const tot=sum(l),prob=Math.exp(tot)*100;
  S.box(k+'sb',498,y-2,226,56,{f:'var(--surface2)',s:`var(--s${n})`,sw:1.5,r:6,t:`sum = ${f(tot)} nats\nexp(${f(tot)}) = ${f(prob,1)}%`,fs:12.5,mono:1});
 };
 const ax=(S,m,t)=>{
  const hi=Math.max(Math.ceil(L(-15)*2)/2,1.4),p=S.axes('ax',90,68,550,210,[-15,25],[0,hi],{
   title:'DPO loss vs preference margin',yl:'loss L_DPO (nats)',xl:'margin m over reference (nats)',
   xt:[[-15,'−15'],[-5,'−5'],[0,'0'],[5,'5'],[15,'15'],[25,'25']],
   yt:[[0,'0'],[hi/2,f(hi/2,1)],[hi,f(hi,1)]]});
  S.curve('l',range(81).map(i=>{const x=-15+i/2;return p(x,L(x))}),{w:3});
  const zz=p(0,0),ln2=p(25,Math.log(2));
  S.line('z',zz[0],68,zz[0],278,{dash:1,c:'var(--line)'});
  S.line('ln2',90,ln2[1],640,ln2[1],{dash:1,c:'var(--s4)',w:1.5});
  S.text('ln2t',98,ln2[1]-10,'ln 2 ≈ 0.69 (tie)',{a:'start',fs:11.5,c:'var(--s4)',b:1});
  const e=p(m,L(m)),push=sig(-beta*m),arrL=16+74*push,tx=Math.min(636,e[0]+arrL);
  S.line('sl',e[0]+8,e[1],tx,e[1],{arr:1,c:'var(--s2)',w:2.5});
  S.dot('d',e[0],e[1],8,{f:'var(--s2)'});
  const ly=e[1]<104?e[1]+22:e[1]-18;
  S.text('dl',Math.min(e[0]+14,520),ly,`${t}  (push ${f(100*push,0)}%)`,{b:1,fs:12.5});
 };
 return[
 st('One prompt, two answers. Prompt tokens get `mask = 0` and are skipped. Summing the answer token log-probs gives the whole-answer log-probability—and `exp(sum)` gives its probability (`11.1%` vs `3.3%`).',
  ['labels, mask = labels[:, 1:], answer_mask[:, 1:]','selected = logprobs.gather(-1, labels','return (selected * mask).sum(-1)'],S=>{
   seq(S,'c',74,cw,lpc,3,'Chosen answer  y_w');
   seq(S,'r',196,rj,lpr,8,'Rejected answer  y_l');
   S.legend('lg',40,336,[['var(--surface2)','prompt (mask 0)',{s:'var(--line)'}],[mix(3,45),'chosen answer (mask 1)'],[mix(8,45),'rejected answer (mask 1)']],{itemW:195});
  },false,{eq:'log π(y | x) = Σ_{t ∈ answer} log π(y_t | x, y_<t)',dims:'logits: (b, t, V) → shifted mask → sum → (b,)'}),

 st(`On the log-prob number line, the frozen **reference** already prefers chosen by \`${f(refc)} − (${f(refr)}) = +1.0\` nat. The policy prefers it by \`${f(c)} − (${f(r)}) = +1.2\` nats. Only the **extra** margin \`m = +0.2\` counts as learning.`,
  ['model_logratios = model_chosen','ref_logratios = ref_chosen'],S=>{
   S.text('t',50,34,'Log-probabilities on one number line, then net margin',{b:1});
   const nx=v=>130+(v-(-3.7))/2.0*570;
   S.line('nl',130,174,700,174,{c:'var(--line)',w:1.5});
   [-3.5,-3.0,-2.5,-2.0].forEach((v,i)=>{S.line('tk'+i,nx(v),170,nx(v),178,{c:'var(--line)'});S.text('tl'+i,nx(v),190,f(v,1),{a:'middle',fs:11.5,c:INK2})});
   lab(S,'rfL',118,86,'reference');
   S.line('rfl',nx(refr),86,nx(refc),86,{c:'var(--s4)',w:3});
   S.dot('rfr',nx(refr),86,7,{f:'var(--s8)'});S.text('rfrt',nx(refr),68,`ref_r ${f(refr)}`,{a:'middle',fs:11.5,c:INK2});
   S.dot('rfc',nx(refc),86,7,{f:'var(--s3)'});S.text('rfct',nx(refc),68,`ref_c ${f(refc)}`,{a:'middle',fs:11.5,c:INK2});
   S.text('rfg',(nx(refr)+nx(refc))/2,102,'Δ_ref = +1.0',{a:'middle',fs:11.5,b:1,c:'var(--s4)'});
   lab(S,'piL',118,142,'model π');
   S.line('pil',nx(r),142,nx(c),142,{c:'var(--s1)',w:3});
   S.dot('pir',nx(r),142,7,{f:'var(--s8)'});S.text('pirt',nx(r),124,`π_r ${f(r)}`,{a:'middle',fs:11.5,c:INK2});
   S.dot('pic',nx(c),142,7,{f:'var(--s3)'});S.text('pict',nx(c),124,`π_c ${f(c)}`,{a:'middle',fs:11.5,c:INK2});
   S.text('pig',(nx(r)+nx(c))/2,158,'Δ_π = +1.2',{a:'middle',fs:11.5,b:1,c:'var(--s1)'});
   const bx=220,sc=190;
   lab(S,'ml',bx-10,238,'Δ_π');S.box('mb',bx,222,(c-r)*sc,30,{t:`+${f(c-r)}`,f:mix(1,48),fs:12.5,b:1});
   lab(S,'rl',bx-10,278,'Δ_ref');S.box('rb',bx,262,(refc-refr)*sc,30,{t:`+${f(refc-refr)}`,f:mix(4,45),fs:12.5,b:1});
   lab(S,'dl',bx-10,318,'margin m');S.box('db',bx+(refc-refr)*sc,302,m1*sc,30,{f:mix(2,55),s:'var(--s2)',sw:1.5});
   S.text('dt',bx+(refc-refr)*sc+m1*sc+10,318,`+${f(m1)} nat`,{b:1,fs:13,c:'var(--s2)'});
  },false,{eq:'m = (log π(y_w) − log π(y_l)) − (log π_ref(y_w) − log π_ref(y_l))',dims:'Δ_π = +1.2 · Δ_ref = +1.0 → m = +0.2 nats'}),

 st(`The loss is \`−log σ(β · m)\`. At margin \`m = +0.2\` it is **${f(L(m1),2)}**, close to \`ln 2 ≈ 0.69\` (a tie). The gradient \`−β · σ(−β m)\` pushes the dot rightward.`,
  ['loss = -F.logsigmoid(beta'],S=>ax(S,m1,'start'),false,{eq:'L_DPO = −log σ(β · m),   ∂L/∂m = −β · σ(−β m)',dims:`β = ${beta} · m = +0.2 · L = ${f(L(m1),2)} nats`}),

 st(`After training the margin is **${f(m2,1)}**. With \`β = ${beta}\`, the loss is **${f(L(m2),2)}** and the remaining gradient weight \`σ(−β m)\` is **${f(100*sig(-beta*m2),0)}%** of its maximum. ${beta<.5?'A small β keeps pushing for a long time, so the model drifts further from the reference.':'A large β is satisfied early, keeping the policy close to the reference.'}`,
  ['loss = -F.logsigmoid(beta'],S=>ax(S,m2,'after training'),false,{eq:`L_DPO = −log σ(${beta} · ${f(m2,1)}) = ${f(L(m2),2)},   σ(−β m) = ${f(100*sig(-beta*m2),0)}%`,dims:`β = ${beta} · m = ${f(m2,1)} nats`}),

 st('**Look at what is not in the loss.** Only the difference matters. Here the chosen answer became *less* likely too (from `−2.2` to `−6.2`), while rejected fell faster (`−3.4` to `−19.0`). The gap grew from `1.2` to `12.8`, so the loss looks great.',
  ['chosen_rewards = (model_chosen - ref_chosen)','rejected_rewards = (model_rejected'],S=>{
   S.text('t',90,34,'Sequence log-probability (0 baseline at top)',{b:1});
   const yt=[[0,'0'],[-5,'−5'],[-10,'−10'],[-15,'−15'],[-20,'−20']];
   S.bars('b',150,80,[c,r],{w:74,g:18,h:200,max:20,f:(_,i)=>`var(--s${i?8:3})`,t:v=>f(v),yt,l:['chosen','rejected'],ly:236});
   S.bars('a',450,80,[c2,r2],{w:74,g:18,h:200,max:20,f:(_,i)=>`var(--s${i?8:3})`,t:v=>f(v),l:['chosen','rejected'],ly:236});
   S.text('l1',233,58,'before',{a:'middle',b:1,fs:13});S.text('l2',533,58,'after',{a:'middle',b:1,fs:13});
   // Gap brackets between chosen and rejected depths
   const yb1=80+(-c)/20*200,yb2=80+(-r)/20*200,ya1=80+(-c2)/20*200,ya2=80+(-r2)/20*200;
   S.line('gb',326,yb1,326,yb2,{c:ACT,w:2});S.line('gb1',320,yb1,326,yb1,{c:ACT});S.line('gb2',320,yb2,326,yb2,{c:ACT});
   S.text('gbt',332,(yb1+yb2)/2,'Δ = 1.2',{fs:12,b:1,c:ACT});
   S.line('ga',626,ya1,626,ya2,{c:ACT,w:2});S.line('ga1',620,ya1,626,ya1,{c:ACT});S.line('ga2',620,ya2,626,ya2,{c:ACT});
   S.text('gat',632,(ya1+ya2)/2,'Δ = 12.8',{fs:12,b:1,c:ACT});
   S.legend('lg',150,354,[['var(--s3)','chosen (y_w)'],['var(--s8)','rejected (y_l)']],{itemW:160});
  },false,{eq:'m = (log π(y_w) − log π(y_l)) − Δ_ref   (both can drop together!)',dims:'before Δ = 1.2 → after Δ = 12.8 · chosen fell −4.0 nats',q:{prompt:'Can the DPO loss go close to zero while the chosen answer becomes LESS likely?',options:['Yes—as long as the rejected answer drops even faster','No—minimising DPO always raises chosen probability'],answer:0,why:'DPO depends only on the difference `log p(chosen) − log p(rejected)`, so both can fall together.'}}),

 st('So where did the probability go? To texts that are in neither column (`85.6% → 99.8%`). That is why you should log chosen and rejected rewards separately and watch held-out loss.',
  ['return loss, chosen_rewards, rejected_rewards'],S=>{
   S.text('t',70,40,'Probability mass over all possible answers',{b:1});
   [['before',[.111,.033,.856],'chosen 11.1% · rej 3.3%','85.6%'],['after',[.002,.0001,.9979],'chosen 0.2% · rej 0.01%','99.8%']].forEach(([n,p,leftLbl,rightLbl],k)=>{
    let x=150,y=102+k*108;lab(S,'l'+k,138,y+23,n);
    p.forEach((v,i)=>{
     const w=Math.max(i===0&&k?4:i===1&&k?2:3,v*540);
     S.box(`s${k}${i}`,x,y,w,46,{f:i<2?`var(--s${i?8:3})`:'var(--surface2)',s:i<2?undefined:'var(--line)',sw:1,t:i===2?`everything else (${rightLbl})`:'',fs:13});
     x+=w+2;
    });
    S.text('an'+k,150,y-12,leftLbl,{fs:12,b:1,c:k?BAD:'var(--ink2)'});
   });
   S.legend('lg',150,322,[['var(--s3)','chosen (y_w)'],['var(--s8)','rejected (y_l)'],['var(--surface2)','everything else (neither answer)',{s:'var(--line)'}]],{itemW:160});
  },false,{eq:'Σ_y π(y | x) = 1   ⇒   π(other) = 1 − π(y_w) − π(y_l)',dims:'chosen: 11.1% → 0.2% · other: 85.6% → 99.8%'})]}});

/* ---------- GRPO helpers, shared by d3 and d5 ---------- */
const stat=r=>{const m=sum(r)/r.length;return[m,Math.sqrt(sum(r.map(v=>(v-m)**2))/(r.length-1))]};
const align=(S,bad,opts={})=>{
 const T=['2','+','3','=','5','.'],w=86,x0=150;
 S.text('t',50,30,bad?'Broken: logits[:, 1:] reads AFTER each token':'Aligned: logits[:, :-1] predicts tokens[:, 1:]',{b:1});
 lab(S,'ixL',x0-10,64,'idx');
 T.forEach((_,j)=>S.text('ix'+j,x0+j*w+(w-6)/2,64,String(j),{a:'middle',fs:11.5,c:INK2,mono:1}));
 lab(S,'l1',x0-10,98,'tokens');
 cells(S,'k',x0,80,T,{w,h:36,f:(_,j)=>j>3?mix(3,45):'var(--surface2)'});
 brk(S,'bt',x0+w,x0+6*w-6,126,'tokens[:, 1:]  (targets, len t−1 = 5)',{c:GOOD,b:1});
 lab(S,'l2',x0-10,230,'logits');
 T.forEach((t,j)=>S.box('o'+j,x0+j*w,212,w-6,36,{t:'after '+t,fs:12,f:mix(1,35),s:bad&&j===0?undefined:bad&&j>0?BAD:!bad&&j<5?ACT:undefined,sw:1.2,o:(bad&&j===0)||(!bad&&j===5)?.4:1}));
 T.forEach((_,j)=>S.text('ox'+j,x0+j*w+(w-6)/2,262,String(j),{a:'middle',fs:11.5,c:INK2,mono:1}));
 if(bad)brk(S,'bl',x0+w,x0+6*w-6,282,'logits[:, 1:]  (WRONG slice: 1..5)',{c:BAD,b:1});
 else brk(S,'bl',x0,x0+5*w-6,282,'logits[:, :-1]  (slice: 0..4)',{c:ACT,b:1});
 range(5).forEach(j=>{
  const from=bad?j+1:j;
  S.line('a'+j,x0+from*w+40,208,x0+(j+1)*w+40,148,{arr:1,w:j>2?3:1.5,c:j>2?(bad?BAD:GOOD):'var(--line)'});
 });
 if(opts.prob){
  S.pill('pr',150,334,bad?'P("5" | "2+3=5") = 0.002  — asks if "5" repeats itself!':'P("5" | "2+3=") = 0.45  — matches sampling probability!',
   {f:bad?mix(8,22):mix(3,22),s:bad?BAD:GOOD,c:'var(--ink)',fs:12,b:1});
 }
};

/* ---------- d3_grpo ---------- */
X('d3_grpo',{idea:'The model answers each question several times and a checker marks every answer. Answers that beat the average of their own group become more likely.',
params:[{id:'clip',label:'Clip range',kind:'toggle',options:[0.1,0.2,0.4],default:0.2},{id:'bonus',label:'Reward',kind:'toggle',options:['exact answer','+0.5 per comma'],default:'exact answer'}],
build({clip,bonus}){
 const hack=bonus!=='exact answer',ans=[['10, 12.','10, 13.','9, 9.',',,,,,.'],['7, 9.','7, 8.','6, 8.',',,,,,.']],ok=[[1,0,0,0],[0,1,0,0]],co=[[1,1,1,5],[1,1,1,5]];
 const R=ok.map((g,i)=>g.map((v,j)=>v+(hack?.5*co[i][j]:0))),stats=R.map(stat),adv=R.map((r,i)=>r.map(v=>(v-stats[i][0])/(stats[i][1]+1e-4))),Q=['7 + 3 + 2 =','4 + 3 + 1 ='];
 const tab=(S,k)=>{
  S.text('t',36,30,k>1?'Group-relative advantages':k?'Rewards and group stats (unbiased std, G−1)':'Rollouts grouped by prompt',{b:1});
  ans.forEach((g,i)=>{
   const y=72+i*126,[m,s]=stats[i];
   S.text('q'+i,36,y,Q[i],{mono:1,fs:13.5,b:1});
   g.forEach((a,j)=>{
    const v=k>1?adv[i][j]:R[i][j];
    S.box(`a${i}${j}`,202+j*134,y-18,124,34,{t:a,mono:1,fs:12.5});
    if(k)S.box(`r${i}${j}`,202+j*134,y+22,124,30,{t:k>1?(v>=0?'+':'')+f(v,2):f(v),f:k>1?heat(v,1.7,3):v?mix(3,Math.min(55,20+v*18)):'var(--surface2)',b:1,fs:12.5,mono:1});
   });
   if(k>=1){
    S.text('m'+i,36,y+28,`mean ${f(m,2)}`,{b:1,fs:12.5,c:INK2});
    S.text('s'+i,36,y+46,`std  ${f(s,2)}`,{b:1,fs:12.5,c:INK2});
   }
  });
  if(k===2){
   const wi=hack?3:0,[m0,s0]=stats[0],r0=R[0][wi],a0=adv[0][wi];
   S.pill('wk',36,328,`Worked (prompt 1, #${wi+1}): (${f(r0)} − ${f(m0,2)}) / (${f(s0,2)} + 1e-4) = ${a0>=0?'+':''}${f(a0,2)}`,{f:mix(3,18),s:GOOD,c:'var(--ink)',fs:12});
  }
 };
 const cl=(S,a,rt)=>{
  const p=S.axes('ax',90,70,550,204,[.4,1.8],a>0?[-.2,2.0]:[-2.0,.2],{
   title:a>0?'Good answer (A = +1): upward push caps at 1 + ε':'Bad answer (A = −1): downward push caps at 1 − ε',
   yl:'objective',xl:'ratio ρ = exp(logp − old_logp)',y0:true,
   xt:[[.4,'0.4'],[.8,'0.8'],[1,'1.0'],[1.2,'1.2'],[1.4,'1.4'],[1.8,'1.8']],
   yt:a>0?[[0,'0'],[.5,'0.5'],[1,'1.0'],[1.5,'1.5'],[2,'2.0']]:[[-2,'−2.0'],[-1.5,'−1.5'],[-1,'−1.0'],[-.5,'−0.5'],[0,'0']]});
  const o=x=>Math.min(x*a,Math.max(1-clip,Math.min(1+clip,x))*a);
  [[1-clip,'1−ε',TODO],[1,'1',INK2],[1+clip,'1+ε',TODO]].forEach(([vx,lbl,col],i)=>{
   const gx=p(vx,0)[0];S.line('g'+i,gx,70,gx,274,{dash:1,c:col,w:1.2});S.text('gt'+i,gx,60,lbl,{a:'middle',fs:11,c:col,b:i!==1});
  });
  S.curve('u',range(29).map(i=>{const x=.4+i*.05;return p(x,x*a)}),{c:'var(--line)',dash:1,w:2});
  S.curve('o',range(57).map(i=>{const x=.4+i*.025;return p(x,o(x))}),{w:3.5,c:'var(--s1)'});
  const e=p(rt,o(rt));S.dot('d',e[0],e[1],8,{f:'var(--s2)'});
  S.text('dl',Math.min(e[0]+14,545),e[1]+(a>0?20:-18),`ρ = ${f(rt,2)}  (obj = ${f(o(rt),2)})`,{b:1,fs:12.5});
  S.legend('lg',90,348,[['var(--line)','unclipped ρ·A',{dash:1}],['var(--s1)','min(ρ·A, clip(ρ, 1−ε, 1+ε)·A)',{line:1}]],{itemW:170});
 };
 return[
 st('Two prompts, four sampled answers each (`G = 4`). Rollouts of the same prompt sit adjacent in the batch and form one **group**.',
  ['r = rewards.view(-1, group_size)'],S=>tab(S,0),false,{eq:'r = rewards.view(num_prompts, G)',dims:'2 prompts × G = 4 rollouts = 8 total'}),

 st(hack?'A checker gives `1` for an exact answer plus `+0.5` per comma “to encourage reasoning”. The answer made purely of commas now earns the highest reward (`2.5`).':'A deterministic checker gives `1` for a correct result and `0` otherwise. We compute each group’s mean and **unbiased std (`G − 1`)**.',
  ['rewards: (num_prompts * group_size,)'],S=>tab(S,1),false,{eq:'μ_g = mean(r_g),   σ_g = √( Σ (r_{g,i} − μ_g)² / (G − 1) )',dims:`group 0: μ=${f(stats[0][0],2)}, σ=${f(stats[0][1],2)} · G=4`}),

 st(`Subtract the group mean and divide by \`std + 1e-4\`. ${hack?'The comma-spam answer gets the highest advantage, so the policy learns to spam commas—classic reward hacking.':'Every rollout is judged only against its own prompt’s group; if all rewards agree, every advantage is 0.'}`,
  ['adv = (r - r.mean(dim=1'],S=>tab(S,2),false,{eq:'A_{g,i} = (r_{g,i} − μ_g) / (σ_g + 10⁻⁴)',dims:'advantages: (num_prompts · G,) → broadcast (b, 1)'}),

 st('Now the token probabilities. Position `t` of `logits` predicts token `t + 1`. So `logp` of `tokens[:, 1:]` comes from `logits[:, :-1]`.',
  ['logits[:, :-1]','logprobs.gather(-1, tokens[:, 1:]'],S=>align(S,false),false,{eq:'logp[b, j] = log_softmax(logits[b, j])[tokens[b, j + 1]]',dims:'logits[:, :-1]: (b, t−1, V) → logp: (b, t−1)'}),

 st('The same rollouts are reused for multiple gradient steps. The importance **ratio** `ρ = exp(logp − old_logp.detach())` compares new vs sampling probability; it begins at `ρ = 1.0`.',
  ['ratio = torch.exp(logp - old_logp'],S=>cl(S,1,1),false,{eq:'ρ = exp(logp − stopgrad(old_logp))',dims:`clip ε = ${clip} · starts at ρ = 1.0`}),

 st(`For a good answer (\`A > 0\`), once \`ρ\` passes \`1 + ε = ${f(1+clip)}\`, the clipped branch flattens: zero further reward for pushing that token harder.`,
  ['torch.minimum(ratio * adv'],S=>cl(S,1,1+clip+.25),false,{eq:'obj = min(ρ · A, clip(ρ, 1−ε, 1+ε) · A)    [A = +1]',dims:`capped above ρ = ${f(1+clip)} (slope = 0)`}),

 st(`For a bad answer (\`A < 0\`), downward pushes stop below \`1 − ε = ${f(1-clip)}\`. Notice the right side: if a bad answer accidentally becomes *more* likely (\`ρ > 1 + ε\`), \`min()\` keeps the unclipped slope so mistakes are always corrected.`,
  ['torch.minimum(ratio * adv'],S=>cl(S,-1,1-clip-.2),false,{eq:'obj = min(ρ · A, clip(ρ, 1−ε, 1+ε) · A)    [A = −1]',dims:`capped below ρ = ${f(1-clip)} · uncapped above 1`,q:{prompt:'When advantage A < 0 and ratio ρ rises above 1 + ε, why does min(ρ·A, clip(ρ)·A) NOT flatten out?',options:['Because ρ·A is more negative than (1+ε)·A, so min() picks the unclipped branch and keeps pushing probability down','Because negative advantages disable clipping completely'],answer:0,why:'Clipping stops good updates from going too far (ρ < 1−ε for A < 0), while min() always lets the optimiser undo moves in the wrong direction.'}}),

 st('Finally, average over the **`t − 1 = 7` shifted token positions** (`tokens[:, 1:]`) where `gen_mask == 1`. Prompt and padding leave both the numerator **and** the divisor.',
  ['return -(objective * gen_mask).sum() / gen_mask.sum()'],S=>{
   const raw=['2','+','3','=','5','.','pad','pad'],shifted=raw.slice(1),w=76,x0=120;
   S.text('t',50,36,'Shifted tokens (t − 1 = 7) and gen_mask',{b:1});
   lab(S,'rL',x0-10,82,'tokens (t=8)');
   cells(S,'rk',x0,64,raw,{w,h:32,f:(_,j)=>j===0?'var(--surface2)':j>3&&j<6?mix(3,45):'var(--surface2)',o:(_,j)=>j===0?.45:1});
   S.text('p0',x0+35,108,'prefix only',{a:'middle',fs:10.5,c:INK2});
   range(7).forEach(j=>S.line('sh'+j,x0+(j+1)*w+35,100,x0+j*w+35,134,{arr:1,c:j===3||j===4?GOOD:'var(--line)',w:1.5}));
   lab(S,'sL',x0-10,156,'tokens[:,1:]');
   cells(S,'sk',x0,138,shifted,{w,h:36,f:(_,j)=>j===3||j===4?mix(3,45):'var(--surface2)'});
   range(7).forEach(j=>S.text('si'+j,x0+j*w+35,186,String(j),{a:'middle',fs:11,c:INK2,mono:1}));
   lab(S,'mL',x0-10,224,'gen_mask');
   cells(S,'m',x0,206,shifted.map((_,j)=>j===3||j===4?1:0),{w,h:36,f:t=>t?mix(3,45):'var(--surface2)',mono:1,b:1});
   brk(S,'bg',x0+3*w,x0+5*w-6,258,'2 generated positions scored (÷ 2, not ÷ 7)',{c:GOOD,b:1});
   S.pill('sm',x0,308,'L_GRPO = −(obj[3] + obj[4]) / 2',{f:mix(3,20),s:GOOD,c:'var(--ink)',fs:12.5,b:1});
  },false,{eq:'L_GRPO = − Σ (obj · gen_mask) / Σ gen_mask',dims:'tokens: (b, t=8) · logp, gen_mask: (b, t−1=7) · Σ gen_mask = 2'})]}});

/* ---------- d4_distill ---------- */
X('d4_distill',{idea:'A large model does not only know the right next word. It also knows how wrong the other words are. A small model learns faster from that than from the word alone.',
params:[{id:'T',label:'Temperature',kind:'toggle',options:[1,2,4],default:1}],
build({T}){
 const W=['mat','sofa','floor','roof','moon'],tl=[3.2,2.4,2.0,.6,-1.5],sl=[1.2,1.6,.4,.9,.3];
 const t=soft(tl),s=soft(sl),tt=soft(tl,T),ss=soft(sl,T),two=[.49,.005,.005,.495,.005],one=[.96,.01,.01,.01,.01],wide=[.25,.16,.18,.25,.16];
 const kl=(p,q)=>sum(p.map((v,i)=>v*Math.log(v/q[i])));
 const termsF=tt.map((p,i)=>T*T*p*Math.log(p/ss[i])),kf=sum(termsF);
 const termsR=s.map((p,i)=>p*Math.log(p/t[i])),kr=sum(termsR);
 const o={w:44,g:14,h:172,max:1.0,l:W,t:v=>f(v,2),ty:58,yt:[[0,'0'],[.5,'0.5'],[1,'1.0']]};
 const A=(S,a,b,ta,tb,na=1,nb=2,showZ=false)=>{
  S.text('p',60,24,'Prompt: “The cat sat on the …”',{b:1});
  S.bars('a',76,268,a,{...o,n:na,title:ta});
  S.bars('b',426,268,b,{...o,n:nb,title:tb});
  if(showZ){
   lab(S,'za',68,306,`z_T/${T}`);tl.forEach((v,i)=>S.text('zat'+i,76+i*58+22,306,f(v/T,1),{a:'middle',fs:11.5,mono:1,c:INK2}));
   lab(S,'zb',418,306,`z_S/${T}`);sl.forEach((v,i)=>S.text('zbt'+i,426+i*58+22,306,f(v/T,1),{a:'middle',fs:11.5,mono:1,c:INK2}));
   S.pill('ts',76,334,`Temperature T = ${T}  ⇒  gradients shrink ~1/T² = 1/${T*T}, restored by × T² = ${T*T}`,{f:mix(4,22),s:'var(--s4)',c:'var(--ink)',fs:11.5});
  }
 };
 const maxF=T===1?.55:T===2?.95:1.65;
 const ytF=T===1?[[-.2,'−0.2'],[0,'0'],[.2,'+0.2'],[.4,'+0.4']]:T===2?[[-.4,'−0.4'],[0,'0'],[.4,'+0.4'],[.8,'+0.8']]:[[-1,'−1.0'],[0,'0'],[.8,'+0.8'],[1.6,'+1.6']];
 return[
 st(`**Hard label.** Ordinary cross-entropy only sees the one ground-truth word \`mat\`, giving loss \`−log(${f(s[0],2)}) = ${f(-Math.log(s[0]),2)}\` nats. The other four words get zero relative signal.`,
  ['return F.cross_entropy(student_logits'],S=>A(S,[1,0,0,0,0],s,'Hard label (one-hot)','Student p_S'),false,{eq:'L_hard = −log p_S("mat")',dims:`p_S("mat") = ${f(s[0],2)} · L_hard = ${f(-Math.log(s[0]),2)} nats`}),

 st('**Soft label.** The teacher outputs a full probability row: `sofa` (`0.25`) and `floor` (`0.16`) are plausible continuations, while `moon` (`0.005`) is nonsense. One token now supervises all five classes.',
  ['t = torch.log_softmax(teacher_logits.detach()'],S=>A(S,t,s,'Teacher p_T (detached)','Student p_S'),false,{eq:'p_T = softmax(stopgrad(z_T)),   p_S = softmax(z_S)',dims:'(b, t, vocab=5) · teacher frozen'}),

 st(`Dividing both logits by \`T = ${T}\` flattens the peaks. ${T>1?`At T = ${T}, \`z / T\` shrinks so unlikely words like \`roof\` and \`moon\` become visible.`:'At T = 1 nothing changes—toggle T = 2 or 4 above to lift the tail.'} Because softer logits scale gradients by \`~1/T²\`, Forward KL multiplies the loss by \`T² = ${T*T}\`.`,
  ['s = torch.log_softmax(student_logits / temperature','* temperature**2'],S=>A(S,tt,ss,`Teacher p_T (T = ${T})`,`Student p_S (T = ${T})`,1,2,true),false,{eq:`p^(T) = softmax(z / ${T}),   loss scaled by T² = ${T*T}`,dims:`T = ${T} · T² = ${T*T}`}),

 st(`**Forward KL** sums \`T² · p_T^(T) · log(p_T^(T) / p_S^(T))\` word by word: these five bars sum **exactly** to **${f(kf,2)}**. Individual bars can be **negative** (orange, where \`q > p\` locally), yet Gibbs’ inequality guarantees the total sum is always \`≥ 0\`.`,
  ['(t.exp() * (t - s)).sum(-1)'],S=>{
   S.text('p',60,24,`Forward KL contributions (including T² = ${T*T}) — sum = ${f(kf,2)}`,{b:1});
   S.bars('a',118,196,termsF,{w:76,g:30,h:108,max:maxF,l:W,t:v=>(v>0?'+':'')+f(v,2),yt:ytF,ty:52,title:`T² · p_T · log(p_T / p_S)   [sum = ${f(kf,2)}]`});
   S.text('nt',118,324,'Orange bars (< 0) occur where student q > teacher p; total KL is always ≥ 0.',{fs:12,c:INK2});
   S.legend('lg',118,350,[['var(--s1)','positive (teacher p > student q)'],['var(--s2)','negative (student q > teacher p)']],{itemW:230});
  },false,{eq:`L_fwd = T² · Σ_v p_T^(T)(v) · log(p_T^(T)(v) / p_S^(T)(v))`,dims:`T = ${T} · T² = ${T*T} · sum = ${f(kf,2)}`}),

 st(`**Reverse KL** (at \`T = 1\`) weights by the **student** instead: \`Σ p_S · log(p_S / p_T) = ${f(kr,2)}\`. It heavily punishes putting student mass on \`roof\` and \`moon\` where the teacher is near zero.`,
  ['(s.exp() * (s - t)).sum(-1)'],S=>{
   S.text('p',60,24,`Reverse KL contributions at T = 1 — sum = ${f(kr,2)}`,{b:1});
   S.bars('a',118,200,termsR,{w:76,g:30,h:110,max:.38,n:4,l:W,t:v=>(v>0?'+':'')+f(v,2),yt:[[-.2,'−0.2'],[0,'0'],[.2,'+0.2'],[.35,'+0.35']],ty:52,title:`p_S · log(p_S / p_T)  at T = 1   [sum = ${f(kr,2)}]`});
   S.text('nt',118,326,'Notice roof (+0.27) and moon (+0.30) dominate: student is punished for hallucinating.',{fs:12,c:INK2});
   S.legend('lg',118,352,[['var(--s4)','positive (student q > teacher p)'],['var(--s2)','negative (teacher p > student q)']],{itemW:230});
  },false,{eq:'L_rev = Σ_v p_S(v) · log(p_S(v) / p_T(v))    (T = 1)',dims:`T = 1 · sum = ${f(kr,2)}`}),

 st(`Mode-covering vs mode-seeking. For a bimodal teacher (\`mat\` and \`roof\`), **spreading out** wins Forward KL (${f(kl(two,wide),2)} vs ${f(kl(two,one),2)}), while **committing to one mode** wins Reverse KL (${f(kl(one,two),2)} vs ${f(kl(wide,two),2)}).`,
  ['def forward_kl','def reverse_kl'],S=>{
   const L5=['mat','sofa','flr','roof','moon'],q={w:30,g:8,h:146,max:1,l:L5,ty:56,t:v=>v<.03?'':f(v,2)};
   S.text('p',46,24,'Bimodal teacher vs two capacity-limited students',{b:1});
   S.bars('a',52,250,two,{...q,n:1,title:'Teacher (2 modes)',yt:[[0,'0'],[.5,'0.5'],[1,'1.0']]});
   S.bars('b',292,250,wide,{...q,n:2,title:'Student spreads out'});
   S.bars('c',532,250,one,{...q,n:3,title:'Student commits'});
   S.text('n1',292,292,`fwd ${f(kl(two,wide),2)}  ·  rev ${f(kl(wide,two),2)}`,{fs:12.5,mono:1});
   S.pill('w1',292,312,'Fwd KL winner (mode-covering)',{f:mix(1,22),s:'var(--s1)',c:'var(--ink)',fs:11});
   S.text('n2',532,292,`fwd ${f(kl(two,one),2)}  ·  rev ${f(kl(one,two),2)}`,{fs:12.5,mono:1});
   S.pill('w2',532,312,'Rev KL winner (mode-seeking)',{f:mix(3,24),s:GOOD,c:'var(--ink)',fs:11});
  },false,{eq:'Fwd KL(p_T‖p_S): cover all modes   vs   Rev KL(p_S‖p_T): pick one clean mode',dims:'two-mode teacher: 0.49 mat, 0.50 roof',q:{prompt:'A small student cannot represent both modes of a bimodal teacher. Which objective makes it commit cleanly to one mode instead of averaging across low-probability words between them?',options:['Reverse KL: KL(p_S || p_T)','Forward KL: KL(p_T || p_S)'],answer:0,why:'Reverse KL weights by p_S, heavily penalising probability placed where p_T ≈ 0, while allowing the student to ignore one of the teacher’s modes.'}}),

 st('**On-policy distillation.** When the student generates alone, it wanders into off-distribution contexts (like `“sat on the moon”`). On-policy training lets the student write, has the **detached** teacher grade every token, and sends Reverse KL gradients only into the student.',
  ['t = torch.log_softmax(teacher_logits.detach(), dim=-1)','def reverse_kl'],S=>{
   S.text('t',60,34,'On-policy loop on student’s own off-distribution tokens',{b:1});
   cells(S,'ex',60,58,['The','cat','sat','on','the','moon'],{w:94,h:32,f:(_,j)=>j===5?mix(8,48):'var(--surface2)',s:(_,j)=>j===5?BAD:undefined});
   S.text('exn',628,74,'← off-dist!',{fs:12,b:1,c:BAD});
   S.box('st',70,150,146,58,{t:'student writes\n(trainable)',fs:12.5,f:mix(2,38),s:'var(--s2)'});
   S.box('tx',304,150,146,58,{t:'student rollout\n(on-policy)',fs:12.5});
   S.box('te',538,150,156,58,{t:'teacher grades\n(frozen)',fs:12.5,f:mix(1,36),s:'var(--s1)'});
   S.pill('dt',544,116,'stopgrad (teacher.detach())',{f:mix(8,18),s:BAD,c:BAD,fs:11,b:1});
   S.line('a',220,179,298,179,{arr:1,w:2});S.line('b',454,179,532,179,{arr:1,w:2});
   S.line('c1',616,212,616,282,{c:GOOD,w:2});S.line('c2',616,282,143,282,{c:GOOD,w:2});S.line('c3',143,282,143,214,{arr:1,c:GOOD,w:2});
   S.text('cl',380,302,'Reverse KL gradients → student only (teacher receives no grad)',{a:'middle',fs:12.5,b:1,c:GOOD});
  },false,{eq:'∇_{θ_S} KL(p_S || stopgrad(p_T))   on x ~ p_S',dims:'teacher.detach() required in both forward_kl and reverse_kl'})]}});

/* ---------- d5_incident ---------- */
X('d5_incident',{idea:'A GRPO job that runs for 80 steps and learns nothing. The rewards are right. Two lines in the loss are not.',
params:[{id:'pad',label:'Padding tokens',kind:'toggle',options:[1,3,5],default:3}],
build({pad}){
 // Raw tokens have length t = 6 + pad; shifted tokens[:, 1:] and gen_mask have length t - 1 = 5 + pad!
 // Within ONE rollout, advantage A is a scalar (here A = +1.0) and ratio = exp(logp - old_logp) > 0,
 // so every token's objective min(ratio*A, clip(ratio)*A) is strictly positive (uniform sign)!
 const shifted=['+','3','=','5','.',...range(pad).map(()=>'pad')],N=shifted.length;
 const ratios=[1.02,0.98,1.05,1.12,1.08,0.95,1.03,0.97,1.01,0.99].slice(0,N);
 const obj=ratios.map(r=>r*1.0),w=Math.min(68,Math.floor(570/N)),x0=120,gen=j=>j===3||j===4;
 const m=(obj[3]+obj[4])/2,a=sum(obj)/N,sigPct=Math.round(100*2/N);
 const msk=(S,bad)=>{
  S.text('t',x0,32,bad?`Broken: objective.mean() over all ${N} shifted positions`:`Fixed: masked mean over 2 generated tokens only`,{b:1});
  lab(S,'ixL',x0-10,64,'idx');
  shifted.forEach((_,j)=>S.text('ix'+j,x0+j*w+(w-6)/2,64,String(j),{a:'middle',fs:11,c:INK2,mono:1}));
  lab(S,'tl',x0-10,96,'tokens[:,1:]');
  cells(S,'k',x0,78,shifted,{w,h:34,f:(_,j)=>gen(j)?mix(3,45):'var(--surface2)'});
  lab(S,'ml',x0-10,146,'gen_mask');
  cells(S,'gm',x0,128,shifted.map((_,j)=>gen(j)?'1':'0'),{w,h:34,f:(_,j)=>gen(j)?mix(3,40):'var(--surface2)',mono:1,b:1});
  lab(S,'ol',x0-10,196,'obj (A=+1)');
  cells(S,'o',x0,178,obj.map(v=>'+'+f(v,2)),{w,h:34,fs:11.5,mono:1,f:(_,j)=>bad||gen(j)?mix(gen(j)?3:1,38):'var(--surface2)',o:(_,j)=>bad||gen(j)?1:.32,s:(_,j)=>bad&&!gen(j)?BAD:undefined});
  S.text('r1',x0,244,bad?`loss = −(sum of all ${N}) / ${N} = −${f(a,2)}   (prompt & pad get nonzero grad!)`:`loss = −(${f(obj[3],2)} + ${f(obj[4],2)}) / 2 = −${f(m,2)}   (prompt & pad grad = 0)`,{b:1,fs:13.5,c:bad?BAD:GOOD});
  S.pill('r2',x0,268,bad?`Per-gen-token grad scale: 1/${N} (${f(N/2,1)}× diluted · ${sigPct}% signal, ${100-sigPct}% prompt/pad noise)`:`Per-gen-token grad scale: 1/2 (100% signal · 0% prompt/pad noise)`,
   {f:bad?mix(8,20):mix(3,20),s:bad?BAD:GOOD,c:'var(--ink)',fs:12});
  S.legend('lg',x0,334,[[mix(3,45),'generated token (gen_mask = 1)'],['var(--surface2)','prompt / pad (gen_mask = 0)',{s:bad?BAD:'var(--line)'}]],{itemW:250});
 };
 return[
 st('The model wrote `5` and `.` after `2+3=`. To reward choosing `5`, the loss must read the probability predicted **before** `5`—from `logits[:, :-1]`, where `P("5" | "2+3=") = 0.45`.',
  ['logits[:, :-1]'],S=>align(S,false,{prob:true}),false,{eq:'logp[b, j] = log_softmax(logits[b, j])[tokens[b, j + 1]]',dims:'logits[:, :-1] (0..4) → tokens[:, 1:] (1..5)'}),

 st('**Bug 1.** The broken file slices `logits[:, 1:]` instead of `logits[:, :-1]`. Shapes still match `(b, t−1)`, so nothing crashes—but every token is scored *after* it was already seen (`P("5" | "2+3=5") = 0.002`), turning updates into repetition noise.',
  ['logprobs = torch.log_softmax(logits, dim=-1)[:, 1:]'],S=>align(S,true,{prob:true}),true,{eq:'BROKEN: log_softmax(logits)[:, 1:] gathered at tokens[:, 1:]',dims:'reads P(tok[t] | tok[:t+1]) instead of P(tok[t] | tok[:t])',q:{prompt:'Which logit row predicts `tokens[:, 1:]`?',options:['`logits[:, :-1]` (before each token)','`logits[:, 1:]` (aligned by index)'],answer:0,why:'Because transformers are autoregressive, position `t` predicts token `t + 1`.'}}),

 st('**Fix 1:** slice `logits[:, :-1]` before `log_softmax`. Sanity check: before step 1, `exp(logp)` on generated tokens must equal the exact sampling probability (`0.45`).',
  ['logits[:, :-1]'],S=>align(S,false,{prob:true}),false,{eq:'FIXED: log_softmax(logits[:, :-1]) gathered at tokens[:, 1:]',dims:'exp(logp) == sampling probability'}),

 st(`**Bug 2.** Within one rollout (\`A = +1.0\`), every position has positive \`obj = ρ · A > 0\`. Calling \`objective.mean()\` averages across all ${N} shifted positions (prompt + ${pad} pad included), sending **${100-sigPct}%** of the gradient into unchosen tokens and diluting generated tokens by **${f(N/2,1)}×**.`,
  ['return -objective.mean()'],S=>msk(S,true),true,{eq:`BROKEN: L = −(1 / ${N}) Σ_{j=0..${N-1}} obj_j    (A = +1.0, all obj_j > 0)`,dims:`t−1 = ${N} positions · 2 generated · ${N-2} prompt/pad`}),

 st('**Fix 2:** multiply `objective * gen_mask` and divide by `gen_mask.sum()`. Now 100% of the gradient lands on the 2 generated tokens (`73% → 97%` accuracy in 80 steps).',
  ['return -(objective * gen_mask).sum() / gen_mask.sum()'],S=>msk(S,false),false,{eq:'FIXED: L = − Σ (obj · gen_mask) / Σ gen_mask',dims:`t−1 = ${N} positions · divisor = 2 (gen tokens only)`})]}});

/* ---------- e1_sampling ---------- */
X('e1_sampling',{idea:'Sampling makes a model answer differently each time. Correct reasoning tends to end at the same answer, while mistakes scatter. So ask many times and take a vote.',
params:[{id:'T',label:'Temperature',kind:'range',options:[0.3,0.5,0.8,1,1.5,2],default:1},{id:'n',label:'Samples',kind:'toggle',options:[4,16,32],default:32},{id:'p',label:'top_p',kind:'range',options:[0.5,0.7,0.8,0.9,0.95],default:0.8}],
build({T,n,p}){
 // Unsorted vocabulary order so Steps 2 -> 3 -> 4 visibly animate sort -> filter -> scatter back!
 const A=['86','75','85','185','95','84'],RIGHT=2,lg=[.9,.7,2.0,-.5,.4,.1];
 const q1=soft(lg,1),q=soft(lg,T);
 const ordIdx=range(6).sort((a,b)=>q[b]-q[a]);
 const sortedP=ordIdx.map(i=>q[i]);
 const beforeSorted=range(6).map(k=>sum(sortedP.slice(0,k)));
 const keepSorted=beforeSorted.map((c,k)=>k===0||c<p);
 const keepOrig=range(6).map(()=>false);
 ordIdx.forEach((tok,k)=>{keepOrig[tok]=keepSorted[k]});
 const kept=q.map((v,i)=>keepOrig[i]?v:0),z=sum(kept),fin=kept.map(v=>v/z);
 const keptCount=keepOrig.filter(Boolean).length;
 // Wire top_p (fin) into the voting samples!
 const r=rng(8),draw=()=>{let u=r();for(let i=0;i<6;i++){u-=fin[i];if(u<0)return i}return 5};
 const s=range(n).map(draw),cnt=k=>range(6).map(i=>s.slice(0,k).filter(v=>v===i).length);
 const win=(()=>{const c=cnt(n),m=Math.max(...c);return s.find(v=>c[v]===m)})();
 // Token-keyed bar renderer so bars physically slide on sort and scatter back!
 const tokBars=(S,order,vals,title,ex={})=>{
  const x0=116,y0=260,w=62,g=28,h=170,max=1.0;
  S.text('bt',x0,44,title,{b:1,fs:13.5});
  S.line('bz',x0-6,y0,x0+6*(w+g)-g+6,y0,{c:'var(--line)'});
  S.line('bya',x0-6,y0-h,x0-6,y0,{c:'var(--line)'});
  [[0,'0'],[.25,'0.25'],[.5,'0.50'],[.75,'0.75'],[1,'1.00']].forEach(([v,lbl],i)=>{
   const yy=y0-v/max*h;S.line('byk'+i,x0-10,yy,x0-6,yy,{c:'var(--line)'});S.text('byt'+i,x0-14,yy,lbl,{a:'end',fs:11.5,c:INK2});
  });
  order.forEach((tok,pos)=>{
   const v=vals[tok],L=Math.max(1,Math.min(1,v/max)*h),X=x0+pos*(w+g),op=ex.op?ex.op(tok,pos):1;
   S.box('b_'+tok,X,y0-L,w,L,{f:tok===RIGHT?'var(--s3)':'var(--s1)',r:2.5,o:op});
   S.text('bv_'+tok,X+w/2,y0-L-10,f(v,2),{a:'middle',fs:12,o:op,mono:1});
   S.text('bl_'+tok,X+w/2,y0+16,A[tok],{a:'middle',fs:12.5,c:tok===RIGHT?GOOD:INK2,b:tok===RIGHT?1:0});
   if(ex.sub)S.text('bs_'+tok,X+w/2,y0+36,ex.sub(tok,pos),{a:'middle',fs:11.5,mono:1,b:ex.subB?1:0,c:ex.subC?ex.subC(tok,pos):INK2});
  });
  if(ex.subL)lab(S,'bsL',x0-14,y0+36,ex.subL);
  S.legend('lg',x0,342,[['var(--s3)','correct answer ("85")'],['var(--s1)','wrong answers']],{itemW:185});
 };
 const vote=(S,k)=>{
  S.text('t',60,30,`${k} of ${n} samples of 37 + 48  (T = ${T}, top_p = ${p})`,{b:1});
  s.slice(0,k).forEach((v,i)=>S.box('s'+i,60+(i%16)*40,52+(i>>4)*32,36,26,{t:A[v],fs:11.5,f:mix(v===RIGHT?3:1,v===RIGHT?50:25),r:4}));
  const c=cnt(k),mx=Math.max(4,...cnt(n)),step=Math.max(1,Math.ceil(mx/4));
  const yt=[0,step,2*step,3*step,mx].filter((v,i,arr)=>v<=mx&&arr.indexOf(v)===i).map(v=>[v,String(v)]);
  S.bars('c',116,304,c,{w:62,g:28,h:124,max:mx,l:A,t:v=>String(v),f:(_,i)=>i===RIGHT?'var(--s3)':'var(--s1)',yt});
  S.legend('lg',116,352,[['var(--s3)','correct ("85")'],['var(--s1)','wrong answers']],{itemW:160});
 };
 return[
 st(`The model read \`37 + 48 =\` and produced unsorted raw logits \`z\`. At \`T = 1\`, the right answer \`85\` (index 2) leads at **${f(100*q1[RIGHT],0)}%**, surrounded by close arithmetic slips.`,
  ['return torch.softmax(logits / temperature'],S=>tokBars(S,range(6),q1,'Unsorted vocabulary — softmax(z / 1)',{sub:tok=>f(lg[tok],1),subL:'logit z'}),false,{eq:'p_i = softmax(z / 1)_i = exp(z_i) / Σ_j exp(z_j)',dims:`T = 1.0 · unsorted vocab · P("85") = ${f(100*q1[RIGHT],0)}%`}),

 st(T===1?'Temperature divides logits before softmax (`z / T`). At `1` nothing changes—drag Temperature below `1` to sharpen or above `1` to flatten.':`Dividing raw logits by \`T = ${T}\` ${T<1?'amplifies differences, pushing the leader up':'shrinks differences, lifting wrong answers'}. Vocabulary order never changes.`,
  ['return torch.softmax(logits / temperature'],S=>tokBars(S,range(6),q,`Temperature scaling — softmax(z / ${T})`,{sub:tok=>f(lg[tok]/T,1),subL:`z / ${T}`}),false,{eq:`p_i = softmax(z / ${T})_i`,dims:`T = ${T} · P("85") = ${f(100*q[RIGHT],0)}%`}),

 st(`**Top-p (${p}).** First sort descending. Compute exclusive prefix mass \`before = cumsum − p\` in front of each bar. A token survives iff \`k == 0\` or \`before < ${p}\`, so the token that **crosses** \`${p}\` stays.`,
  ['sorted_probas, sorted_idx = torch.sort','before = torch.cumsum(','keep = before < top_p'],S=>tokBars(S,ordIdx,q,`Sorted descending — keep iff before < ${p}`,{op:(_,pos)=>keepSorted[pos]?1:.25,sub:(_,pos)=>f(beforeSorted[pos],2),subL:'before',subB:1,subC:(_,pos)=>keepSorted[pos]?GOOD:BAD}),false,{eq:`before_k = cumsum(p_sorted)_k − p_sorted_k;   keep_k = (k==0) ∨ (before_k < ${p})`,dims:`sorted · kept ${keptCount}/6 · Z = ${f(z,2)}`,q:{prompt:'With sorted probabilities [0.50, 0.41, 0.09] and top_p = 0.90, which tokens survive?',options:['The first two (0.50 and 0.41), because mass before 0.41 is 0.50 < 0.90','Only the first (0.50), because 0.50 + 0.41 = 0.91 exceeds 0.90'],answer:0,why:'Top-p keeps the smallest set whose total mass reaches top_p, so the token that crosses the threshold is included (before < top_p).'}}),

 st(`**Scatter back and renormalise.** Move kept bars back to their original vocabulary slots via \`sorted_idx\` and divide by \`Z = ${f(z,2)}\` so they sum to \`1.00\`. Dropped tail answers have exact probability \`0\`.`,
  ['filtered = torch.zeros_like(probas).scatter','return filtered / filtered.sum('],S=>tokBars(S,range(6),fin,`Scattered back to vocab order & ÷ Z (${f(z,2)})`,{op:tok=>keepOrig[tok]?1:.3,sub:tok=>keepOrig[tok]?`÷${f(z,2)}`:'0',subL:'scale'}),false,{eq:`p̃ = scatter(sorted_idx, p_kept) / Z     (Z = ${f(z,2)})`,dims:`original order restored · P("85") = ${f(100*fin[RIGHT],0)}%`}),

 st(`Now draw samples from the filtered distribution \`p̃(T = ${T}, top_p = ${p})\`. Each tile is one independent attempt.`,
  ['counts = Counter('],S=>vote(S,Math.min(4,n)),false,{eq:`y^(m) ~ p̃(T=${T}, top_p=${p})`,dims:`${Math.min(4,n)} of ${n} samples · single-sample P("85") = ${f(100*fin[RIGHT],0)}%`}),

 ...(n>8?[st('Correct paths converge on `85`, while arithmetic slips scatter across different wrong bars.',
  ['counts = Counter('],S=>vote(S,n/2),false,{eq:`counts[a] = Σ_{m=1..${n/2}} 1[y^(m) = a]`,dims:`${n/2} of ${n} samples · T=${T}, top_p=${p}`})]:[]),

 st(`All ${n} samples. Majority vote picks **${A[win]}**${win!==RIGHT?' (wrong—too few samples or too high temperature!)':' (correct!)'}. Single-sample accuracy is **${f(100*fin[RIGHT],0)}%**; the vote only needs \`85\` to beat every individual wrong answer.`,
  ['return counts.most_common(1)[0][0]'],S=>{
   vote(S,n);
   S.box('w',110+win*90,164,74,166,{f:'none',s:win!==RIGHT?BAD:GOOD,sw:2.5,r:4});
  },false,{eq:'â = argmax_a count(a)   (ties → earliest seen)',dims:`winner: "${A[win]}" (${cnt(n)[win]}/${n} votes) · single-sample ${f(100*fin[RIGHT],0)}%`})]}});

/* ---------- e2_specdec ---------- */
X('e2_specdec',{idea:'A small model guesses several tokens ahead, and the big one checks them all in one pass. With the right rule for rejections, the text is distributed exactly as if the big model had written it alone.',
params:[{id:'d',label:'Draft model',kind:'toggle',options:['good','poor'],default:'good'}],
build({d}){
 // Both drafts have Q(roof) > P(roof) AND P(mat) > Q(mat), so rejecting 'roof' and resampling 'mat'
 // is mathematically valid under BOTH good (85% accept) and poor (50% accept) drafts!
 const W=['mat','sofa','floor','roof','bed'],P=[.45,.25,.15,.10,.05];
 const Q=d==='good'?[.35,.25,.10,.25,.05]:[.10,.15,.10,.45,.20];
 const mn=P.map((p,i)=>Math.min(p,Q[i])),acc=sum(mn),res=P.map((p,i)=>Math.max(0,p-Q[i])),rs=res.map(v=>v/sum(res));
 const wrong=P.map((p,i)=>mn[i]+(1-acc)*p),pRoof=P[3],qRoof=Q[3],ratioRoof=pRoof/qRoof,uEx=0.65;
 const o={w:44,g:14,h:174,max:.60,l:W,ty:54,t:v=>f(v,2),yt:[[0,'0'],[.2,'0.2'],[.4,'0.4'],[.6,'0.6']]};
 const w=76,x0=124,D=['on','the','roof','and'],Dall=['on','the','mat','and'];
 const seq=(S,k)=>{
  S.text('t',50,36,k===3?'Best case: all k = 4 drafts survive + 1 free bonus token':'One speculative round, k = 4',{b:1});
  lab(S,'l0',x0-10,95,'prefix');cells(S,'c',x0,78,['The','cat','sat'],{w,h:34});
  lab(S,'l1',x0-10,153,'draft');
  const dToks=k===3?Dall:D;
  cells(S,'d',x0+3*w,136,dToks,{w,h:34,f:(_,j)=>k<2?mix(4,40):k===3?mix(3,45):j<2?mix(3,45):j===2?mix(8,48):'var(--surface2)',o:(_,j)=>k===2&&j>2?.35:1,s:(_,j)=>k===2&&j===2?BAD:undefined});
  if(k>=1)S.box('big',x0+2*w,194,5*w-6,38,{t:'target model: 1 forward pass on k + 1 = 5 inputs → 5 distributions',fs:12.5,f:mix(1,38),s:'var(--s1)'});
  if(k===2){
   lab(S,'l2',x0-10,277,'emitted');
   cells(S,'n',x0+3*w,260,['on','the','mat'],{w,h:34,f:(_,j)=>j<2?mix(3,45):mix(1,50)});
   S.text('nt',x0+3*w,316,'3 tokens emitted: 2 accepted drafts + 1 residual fix ("mat")',{fs:12,c:INK2});
  }
  if(k===3){
   lab(S,'l2',x0-10,277,'emitted');
   cells(S,'n',x0+3*w,260,['on','the','mat','and','slept'],{w,h:34,f:(_,j)=>j<4?mix(3,45):mix(4,55),s:(_,j)=>j===4?'var(--s4)':undefined});
   S.text('nt',x0,316,'5 tokens from 1 target pass: 4 drafts + 1 free bonus from target_probs[k]!',{fs:12.5,b:1,c:GOOD});
  }
 };
 return[
 st('The small draft model writes `k = 4` tokens autoregressively (`on, the, roof, and`). Because it is tiny, four passes are cheap.',
  ['draft_tokens: list of k ints'],S=>seq(S,0),false,{eq:'d_0..d_{k−1} ~ q_0..q_{k−1}    (k cheap draft steps)',dims:'k = 4 draft tokens'}),

 st('The big target model reads the last prefix token (`sat`) plus all `k = 4` drafts (**`k + 1 = 5` inputs**) in **one** parallel forward pass, producing `k + 1` distributions.',
  ['target_probs: (k + 1, vocab)'],S=>seq(S,1),false,{eq:'target_probs = softmax(target([prefix_last, d_0..d_{k−1}]))',dims:'1 target pass → (k + 1 = 5, vocab) distributions'}),

 st('**Rejection path.** Verify left to right: `on` and `the` survive. `roof` is rejected, so `and` (conditioned on `roof`) is discarded. The target supplies replacement `mat` from the residual.',
  ['return draft_tokens[:i] + [int(torch.multinomial(fix'],S=>seq(S,2),false,{eq:'on first reject at i: emit draft[:i] + [fix ~ residual(p_i, q_i)]',dims:'emits i + 1 = 3 tokens (1..k+1 per round)'}),

 st('**All-accept + bonus path.** If all `k = 4` draft tokens survive, the `(k + 1)`-th distribution `target_probs[k]` (already computed in that same pass!) gives **one extra token for free**, emitting `k + 1 = 5` tokens.',
  ['return draft_tokens + [int(torch.multinomial(target_probs[k]'],S=>seq(S,3),false,{eq:'if all k survive: emit draft[:k] + [bonus ~ target_probs[k]]',dims:'k + 1 = 5 tokens from 1 target pass!'}),

 st(`How is \`roof\` checked? At position 3, the draft sampled from \`q\` (right, \`q(roof) = ${f(qRoof,2)}\`), while we want the output to follow target \`p\` (left, \`p(roof) = ${f(pRoof,2)}\`).`,
  ['def verify('],S=>{
   S.bars('p',66,268,P,{...o,n:1,title:'Target p (big model)'});
   S.bars('q',426,268,Q,{...o,n:4,title:`Draft q (${d} model)`});
   S.pill('cmp',66,334,`q(roof)=${f(qRoof,2)} > p(roof)=0.10 (can reject)  ·  p(mat)=0.45 > q(mat)=${f(Q[0],2)} (can resample)`,{f:'var(--surface2)',s:'var(--line)',fs:11});
  },false,{eq:'draft sampled t ~ q;   goal: exact samples from target p',dims:`${d} draft · q(roof) = ${f(qRoof,2)} > p(roof) = 0.10`}),

 st(`**Accept with probability \`min(1, p / q)\`.** Green bars show accepted mass \`min(p, q)\` (**${f(100*acc,0)}%** total); dashed outlines show \`q\`. For \`roof\`, \`p/q = ${f(ratioRoof,2)}\`: our draw \`u = ${f(uEx,2)}\` falls above \`${f(ratioRoof,2)}\` (\`u·q ≥ p\`), so \`roof\` is **rejected**.`,
  ['if u[i] * draft_probs[i, t] >= target_probs[i, t]'],S=>{
   S.bars('p',66,268,mn,{...o,n:3,val:0,title:`Accepted min(p, q): ${f(100*acc,0)}% total`});
   Q.forEach((v,i)=>S.box('ol'+i,66+i*58,268-v/.60*174,44,v/.60*174,{f:'none',s:'var(--s4)',sw:1.8,dash:1}));
   // Worked accept/reject decision panel in right half
   S.box('wk',396,64,334,218,{f:'var(--surface2)',s:'var(--line)',sw:1,r:8});
   S.text('wt',414,88,'Worked check for draft = "roof":',{b:1,fs:13});
   S.text('w1',414,116,`p(roof) = ${f(pRoof,2)},   q(roof) = ${f(qRoof,2)}`,{mono:1,fs:12});
   S.text('w2',414,140,`accept prob = p / q = ${f(ratioRoof,2)}`,{mono:1,fs:12,b:1});
   const bx=414,bw=296,split=bw*ratioRoof;
   S.box('ac',bx,164,split,24,{f:mix(3,50),s:GOOD,t:`acc ${f(100*ratioRoof,0)}%`,fs:11});
   S.box('rj',bx+split,164,bw-split,24,{f:mix(8,40),s:BAD,t:`reject ${f(100*(1-ratioRoof),0)}%`,fs:11});
   const ux=bx+bw*uEx;
   S.line('ul',ux,188,ux,208,{c:BAD,w:2.2});S.dot('ud',ux,188,4.5,{f:BAD});
   S.text('um',ux,206,`u=${f(uEx,2)}`,{a:'middle',fs:10.5,b:1,c:BAD,mono:1});
   S.text('ut',414,228,`draw u = ${f(uEx,2)} > ${f(ratioRoof,2)}  (u·q = ${f(uEx*qRoof,2)} ≥ p = 0.10)`,{mono:1,fs:11.5,c:BAD});
   S.pill('uv',414,246,'REJECT "roof" → sample residual(p, q)',{f:mix(8,22),s:BAD,c:BAD,fs:11.5,b:1});
   S.legend('lg',66,340,[['var(--s3)','accepted mass min(p, q)'],['var(--s4)','draft q',{dash:1}]],{itemW:195});
  },false,{eq:'P(accept x) = q(x) · min(1, p(x)/q(x)) = min(p(x), q(x))',dims:`total accept α = ${f(acc,2)} · reject 1−α = ${f(1-acc,2)}`}),

 st(`**Residual distribution.** What is still missing from \`p\` is the blue gap \`max(p − q, 0)\` (sum \`Z = ${f(1-acc,2)}\`). Dividing by \`Z\` yields the residual on the right (same vertical scale \`0..0.75\`): \`mat\` has **${f(100*rs[0],0)}%** chance of being chosen as the fix!`,
  ['r = (p - q).clamp_min(0)','return r / total'],S=>{
   const uo={w:44,g:14,h:174,max:.75,l:W,ty:54,t:v=>f(v,2),yt:[[0,'0'],[.25,'0.25'],[.5,'0.50'],[.75,'0.75']]};
   S.bars('p',66,268,mn,{...uo,n:3,val:0,title:'Accepted + positive gap = p'});
   P.forEach((v,i)=>{if(res[i]>.001)S.box('gp'+i,66+i*58,268-v/.75*174,44,res[i]/.75*174,{f:mix(1,55),s:ACT,sw:1.5})});
   S.line('ar',350,175,392,175,{arr:1,c:ACT,w:2.5});S.text('art',371,158,`÷ ${f(1-acc,2)}`,{a:'middle',fs:11.5,b:1,c:ACT,mono:1});
   S.bars('r',436,268,rs,{...uo,n:1,title:'Residual r = max(p−q, 0) / Z'});
   S.legend('lg',66,340,[['var(--s3)','accepted min(p, q)'],[mix(1,55),'missing gap max(p − q, 0)',{s:ACT}]],{itemW:210});
  },false,{eq:`r(x) = max(p(x) − q(x), 0) / Z     (Z = 1 − α = ${f(1-acc,2)})`,dims:`same y-scale [0, 0.75] · r(mat) = ${f(rs[0],2)}, r(roof) = 0.00`}),

 st(`**Exactness proof.** Add accepted mass \`min(p, q)\` and resampled mass \`(1 − α) · r(x)\`: you recover \`p\` word for word—**exact**, never approximate. ${d==='good'?'Toggle to the poor draft: acceptance drops from 85% to 50%, yet the output distribution is identical!':'Even with this poor draft, output equals target p exactly: a weak draft hurts speed, never quality.'}`,
  ['fix = residual(target_probs[i]'],S=>{
   S.bars('p',66,268,mn.map((v,i)=>v+(1-acc)*rs[i]),{...o,n:3,title:'Output: min(p,q) + (1−α)·r'});
   S.bars('q',426,268,P,{...o,n:1,title:'True target p'});
   S.pill('eqp',230,334,'min(p, q) + max(p − q, 0) ≡ p   (0.000 error!)',{f:mix(3,22),s:GOOD,c:'var(--ink)',fs:12,b:1});
  },false,{eq:'P(output x) = min(p(x), q(x)) + (1 − α) · [max(p(x) − q(x), 0) / (1 − α)] = p(x)',dims:`${d} draft · E[toks/round] = ${f((1-acc**5)/(1-acc),2)}`}),

 st('**The tempting shortcut**—resampling directly from `p` after a rejection—produces `min(p, q) + (1 − α) · p`. Over-drafted words like `roof` get accepted early *and* a second chance on rejection (`0.10 → '+f(wrong[3],2)+'`).',
  ['fix = residual(target_probs[i]'],S=>{
   S.bars('p',66,268,wrong,{...o,n:8,title:'Shortcut: resample from p (WRONG)'});
   S.bars('q',426,268,P,{...o,n:1,title:'True target p'});
   S.pill('er',150,334,`roof inflated: 0.10 → ${f(wrong[3],2)}   ·   mat shrunk: 0.45 → ${f(wrong[0],2)}`,{f:mix(8,20),s:BAD,c:BAD,fs:12,b:1});
  },false,{eq:'P_wrong(x) = min(p(x), q(x)) + (1 − α) · p(x)  ≠  p(x)',dims:`TV error = ${f(sum(wrong.map((v,i)=>Math.abs(v-P[i])))/2,3)}`,q:{prompt:'After a draft token is rejected, why must we sample from `max(p − q, 0)` instead of `p`?',options:['Tokens where `q > p` already had full `p` acceptance mass, so resampling from `p` gives them extra weight','`p` is not normalised after rejection'],answer:0,why:'Only the residual `max(p − q, 0)` makes `min(p, q) + (1 − accept) · residual` equal `p` exactly.'}})]}});

/* ---------- e3_quant ---------- */
X('e3_quant',{idea:'Store weights with 4 bits instead of 16. The number of bits gets the attention, but what decides the damage is how many weights share one scale.',
params:[{id:'bits',label:'Bits',kind:'toggle',options:[2,3,4],default:4},{id:'out',label:'Outlier',kind:'toggle',options:['yes','no'],default:'yes'}],
build({bits,out}){
 const w=[.31,-.22,.48,-.09,.27,-.41,out==='yes'?3.6:.36,.15],qm=2**(bits-1)-1,sc=a=>Math.max(...a.map(Math.abs))/qm;
 const Qz=(a,s)=>a.map(v=>Math.max(-qm,Math.min(qm,Math.round(v/s)))),s1=sc(w),a=Qz(w,s1);
 const s2=[sc(w.slice(0,4)),sc(w.slice(4))],b=[...Qz(w.slice(0,4),s2[0]),...Qz(w.slice(4),s2[1])];
 const er=u=>sum(w.map((v,i)=>i===6?0:Math.abs(v-u[i])))/7,A=a.map(v=>v*s1),Bv=b.map((v,i)=>v*s2[i>>2]);
 const c=74,x0=120,zeroCnt=a.filter((v,i)=>i!==6&&v===0).length;
 const row=(S,id,y,v,t,fn,tx)=>{lab(S,id+'L',x0-10,y+16,t);cells(S,id,x0,y,v.map(tx||(z=>f(z,2))),{w:c,h:30,fs:12,mono:1,f:fn||((_,j)=>heat(v[j],.5))})};
 const L=(S,s,qInts,vals,t,snap)=>{
  const M=Math.max(...w.map(Math.abs))*1.08,X=v=>390+v/M*300;
  S.text('t',60,34,t,{b:1});
  S.line('ax',64,200,710,200,{c:'var(--line)',w:1.5});
  lab(S,'qL',54,230,'q');lab(S,'qsL',54,248,'q·s');
  for(let i=-qm;i<=qm;i++){
   const px=X(i*s),show=qm<=3||i%2===0||Math.abs(i)===qm;
   S.line('g'+i,px,188,px,212,{c:TODO,w:2});
   if(show){
    S.text('gl'+i,px,230,f(i,0),{a:'middle',fs:11.5,c:'var(--ink)',b:1,mono:1});
    S.text('gs'+i,px,248,f(i*s,1),{a:'middle',fs:10.5,c:INK2,mono:1});
   }
  }
  const seen={};
  w.forEach((v,i)=>{
   const qk=qInts[i],rk=seen[qk]||0;seen[qk]=rk+1;
   const py=snap?192-rk*15:148-(i%3)*18;
   S.dot('w'+i,X(snap?vals[i]:v),py,6.5,{f:i===6&&out==='yes'?'var(--s2)':'var(--s1)'});
  });
  if(snap&&out==='yes'&&zeroCnt>=3){
   S.pill('col',X(0)+16,112,`${zeroCnt} of 7 normal weights collapsed to 0!`,{f:mix(8,22),s:BAD,c:BAD,fs:11.5,b:1});
  }
  S.pill('bd',64,296,`step size s = ${f(s,2)}   ·   worst-case rounding bound |ŵ − w| ≤ s/2 = ${f(s/2,2)}`,{f:'var(--surface2)',s:'var(--line)',fs:12});
  S.legend('lg',64,344,[['var(--s1)','normal weights'],['var(--s2)','outlier weight']],{itemW:160});
 };
 return[
 st(`Eight weights of one row. ${out==='yes'?'One weight (`3.60`) is ~10× larger than its neighbours. Real LLMs have persistent outlier channels like this.':'All eight weights have similar magnitude. Toggle Outlier to “yes” above to see the damage.'}`,
  ['def quantize(w, bits'],S=>{
   S.text('t',x0,46,'Original fp32 weights (1 row of 8)',{b:1});
   row(S,'w',88,w,'w',(_,j)=>j===6&&out==='yes'?mix(4,55):heat(w[j],.5));
   S.text('nt',x0,148,`max |w| = ${f(Math.max(...w.map(Math.abs)),2)}`,{fs:13,c:INK2,mono:1});
  },false,{eq:'w ∈ ℝ^(O × I)    (here 1 row of 8 weights)',dims:`max |w| = ${f(Math.max(...w.map(Math.abs)),2)} · outlier: ${out}`}),

 st(`\`${bits}\` signed symmetric bits give integers \`q ∈ {−${qm}, …, +${qm}}\`. The absmax scale \`s = max(|w|) / ${qm} = ${f(s1,2)}\` maps the largest weight right onto \`+${qm}\`. Ticks show both integer \`q\` and reconstructed value \`q·s\`.`,
  ['qmax = 2 ** (bits - 1) - 1','scale = w.abs().max() / qmax'],S=>L(S,s1,a,A,`One scale for all 8 weights: s = ${f(s1,2)}`,false),false,{eq:`q_max = 2^(b−1) − 1 = ${qm},   s = max(|w|) / q_max = ${f(s1,2)}`,dims:`${bits} bits (${2*qm+1} levels) · step s = ${f(s1,2)}`}),

 st(out==='yes'?`Rounding \`q = round(w / s)\` snaps every weight to its nearest tick. The outlier lands cleanly on \`+${qm}\`, while **${zeroCnt} of 7** normal weights fall inside \`(−s/2, +s/2)\` and stack up at **0**.`:'Round each weight to its nearest mark. Without an outlier, the grid is fine and every weight stays close to its original value.',
  ['torch.round(w / scale'],S=>L(S,s1,a,A,'Rounded to nearest grid mark (dots stacked per bucket)',true),false,{eq:'q = clamp(round(w / s), −q_max, q_max),   ŵ = q · s',dims:`|ŵ − w| ≤ s/2 = ${f(s1/2,2)} · ${zeroCnt} normal weights at 0`}),

 st(`Store the small integers \`q\` and one scale \`s = ${f(s1,2)}\`; multiply to reconstruct \`q·s\`. Look at the \`|w − back|\` row: non-outlier weights suffer mean error **${f(er(A),3)}**.`,
  ['.clamp(-qmax, qmax) * scale'],S=>{
   S.text('t',x0,32,`Per-tensor quantisation: 1 scale s = ${f(s1,2)}`,{b:1});
   row(S,'w',56,w,'w');
   row(S,'a',96,a,'stored q',(_,j)=>a[j]?mix(4,40):mix(8,35),z=>f(z,0));
   row(S,'A',136,A,'back q·s');
   row(S,'e',176,w.map((v,i)=>Math.abs(v-A[i])),'|w − back|',(_,j)=>mix(8,Math.min(60,Math.abs(w[j]-A[j])/(s1/2+1e-6)*55)));
   S.pill('sm',x0,234,`mean |w − back| (non-outlier) = ${f(er(A),3)}   ·   max bound s/2 = ${f(s1/2,2)}`,{f:mix(8,18),s:BAD,c:'var(--ink)',fs:12});
  },false,{eq:'ŵ = clamp(round(w / s), −q_max, q_max) · s',dims:`1 scale (s = ${f(s1,2)}) · mean error = ${f(er(A),3)}`}),

 st(`**Per-group quantisation (\`g = 4\`).** Reshape \`(O, I) → (O, I/g, g)\` along the input axis and compute one scale per group. ${out==='yes'?`The outlier only hurts its own 3 neighbours; the left group gets \`s = ${f(s2[0],2)}\` and mean error drops **${f(er(A),3)} → ${f(er(Bv),3)}**.`:'Without an outlier both groups already have fine scales.'}`,
  ['g = w.reshape(w.shape[0], -1, group_size)','scale = (g.abs().amax(dim=-1'],S=>{
   S.text('t',x0,32,`Per-group (g = 4): scales ${f(s2[0],2)} and ${f(s2[1],2)}`,{b:1});
   row(S,'w',56,w,'w');
   row(S,'a',96,b,'stored q',(_,j)=>b[j]?mix(4,40):mix(8,35),z=>f(z,0));
   row(S,'A',136,Bv,'back q·s');
   row(S,'e',176,w.map((v,i)=>Math.abs(v-Bv[i])),'|w − back|',(_,j)=>mix(8,Math.min(60,Math.abs(w[j]-Bv[j])/(s1/2+1e-6)*55)));
   [0,1].forEach(i=>S.box('gr'+i,x0-3+i*4*c,51,4*c,160,{f:'none',s:TODO,sw:1.8}));
   // (O, I) -> (O, I/g, g) -> scale (O, I/g, 1) shape diagram
   S.box('sh1',120,248,140,40,{t:'w: (O, I)\n(1, 8)',fs:11.5,mono:1,f:mix(1,22),s:'var(--s1)'});
   S.line('sa1',264,268,298,268,{arr:1,w:2});
   S.box('sh2',304,248,164,40,{t:'g: (O, I/g, g)\n(1, 2, 4)',fs:11.5,mono:1,f:mix(4,28),s:'var(--s4)'});
   S.line('sa2',472,268,506,268,{arr:1,w:2});
   S.box('sh3',512,248,184,40,{t:'scale: (O, I/g, 1)\namax(−1).clamp_min(1e-8)',fs:11,mono:1,f:mix(3,24),s:GOOD});
   S.pill('sm',120,312,`mean |w − back| (non-outlier): ${f(er(A),3)} → ${f(er(Bv),3)}`,{f:mix(3,20),s:GOOD,c:'var(--ink)',fs:12,b:1});
  },false,{eq:'g = w.reshape(O, I/g, g);   s = max(amax(|g|, −1) / q_max, 10⁻⁸)',dims:`(1, 8) → (1, 2, 4) · mean error ${f(er(A),3)} → ${f(er(Bv),3)}`,q:{prompt:'A 4-bit weight matrix has one 20× outlier in row 3, column 5. With group_size = 32, which other weights suffer from its huge scale?',options:['Only the other 31 weights in row 3, columns 0–31','Every weight in the entire weight matrix'],answer:0,why:'Grouping along the input dimension isolates each outlier to its own 32-element block; every other group keeps its own fine scale.'}}),

 st(`Scales cost storage too: \`b_eff = b + b_scale / g\`. With 16-bit scales and groups of 32, \`${bits}\` bits become **${f(bits+.5)}** bits/weight—only +0.5 bits for huge outlier protection.`,
  ['bits + scale_bits / group_size'],S=>{
   S.text('t',90,48,'Effective storage per weight (16-bit scale)',{b:1});
   [['groups of 4',bits+4],['groups of 32',bits+.5],['groups of 128',bits+.125]].forEach(([t,v],i)=>{
    lab(S,'l'+i,194,102+i*56,t);
    S.box('b'+i,206,90+i*56,bits*44,24,{f:'var(--s1)',r:2});
    S.box('s'+i,206+bits*44+2,90+i*56,(v-bits)*44,24,{f:'var(--s4)',r:2});
    S.text('n'+i,206+v*44+12,102+i*56,`${f(v,v%1&&v%.5?3:1)} bits/wt`,{b:1,fs:13});
   });
   S.legend('lg',206,296,[['var(--s1)',`weight (${bits} bits)`],['var(--s4)','amortised scale (16 / g bits)']],{itemW:170});
  },false,{eq:'b_eff = b + b_scale / g     (b_scale = 16 bits)',dims:`b = ${bits} · g = 32 → ${f(bits+.5)} bits/weight`}),

 st('**Quantisation-aware training (STE).** The staircase `Q(w)` has slope `0` almost everywhere, blocking backprop. Writing `w + (Q(w) − w).detach()` evaluates `Q(w)` forward while using the identity line `y = w` (slope `1`) on the backward pass.',
  ['return w + (quantize(w, bits, group_size) - w).detach()'],S=>{
   const p=S.axes('ax',110,66,340,224,[-1,1],[-1,1],{
    title:'Straight-Through Estimator (STE)',yl:'output ŵ',xl:'weight w',y0:true,
    xt:[[-1,'−1'],[-.5,'−0.5'],[0,'0'],[.5,'0.5'],[1,'1']],
    yt:[[-1,'−1'],[-.5,'−0.5'],[0,'0'],[.5,'0.5'],[1,'1']]});
   const n=qm,pt=[];for(let i=-n;i<=n;i++){const lo=Math.max(-1,(i-.5)/n),hi=Math.min(1,(i+.5)/n);pt.push(p(lo,i/n),p(hi,i/n))}
   S.curve('i',[p(-1,-1),p(1,1)],{c:'var(--s2)',dash:1,w:2.5});
   S.curve('s',pt,{w:3,c:'var(--s1)'});
   S.box('ky',486,90,248,146,{f:'var(--surface2)',s:'var(--line)',sw:1,r:8});
   S.line('k1',502,120,542,120,{c:'var(--s1)',w:3});
   S.text('l1',552,115,'forward: Q(w)',{b:1,fs:12.5});
   S.text('l1s',552,133,'slope = 0 almost everywhere',{fs:11.5,c:INK2});
   S.line('k2',502,184,542,184,{c:'var(--s2)',w:2.5,dash:1});
   S.text('l2',552,179,'backward surrogate: y = w',{b:1,fs:12.5});
   S.text('l2s',552,197,'slope = 1 (∂ŵ/∂w = 1)',{fs:11.5,c:INK2});
  },false,{eq:'ŵ_STE = w + stopgrad(Q(w) − w)   ⇒   fwd: Q(w),  bwd: ∂ŵ/∂w = 1',dims:`${bits}-bit staircase (${2*qm+1} levels) · slope 1 backward`})]}});

/* ---------- e4_incident ---------- */
X('e4_incident',{idea:'Speculative decoding runs fast and raises no errors, yet two silent slips corrupt it: rejected tokens stay trapped in the KV cache, and wrong resampling skews the output distribution.',
params:[{id:'k',label:'Draft length k',kind:'toggle',options:[3,4,6],default:4}],
build({k}){
 const D=['on','the','roof','and','then','it'].slice(0,k),W=['mat','sofa','floor','roof','bed'];
 const P=[.45,.25,.15,.10,.05],Q=[.10,.15,.10,.45,.20],mn=P.map((p,i)=>Math.min(p,Q[i])),acc=sum(mn),wrong=P.map((p,i)=>mn[i]+(1-acc)*p);
 const maxS=k+3,cw=Math.min(68,Math.floor(570/maxS)),x0=138;
 const tracks=(S,seqToks,cacheSlots,curPos,t,opts={})=>{
  S.text('t',50,30,t,{b:1});
  const nIdx=Math.max(seqToks.length,cacheSlots.length);
  lab(S,'ixL',x0-10,64,'slot');
  range(nIdx).forEach(j=>S.text('ix'+j,x0+j*cw+(cw-5)/2,64,String(j),{a:'middle',fs:11.5,c:INK2,mono:1}));
  lab(S,'sl',x0-10,98,'seq');
  seqToks.forEach(([txt,c],j)=>S.box('q'+j,x0+j*cw,80,cw-5,34,{t:txt,fs:12,f:mix(c,40)}));
  lab(S,'cl',x0-10,180,'target cache');
  cacheSlots.forEach(([txt,c,b],j)=>S.box('s'+j,x0+j*cw,162,cw-5,34,{t:txt,fs:11.5,f:b?mix(8,50):mix(c,40),s:b?BAD:undefined,sw:b?2:0}));
  // current_pos pointer
  const px=x0+curPos*cw;
  S.line('cp',px,226,px,202,{arr:1,c:opts.bad?BAD:GOOD,w:2.5});
  S.pill('cpt',Math.min(Math.max(138,px-170),396),232,`target.current_pos = ${curPos}  (want len(seq)−1 = ${seqToks.length-1})`,{f:opts.bad?mix(8,20):mix(3,20),s:opts.bad?BAD:GOOD,c:'var(--ink)',fs:11.5,b:1});
  // Red dashed phantom attention arcs from newly appended 'mat' back to phantom rejected slots!
  if(opts.arcs){
   const matIdx=cacheSlots.length-1,mx=x0+matIdx*cw+(cw-5)/2;
   for(let j=3;j<matIdx;j++){
    const tx=x0+j*cw+(cw-5)/2,mid=(mx+tx)/2,peak=132-(matIdx-j)*7;
    S.curve('arc'+j,[[mx,162],[mid,peak],[tx,162]],{c:BAD,dash:1,w:2});
   }
   S.text('arcl',x0,276,'Red dashed arcs: round 2’s "mat" attends directly to phantom rejected keys!',{fs:12.5,b:1,c:BAD});
  }
  S.legend('lg',50,336,[[mix(1,45),'prompt'],[mix(4,45),'draft'],[mix(3,45),'accepted / fix'],[mix(8,50),'phantom rejected slot',{s:BAD}]],{itemW:162});
 };
 const bo={w:44,g:14,h:174,max:.62,l:W,ty:54,t:v=>f(v,2),yt:[[0,'0'],[.2,'0.2'],[.4,'0.4'],[.6,'0.6']]};
 return[
 st(`Round 1: draft guesses ${k} tokens and \`target\` verifies all ${k} in one pass, writing every draft key into slots \`2..${k+1}\` of its KV cache.`,
  ['p = torch.softmax(target(inp, use_cache=True)'],S=>tracks(S,[['The',1],['cat',1]],[['The',1,0],['cat',1,0],...D.map(w=>[w,4,0])],k+2,`Round 1 verification writes all k = ${k} drafts into target KV cache`),false,{eq:'target(inp, use_cache=True)   appends all k drafts',dims:`k = ${k} · cache slots written: 0..${k+1}`}),

 st(`**Bug 1.** Draft token \`${D[1]}\` is rejected and replaced by \`mat\`, so \`seq\` becomes \`[The, cat, ${D[0]}, mat]\` (length 4). The code rolls back \`draft\`, but **never rolls back \`target\`**: ${k-1} rejected slots stay live at \`target.current_pos = ${k+2}\`.`,
  ['rollback(draft, min(draft.current_pos'],S=>tracks(S,[['The',1],['cat',1],[D[0],3],['mat',3]],[['The',1,0],['cat',1,0],[D[0],3,0],...D.slice(1).map(w=>[w+' ✗',8,1])],k+2,'Broken: seq reverted, but target KV cache still holds rejected tokens',{bad:true}),true,{eq:`BROKEN: target.current_pos = ${k+2}  ≠  len(seq) − 1 = 3`,dims:`${k-1} phantom slots left in target KV cache`,q:{prompt:'Why does forgetting `rollback(target, len(seq) - 1)` not raise a PyTorch error?',options:['The preallocated KV cache still has spare capacity, so later tokens simply append after the rejected slots','PyTorch ignores extra KV cache entries automatically'],answer:0,why:'Shapes remain valid, so nothing crashes—yet every future query attends to phantom rejected tokens.'}}),

 st('On round 2, the replacement `mat` is appended **after** the phantom rejected tokens. Every future token attends back (red dashed arcs) to text that was never generated, so cached logits immediately diverge from a fresh pass.',
  ['prefix = seq[target.current_pos:]'],S=>tracks(S,[['The',1],['cat',1],[D[0],3],['mat',3]],[['The',1,0],['cat',1,0],[D[0],3,0],...D.slice(1).map(w=>[w+' ✗',8,1]),['mat',3,0]],k+3,'Broken: round 2 appends "mat" after phantom slots',{bad:true,arcs:true}),true,{eq:'K_cache = [The, cat, on, <phantom rejected...>, mat]',dims:`cache len = ${k+3} vs true seq len = 4`}),

 st('**Fix 1:** `rollback(target, len(seq) - 1)` rewinds `target.current_pos` to `3` right after `seq` updates, leaving `mat` uncached so round 2 writes it directly into slot `3` over the first rejected token.',
  ['rollback(target, len(seq) - 1)'],S=>tracks(S,[['The',1],['cat',1],[D[0],3],['mat',3]],[['The',1,0],['cat',1,0],[D[0],3,0],['mat',3,0]],3,'Fixed: rollback(target, len(seq) − 1) overwrites rejected slots cleanly'),false,{eq:'FIXED: rollback(target, len(seq) - 1)   ⇒   current_pos == 3',dims:'round 2 overwrites slot 3 cleanly'}),

 st('**Bug 2.** On rejection, `verify` samples from `target_probs[i]` instead of the residual. Dashed yellow outlines show draft `q`: because `q(roof) = 0.45 > p(roof) = 0.10`, `roof` is accepted early *and* sampled again on rejection (`0.10 → 0.15`).',
  ['fix = target_probs[i]'],S=>{
   S.bars('a',66,268,wrong,{...bo,n:8,title:'Broken: resample from p (with draft q outline)'});
   Q.forEach((v,i)=>S.box('qo'+i,66+i*58,268-v/.62*174,44,v/.62*174,{f:'none',s:'var(--s4)',sw:1.8,dash:1}));
   S.bars('b',426,268,P,{...bo,n:1,title:'True target p'});
   S.legend('lg',66,340,[['var(--s8)','broken: min(p,q)+(1−α)p'],['var(--s4)','draft q (q(roof) = 0.45)',{dash:1}],['var(--s1)','true target p']],{itemW:215});
  },true,{eq:'BROKEN: P(x) = min(p(x), q(x)) + (1 − α) · p(x)   (biases q > p upward)',dims:'roof: 0.10 → 0.15 (+50% bias!)'}),

 st('**Fix 2:** resample from `residual(target_probs[i], draft_probs[i])`, the normalised gap `max(p − q, 0)`. Now accepted + resampled equals `p` with zero bias.',
  ['fix = residual(target_probs[i], draft_probs[i])'],S=>{
   S.bars('a',66,268,P,{...bo,n:3,title:'Fixed: residual resampling'});
   S.bars('b',426,268,P,{...bo,n:1,title:'True target p'});
   S.legend('lg',66,340,[['var(--s3)','fixed output = min(p,q) + max(p−q,0)'],['var(--s1)','true target p (exact match)']],{itemW:265});
  },false,{eq:'FIXED: P(x) = min(p(x), q(x)) + max(p(x) − q(x), 0) = p(x)',dims:'exact match · 0.000 TV error'})]}});

/* ---------- e5_race ---------- */
X('e5_race',{idea:'Every architecture choice trades off quality per step, throughput per second, and KV-cache memory. Under a fixed 40-second clock and cache cap, the fastest clean stack wins.',
params:[{id:'opt',label:'Entry design',kind:'toggle',options:['naive batch 64','fused batch 96'],default:'fused batch 96'}],
build({opt}){
 const fast=opt!=='naive batch 64';
 const caches=[
  ['GPT-2 (MHA)',3072,0,'3,072 B  (4L·2·8h·24d·2B)'],
  ['Gemma 3 (3:1)',966,1,'966 B  (1 global + 3 win-12)'],
  ['Llama 3 (8:2)',768,1,'768 B  (4L·2·2kv·24d·2B)'],
  ['Your entry (5L)',640,1,'640 B  (5L·2·1kv·32d·2B)'],
  ['DeepSeek (MLA)',512,1,'512 B  (4L·64d_c·2B)']
 ];
 // Explicit non-overlapping scatter label placements (dx, dy, anchor, leader?)
 const rivals=[
  ['GPT-2',3072,0.74,0,-10,-16,'end',0],
  ['Gemma 3',966,0.76,1,24,6,'start',1],
  ['Llama 3',768,0.74,1,18,-22,'start',1],
  ['DeepSeek',512,0.87,1,-12,0,'end',0],
  ['Kimi K2',512,0.93,1,12,-10,'start',0],
  ['Qwen3-Next',408,1.73,1,12,0,'start',0],
  ['Your entry',640,fast?0.69:0.79,1,-12,fast?4:3,'end',0]
 ];
 return[
 st('Two hard limits turn the 40-second TinyStories race into a real design problem: at most **2,000,000 total parameters** and **1,024 bytes of KV cache per token** at context length 128.',
  ['def build(vocab, parts):'],S=>{
   S.box('p',64,76,290,136,{t:'≤ 2,000,000 params\n(active + inactive)\nvocab = 96 · ctx = 128',fs:13.5,f:mix(1,34),s:ACT,sw:2,r:8});
   S.box('c',406,76,290,136,{t:'≤ 1,024 B / token\nKV cache at ctx = 128\ncounted in bf16 (2 B/val)',fs:13.5,f:mix(4,38),s:TODO,sw:2,r:8});
   S.box('clk',64,244,632,58,{t:'40 seconds wall clock on GPU · TinyStories (22 MB) · lowest validation loss wins',fs:13,f:'var(--surface2)',s:'var(--line)',sw:1.5,r:8});
  },false,{eq:'params ≤ 2,000,000   ∧   cache_bytes(ctx=128) ≤ 1,024 B/tok',dims:'VOCAB = 96 · CTX = 128 · T = 40 s'}),

 st('4-layer MHA (`dim = 192`) needs `4 × 2 × 8 × 24 × 2 B = 3,072 B/tok`—3× over the cap. Legal entries earn their cache with GQA, MQA, MLA, or sliding windows. 5-layer MQA (`6:1`, `d_h = 32`) costs only **640 B/tok**.',
  ['FastMQA(dim, 6, 1)'],S=>{
   S.text('t',50,32,'KV cache per token (bf16 = 2 B/element)',{b:1});
   const x0=176,maxW=296,lx=x0+1024/3072*maxW;
   S.line('cap',lx,54,lx,320,{dash:1,c:TODO,w:2});
   S.text('capt',lx,336,'1,024 B limit',{a:'middle',fs:12,c:TODO,b:1});
   caches.forEach(([n,v,ok,lbl],i)=>{
    const w=v/3072*maxW,y=74+i*48;
    lab(S,'l'+i,x0-10,y+13,n);
    S.box('b'+i,x0,y,w,26,{f:n.startsWith('Your')?'var(--s3)':ok?'var(--s1)':'var(--s8)',r:2.5});
    S.text('v'+i,x0+w+8,y+13,lbl,{fs:11.5,b:n.startsWith('Your'),mono:1});
   });
  },false,{eq:'KV bytes/tok = L · 2 · n_kv · d_h · 2 B    (MLA: L · d_c · 2 B)',dims:'cap = 1,024 B/tok · 5L MQA 6:1 = 640 B/tok'}),

 st('**Throughput counts.** Fusing QKV, SwiGLU (`gate_up`), `F.rms_norm`, and passing `is_causal=True` slashes kernel launches (~35/step vs ~95 unfused). A Python token loop (`DeltaNet`) launches ~3,900 tiny kernels/step and completes only **2%** as many steps!',
  ['is_causal=True'],S=>{
   S.text('t',50,36,'Same 40 seconds on the wall clock (steps & kernel launches/step)',{b:1});
   const x0=238,rows=[
    ['Fused MQA + SDPA + RMSNorm',100,3,'100%  (~4,100 steps · ~35 ops)'],
    ['Mini Llama 3 (unfused)',80,1,'80%   (~3,300 steps · ~95 ops)'],
    ['Mini DeepSeek (MLA + MoE)',36,4,'36%   (~1,500 steps · ~210 ops)'],
    ['Mini Qwen3-Next (Py loop)',2,8,'2%    (~80 steps · ~3,900 ops)']
   ];
   rows.forEach(([n,v,c,lbl],i)=>{
    const w=Math.max(8,v*2.55),y=84+i*60;
    lab(S,'l'+i,x0-10,y+13,n);
    S.box('b'+i,x0,y,w,26,{f:`var(--s${c})`,r:2.5});
    S.text('v'+i,x0+w+10,y+13,lbl,{fs:12,b:i===0,mono:1});
   });
  },false,{eq:'steps(40 s) = 40 s / (compute_time + kernel_launch_overhead)',dims:'fused ops ~35/step vs Python loop ~3,900/step',q:{prompt:'Why does the teaching DeltaNet (O(T) linear attention) finish ~50× fewer steps in 40 seconds than quadratic SDPA at ctx = 128?',options:['Its Python loop over 128 tokens launches thousands of tiny GPU kernels per step, starving the GPU','Linear attention performs more floating-point operations at ctx = 128'],answer:0,why:'At small context length (128), GPU kernel-launch overhead dominates FLOPs; fused C++/Flash kernels beat Python loops by an order of magnitude.'}}),

 st(`**Kernel overhead vs optimiser smarts.** ${fast?'At 2M params on a fast GPU, **fused AdamW + batch 96** pushes far more tokens per second than an unfused loop, reaching a lower loss inside 40 seconds.':'At batch 64 with unfused overhead, the GPU sits under-utilised between steps. Toggle to **fused batch 96** above.'}`,
  ['decay = [p for p in model.parameters()','fused=(dev == "cuda")'],S=>{
   const p=S.axes('ax',90,72,560,210,[0,40],[0.65,1.6],{
    title:'Validation loss over 40 wall-clock seconds',yl:'val loss (nats)',xl:'seconds elapsed',
    xt:[[0,'0s'],[10,'10s'],[20,'20s'],[30,'30s'],[40,'40s']],
    yt:[[0.7,'0.7'],[1.1,'1.1'],[1.5,'1.5']]});
   S.curve('ad',range(41).map(t=>p(t,0.79+.75*Math.exp(-t/9))),{c:'var(--s2)',w:fast?2:3.5,o:fast?.5:1});
   S.curve('mu',range(41).map(t=>p(t,0.69+.82*Math.exp(-t/7.5))),{c:'var(--s1)',w:fast?3.5:2,o:fast?1:.45});
   S.text('al',636,p(40,0.79)[1]-24,'naive batch 64 (~0.79)',{a:'end',fs:12.5,c:'var(--s2)',b:!fast});
   S.text('ml',636,p(40,0.69)[1]-12,'fused batch 96 (~0.69)',{a:'end',fs:12.5,c:'var(--s1)',b:fast});
  },false,{eq:'val_loss(40 s) depends on tokens/sec × learning_per_token',dims:`design: ${opt} · fused AdamW on CUDA`}),

 st('**Schedule for a clock, not steps.** `lr_scale(t)` receives elapsed share `t ∈ [0, 1]` of the 40 seconds: a `4%` linear warmup followed by a cosine down to `0.03` so the final seconds settle cleanly.',
  ['def lr_scale(t):','math.cos(math.pi * (t - 0.04) / 0.96)'],S=>{
   const p=S.axes('ax',90,74,560,208,[0,1],[0,1.08],{
    title:'Wall-clock schedule lr_scale(t)',yl:'lr_scale(t)',xl:'elapsed fraction t = spent / 40 s',
    xt:[[0,'0'],[.25,'0.25'],[.5,'0.50'],[.75,'0.75'],[1,'1.0']],
    yt:[[0,'0'],[.5,'0.5'],[1,'1.0']]});
   const wx=p(0.04,1)[0];
   S.line('wm',wx,74,wx,282,{dash:1,c:'var(--s4)',w:1.5});
   S.text('wmt',wx+8,84,'warmup ends (t = 0.04)',{fs:11.5,c:'var(--s4)',b:1});
   S.curve('sc',range(81).map(i=>{const t=i/80,v=t<.04?Math.max(.02,t/.04):.03+.97*.5*(1+Math.cos(Math.PI*(t-.04)/.96));return p(t,v)}),{w:3.5,c:'var(--s1)'});
   S.text('fl',642,p(1,0.03)[1]-12,'floor 0.03 (< 0.5 · peak)',{a:'end',fs:11.5,c:INK2});
  },false,{eq:'t < 0.04: max(0.02, t/0.04)  |  else: 0.03 + 0.97·½(1 + cos(π(t−0.04)/0.96))',dims:'t ∈ [0, 1] · finite · ≥ 0 · ends at 0.03'}),

 st('The trade-off in one chart: KV cache per token on x, validation loss on y. Lower and further left is better—and legal entries must stay left of the dashed **1,024 B** cap.',
  ['model = GPT(vocab, dim, 5, 6, 128'],S=>{
   const p=S.axes('ax',90,68,560,210,[0,3200],[0.60,1.85],{
    title:'KV cache vs validation loss (40 s, reference GPU)',yl:'val loss (nats)',xl:'KV cache (bytes / token)',
    xt:[[0,'0'],[512,'512'],[1024,'1,024'],[2048,'2,048'],[3072,'3,072']],
    yt:[[0.7,'0.7'],[1.0,'1.0'],[1.4,'1.4'],[1.8,'1.8']]});
   const lx=p(1024,0.60)[0];
   S.line('cap',lx,68,lx,278,{dash:1,c:TODO,w:2});
   S.text('capt',lx+8,82,'1,024 B limit',{fs:12,c:TODO,b:1});
   rivals.forEach(([n,kv,ls,ok,dx,dy,an,ldr],i)=>{
    const e=p(kv,ls),isMe=n==='Your entry';
    if(ldr)S.line('rl'+i,e[0],e[1],e[0]+dx-(an==='start'?2:-2),e[1]+dy,{c:'var(--line)',w:1});
    S.dot('r'+i,e[0],e[1],isMe?8.5:6,{f:isMe?'var(--s3)':ok?'var(--s1)':'var(--s8)'});
    S.text('rt'+i,e[0]+dx,e[1]+dy,n,{a:an,fs:11.5,b:isMe,c:isMe?GOOD:'var(--ink)'});
   });
   S.legend('lg',90,348,[['var(--s3)','Your entry'],['var(--s1)','Legal rival (≤ 1,024 B)'],['var(--s8)','Over limit (> 1,024 B)'],[TODO,'1,024 B cap',{dash:1}]],{itemW:162});
  },false,{eq:'Pareto front: minimise val_loss(40 s)  s.t.  cache ≤ 1,024 B/tok',dims:`Your entry: 640 B/tok · loss ~${fast?'0.69':'0.79'} nats`})]}});
})();
