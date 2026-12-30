/* Act 6: images, image and text, time series, tables, 3D, weather. */
(()=>{const{X,st,f,rng,rand,tr,dot,mm,soft,sum,range,mix,heat}=Explain;
const INK2='var(--ink2)',GOOD='var(--good)',BAD='var(--bad)',TODO='var(--todo)',ACT='var(--act)';
const lab=(S,id,x,y,t,o={})=>S.text(id,x,y,t,{a:'end',fs:12.5,c:INK2,...o});

/* ---------- f1 ---------- */
X('f1_vit',{idea:'A transformer reads a list of vectors. It does not care whether they came from words. Cut a picture into squares, turn each square into a vector, and it can read pictures.',
params:[{id:'p',label:'Patch size',kind:'toggle',options:[2,4],default:4}],
build({p}){
 const I=['..##....','..##....','..###...','..####..','..#####.','.#######','.#######','.##..##.'].map((r,y)=>[...r].map((c,x)=>c==='#'?.55+.4*((x*3+y*5)%4)/3:.02));
 const n=8/p,N=n*n,show=Math.min(N,8),at=(y,x)=>Math.floor(y/p)*n+Math.floor(x/p);
 const px=(S,g=0,o={})=>{const c=o.c??26,x0=o.x0??56,y0=o.y0??74;
  I.forEach((r,y)=>r.forEach((v,x)=>S.box(`p${y}_${x}`,x0+x*c+Math.floor(x/p)*g,y0+y*c+Math.floor(y/p)*g,c-1,c-1,{f:v<.1?'var(--surface2)':mix(1,v*72),r:1,s:o.hot?.(y,x)?TODO:undefined,sw:1.5})))};
 const flat=range(N).map(i=>{const o=[];for(let y=0;y<8;y++)for(let x=0;x<8;x++)if(at(y,x)===i)o.push(I[y][x]);return o});
 const r=rng(3),E=rand(r,p*p,4).map(a=>a.map(v=>v*(p===4?.6:1.2))),tok=mm(flat,E);
 const R=i=>Math.floor(i/n),C=i=>i%n;
 const pos=range(N).map(i=>[Math.sin(R(i)),Math.cos(R(i)),Math.sin(C(i)),Math.cos(C(i))]);
 const tokPos=tok.map((v,i)=>v.map((x,j)=>x+pos[i][j]*.5));
 const q=N>4?5:1,att=soft(tokPos.map(t=>dot(t,tokPos[q])*.8));
 const enc=tokPos.map((_,i)=>{const a=soft(tokPos.map(t=>dot(t,tokPos[i])*.8));return range(4).map(d=>sum(tokPos.map((t,j)=>a[j]*t[d])))});
 const pooled=range(4).map(d=>sum(enc.map(row=>row[d]))/N);
 const cls=[['boot',2.1],['bag',.5],['shirt',.2],['dress',-.4]],pr=soft(cls.map(z=>z[1]));
 const rows=(S,gx,y0,w,h,g=5,lbl='patch ')=>{
  flat.slice(0,show).forEach((row,i)=>{const y=y0+i*(h+g);lab(S,'fl'+i,gx-8,y+h/2,lbl+i,{fs:11.5});
   row.forEach((v,j)=>S.box(`f${i}_${j}`,gx+j*w,y,w-1,h,{f:v<.1?'var(--surface2)':mix(1,v*72),r:1}))});
  if(N>show)S.text('more',gx,y0+show*(h+g)+10,`… and ${N-show} more patches`,{fs:11.5,c:INK2})};
 const rh=p===4?38:24,rg=p===4?6:5;
 return[
 st('A picture of a boot, 8 by 8 pixels. To the computer it is a grid of 64 brightness values. One token per pixel would work, but attention compares every token with every other, and a real photo has far too many pixels.',
  ['b, c, h, w = images.shape'],
  S=>{S.text('t',56,48,'8 × 8 greyscale image',{b:1});px(S,0);S.text('sh',56,298,'(B, C=1, H=8, W=8)',{mono:1,fs:11.5,c:INK2});
   S.legend('lg',56,334,[['var(--surface2)','dark (≈ 0)',{s:'var(--line)'}],[mix(1,65),'bright (≈ 1)']]);
   S.text('pt',344,48,'ViT shape pipeline',{b:1});
   [[`(B, 1, 8, 8)    image`,1],[`(B, ${N}, ${p*p})      patchify (p=${p})`,0],[`(B, ${N}, 4)       embed + 2D pos`,0],[`(B, ${N}, 4) → (B, 4)  encoder → mean`,0],[`(B, 4)          linear head (classes)`,0]].forEach(([tx,on],i)=>{
    S.box('st'+i,344,76+i*50,368,36,{t:tx,mono:1,fs:12,f:on?mix(1,30):'var(--surface2)',s:on?ACT:'var(--line)',sw:on?2:1,b:on})})},
  false,{title:'Pixels',eq:'I ∈ ℝ^(B × C × H × W)   (64 pixels → 64² = 4,096 pairs if unpatched)',dims:'(B, 1, 8, 8)'}),

 st(`Cut it into non-overlapping squares of ${p} × ${p} pixels. That gives **${N} patches** (${n} rows × ${n} columns). Halving the patch side length multiplies the token count by 4 and full attention work by **16×**.`,
  ['x = images.reshape(b, c, h // p, p, w // p, p)'],
  S=>{S.text('t',56,48,`${N} patches of ${p} × ${p}`,{b:1});px(S,10,{c:25,x0:56,y0:74});
   range(N).forEach(i=>{const cx=56+(C(i)+.5)*p*25+C(i)*10,cy=74+(R(i)+.5)*p*25+R(i)*10;
    S.pill('id'+i,cx-14,cy-10,String(i),{w:28,h:20,fs:11,f:'var(--surface)',s:ACT})});
   S.text('ct',344,48,'Attention pairs: N² ∝ p⁻⁴',{b:1});
   S.bars('ab',380,266,[16,256],{w:96,g:54,h:164,max:260,yt:[[0,'0'],[128,'128'],[256,'256']],l:['p = 4 (N=4)','p = 2 (N=16)'],t:v=>v+' pairs',f:(_,i)=>i===(p===2?1:0)?'var(--s2)':'var(--s1)'});
   S.text('cn',344,320,`Active: p = ${p} → N = ${N} tokens, ${N*N} attention pairs`,{fs:12.5,c:INK2})},
  false,{title:'Cut patches',eq:`N = (H / p) · (W / p) = ${n} × ${n} = ${N},   cost ∝ N² = ${N*N}`,dims:`(B, 1, 8, 8) → (B, 1, ${n}, ${p}, ${n}, ${p})`}),

 st(`Write out each patch as one row of ${p*p} numbers in reading order: left to right, then top to bottom. \`permute(0, 2, 4, 1, 3, 5)\` groups the two block axes before flattening.`,
  ['x = x.permute(0, 2, 4, 1, 3, 5)','return x.reshape(b, (h // p)'],
  S=>{S.text('t',40,48,'Patches (reading order)',{b:1});px(S,8,{c:24,x0:40,y0:76});
   S.line('ar',268,184,312,184,{arr:1});S.text('al',290,168,'permute',{a:'middle',mono:1,fs:11.5,c:INK2});
   S.text('t2',390,48,`Flattened rows (${p*p} pixels each)`,{b:1});
   rows(S,390,76,p===4?18:42,rh,rg);
   S.text('sh',390,p===4?272:344,`(B, N=${N}, C·p²=${p*p})`,{mono:1,fs:11.5,c:INK2})},
  false,{title:'Flatten',eq:'permute(0, 2, 4, 1, 3, 5) → reshape(B, N, C·p²)',dims:`(B, 1, 8, 8) → (B, ${N}, ${p*p})`}),

 st(`**The classic mistake** is a \`reshape\` without \`permute\`. Row 0 then grabs the first ${p*p} pixels in memory (outlined)—a horizontal strip across the top, not a ${p} × ${p} square. The shape matches, nothing crashes, and accuracy quietly suffers.`,
  ['x = x.permute(0, 2, 4, 1, 3, 5)'],
  S=>{S.text('t',56,48,'What plain reshape puts in row 0',{b:1});px(S,0,{hot:(y,x)=>y*8+x<p*p});
   S.box('w1',330,86,386,86,{t:`Plain reshape (BUG):\nrow 0 = memory[0..${p*p-1}]\n→ ${p===4?'top 2 full rows (a 2×8 strip!)':'top-left 1×4 horizontal strip!'}`,f:mix(8,18),s:BAD,fs:13});
   S.box('w2',330,196,386,86,{t:`permute(0,2,4,1,3,5) + reshape (RIGHT):\nrow 0 = rows 0..${p-1}, cols 0..${p-1}\n→ one true ${p} × ${p} square patch`,f:mix(3,18),s:GOOD,fs:13})},
  false,{title:'Reshape trap',eq:`BUG: reshape(B, ${N}, ${p*p}) slices strips, not ${p}×${p} squares`,dims:`same shape (B, ${N}, ${p*p}), wrong pixels!`,
   q:{prompt:'If you halve the patch side length `p` (e.g. 4 → 2), how does full attention compute scale?',options:['4× more tokens, ~16× more attention work','2× more tokens, ~4× more attention work'],answer:0,why:'Patches grow as `1/p²` (4×) and full attention is quadratic in token count (`4² = 16×`).'}}),

 st(`One learned projection matrix \`W_E\` turns each row of ${p*p} pixels into a token vector (width 4 here, 128 in the experiment). From here on, nothing in the model knows this came from pixels.`,
  ['self.embed = nn.Linear(channels * p * p, dim)'],
  S=>{const gx=p===4?64:112;S.text('t1',gx,48,'Patchify(I)',{b:1});rows(S,gx,82,p===4?12:28,rh,rg,'p');
   S.text('sh1',gx,p===4?270:344,`(B, ${N}, ${p*p})`,{mono:1,fs:11.5,c:INK2});
   S.text('mul',276,184,'×',{a:'middle',b:1,fs:18});
   if(p===4){S.mat('W',296,82,E,{cw:17,ch:11,g:2,max:1.2,t:()=>'',title:'W_E',shape:'(16, 4)'})}
   else{S.mat('W',292,130,E,{cw:24,ch:24,g:3,max:1.4,fs:10,title:'W_E',shape:'(4, 4)'})}
   S.line('ar',402,184,454,184,{arr:1});S.text('al',428,168,'embed',{a:'middle',mono:1,fs:11.5,c:INK2});
   S.mat('t',472,82,tok.slice(0,show),{cw:42,ch:rh,g:rg,max:2,title:'X_emb',shape:`(B, ${N}, 4)`,pos:(i,j)=>[472+j*46,82+i*(rh+rg)]})},
  false,{title:'Embed',eq:'X_emb = Patchify(I) · W_E + b_E',dims:`(B, ${N}, ${p*p}) @ (${p*p}, 4) → (B, ${N}, 4)`}),

 st('Attention treats tokens as an unordered set. Give each patch a 2D sin/cos position: the **first half** encodes its row (`sin r, cos r`), the **second half** its column (`sin c, cos c`). Patches on the same row share the left half.',
  ['r = torch.arange(rows).repeat_interleave(cols)','c = torch.arange(cols).repeat(rows)','torch.cat([axis(r, dim // 2), axis(c, dim // 2)]'],
  S=>{S.text('t1',36,48,'Patch grid (r, c)',{b:1});px(S,8,{c:23,x0:36,y0:94});
   S.mat('pos',292,94,pos.slice(0,show),{cw:48,ch:rh,g:rg,n:3,max:1.2,cl:['sin r','cos r','sin c','cos c'],ct:'row half  |  col half',title:'2D sin/cos pos P',shape:`(${N}, 4)`,pos:(i,j)=>[292+j*52,94+i*(rh+rg)]});
   S.line('div',394,78,394,94+show*(rh+rg)-rg,{c:ACT,w:2,dash:1});
   range(show).forEach(i=>S.text('rc'+i,512,94+i*(rh+rg)+rh/2,`r=${R(i)}, c=${C(i)}`,{mono:1,fs:12,c:INK2}))},
  false,{title:'2D positions',eq:'P[i] = [ sin r_i, cos r_i  |  sin c_i, cos c_i ]',dims:`(${N}, 4)   [D/2 row + D/2 col]`}),

 st('Add the 2D position matrix `P` elementwise to the embedded patch tokens `X_emb`. Now every vector carries both **what** pixels sit in the square and **where** that square lives in the image.',
  ['x = self.embed(patchify(images, self.p)) + self.pos'],
  S=>{S.mat('t',38,94,tok.slice(0,show),{cw:38,ch:rh,g:rg,max:2,title:'X_emb',ty:60,shape:`(B, ${N}, 4)`,pos:(i,j)=>[38+j*41,94+i*(rh+rg)]});
   S.text('pl',216,178,'+',{a:'middle',b:1,fs:20});
   S.mat('pos',234,94,pos.slice(0,show),{cw:38,ch:rh,g:rg,n:3,max:1.2,cl:['sr','cr','sc','cc'],title:'pos P',ty:60,shape:`(${N}, 4)`,pos:(i,j)=>[234+j*41,94+i*(rh+rg)]});
   S.line('div',314.5,82,314.5,94+show*(rh+rg)-rg,{c:ACT,w:1.5,dash:1});
   S.text('eq',412,178,'=',{a:'middle',b:1,fs:20});
   S.mat('x0',430,94,tokPos.slice(0,show),{cw:42,ch:rh,g:rg,n:1,max:2.2,title:'Encoder input X₀',ty:60,shape:`(B, ${N}, 4)`,pos:(i,j)=>[430+j*45,94+i*(rh+rg)]});
   range(show).forEach(i=>S.text('rc'+i,622,94+i*(rh+rg)+rh/2,`(${R(i)},${C(i)})`,{mono:1,fs:11.5,c:INK2}))},
  false,{title:'Embed + Pos',eq:'X₀ = X_emb + P',dims:`(B, ${N}, 4) + (${N}, 4) → (B, ${N}, 4)`}),

 st(`Ordinary transformer blocks follow, with **no causal mask**: every patch attends to all ${N} patches, including itself (loop). Thicker lines show stronger attention from patch ${q}.`,
  ['x = self.encoder(x)'],
  S=>{px(S,10,{c:25,x0:44,y0:76});S.text('t',44,48,`Patch ${q} attends globally`,{b:1});
   const ctr=i=>[44+(C(i)+.5)*p*25+C(i)*10,76+(R(i)+.5)*p*25+R(i)*10],e=ctr(q);
   range(N).forEach(i=>{if(i!==q){const z=ctr(i);S.line('l'+i,e[0],e[1],z[0],z[1],{c:'var(--s2)',w:1+att[i]*(N>4?22:9)})}});
   S.curve('slf',range(17).map(k=>{const a=-Math.PI*.7+k/16*Math.PI*1.9;return[e[0]+14+11*Math.cos(a),e[1]-14+11*Math.sin(a)]}),{c:'var(--s2)',w:1.8+att[q]*(N>4?20:9)});
   S.dot('d',e[0],e[1],7,{f:'var(--s2)'});
   if(N<=4){
    S.bars('w',416,286,att,{w:54,g:18,h:170,max:1,yt:[[0,'0'],[.5,'0.5'],[1,'1.0']],l:range(N).map(i=>i===q?`p${i}*`:`p${i}`),f:(_,i)=>i===q?'var(--s2)':'var(--s1)',title:`Attention weights from patch ${q}`,ty:64});
    S.text('wn',416,336,`* = self-attention (${f(att[q],2)}); all ${N} sum to 1.00`,{fs:12,c:INK2});
   }else{
    const top=range(N).sort((a,b)=>att[b]-att[a]).slice(0,6);if(!top.includes(q))top[5]=q;
    const mx=Math.max(.2,Math.ceil(Math.max(...top.map(i=>att[i]))*10)/10);
    S.bars('w',390,286,top.map(i=>att[i]),{w:44,g:12,h:170,max:mx,yt:[[0,'0'],[mx/2,f(mx/2,2)],[mx,f(mx,2)]],l:top.map(i=>i===q?`p${i}*`:`p${i}`),f:(_,j)=>top[j]===q?'var(--s2)':'var(--s1)',title:`Top-6 weights from patch ${q} (of 16)`,ty:64});
    S.text('wn',390,336,`* = self (${f(att[q],2)}); all 16 weights sum to 1.00`,{fs:12,c:INK2});
   }},
  false,{title:'Self-attention',eq:'X_enc = Encoder(X₀)    (bidirectional: no causal mask)',dims:`(B, ${N}, 4) → (B, ${N}, 4)`}),

 st('Average the contextualised patch vectors across the sequence into one pooled vector, then project to class logits. A ViT is just an unmasked transformer with patches instead of words.',
  ['return self.head(x.mean(dim=1))'],
  S=>{S.mat('xe',36,82,enc.slice(0,show),{cw:36,ch:rh,g:rg,max:2,title:'Encoder out X_enc',shape:`(B, ${N}, 4)`,pos:(i,j)=>[36+j*39,82+i*(rh+rg)]});
   S.line('a1',198,186,252,186,{arr:1});S.text('al1',225,168,'mean',{a:'middle',mono:1,fs:11.5,c:INK2});
   S.mat('pl',264,114,pooled.map(v=>[v]),{cw:56,ch:32,g:5,n:3,max:1.5,title:'Pooled',shape:'(B, 4)'});
   S.line('a2',330,186,386,186,{arr:1});S.text('al2',358,168,'head',{a:'middle',mono:1,fs:11.5,c:INK2});
   S.bars('c',428,286,pr,{w:58,g:20,h:170,max:1,n:3,yt:[[0,'0'],[.5,'0.5'],[1,'1.0']],l:cls.map(z=>z[0]),title:'Class probabilities (B, 4)',ty:64})},
  false,{title:'Pool & head',eq:`logits = Head( (1/${N}) Σ_{i=0}^{${N-1}} X_enc[:, i] )`,dims:`(B, ${N}, 4) → (B, 4) → (B, 4)`})
]}});

/* ---------- f2 ---------- */
X('f2_vlm',{idea:'Take a language model and a vision encoder that have never met. Train one small adapter between them, and the language model can answer questions about pictures.',
params:[{id:'it',label:'Training steps of the adapter',kind:'range',options:[0,5,20,60],default:60}],
build({it}){
 const W=['red disc','blue ring','green cross','empty'],colIdx=[8,1,3,4];
 const Wv=[[1.6,1.1],[-1.4,1.2],[-1.2,-1.3],[1.3,-1.2]],a=2.3;
 const F0=Wv.map(([x,y])=>[(.55*(x*Math.cos(a)-y*Math.sin(a)))+.25,(.8*(x*Math.sin(a)+y*Math.cos(a)))-.2]);
 let M=[[.3,0],[0,.3]],B=[0,0];
 const ap=v=>[M[0][0]*v[0]+M[0][1]*v[1]+B[0],M[1][0]*v[0]+M[1][1]*v[1]+B[1]],P0=F0.map(ap);
 for(let s=0;s<it;s++){const g=[[0,0],[0,0]],gb=[0,0];F0.forEach((v,i)=>{const o=ap(v),e=[o[0]-Wv[i][0],o[1]-Wv[i][1]];for(const k of[0,1]){g[k][0]+=e[k]*v[0]/2;g[k][1]+=e[k]*v[1]/2;gb[k]+=e[k]/2}});for(const k of[0,1]){M[k][0]-=.35*g[k][0];M[k][1]-=.35*g[k][1];B[k]-=.35*gb[k]}}
 const P=F0.map(ap),err0=Math.sqrt(sum(P0.map((o,i)=>(o[0]-Wv[i][0])**2+(o[1]-Wv[i][1])**2))/4),err=Math.sqrt(sum(P.map((o,i)=>(o[0]-Wv[i][0])**2+(o[1]-Wv[i][1])**2))/4);
 const pic=(S,x,y,c=62)=>{range(4).forEach(i=>S.box('c'+i,x+(i%2)*(c+4),y+(i>>1)*(c+4),c,c,{f:'var(--surface2)',s:'var(--line)',sw:1}));S.dot('o0',x+c/2,y+c/2,18,{f:'var(--s8)'});S.box('o1',x+c+4+c/2-17,y+c/2-17,34,34,{r:17,f:'none',s:'var(--s1)',sw:7})};
 const ids=['<image>','<image>','<image>','<image>','colour','left?','red'];
 const seq=(S,y,fn,n=7,x0=56,h=36)=>range(n).forEach(j=>S.box('s'+j,x0+j*94,y,88,h,{t:ids[j],fs:12.5,...fn(j)}));
 const vec=(S,id,x,y,h,n,k)=>range(k).forEach(j=>S.box(`${id}_${j}`,x,y+j*(h+3),22,h,{f:mix(n,22+((j*37+x)%5)*10),r:2}));
 const plane=(S,Q,ttl,eVal)=>{
  const m=S.axes('ax',86,64,298,256,[-2.4,2.4],[-2.4,2.4],{title:ttl,y0:1,xt:[[-2,'−2'],[0,'0'],[2,'+2']],yt:[[-2,'−2'],[0,'0'],[2,'+2']],xl:'text dim 0',yl:'dim 1'});
  const z0=m(0,-2.4),z1=m(0,2.4);S.line('x0',z0[0],z0[1],z1[0],z1[1],{c:'var(--line)',w:1,dash:1});
  Wv.forEach((v,i)=>{const e=m(...v),ci=colIdx[i];S.box('w'+i,e[0]-9,e[1]-9,18,18,{f:mix(ci,40),s:`var(--s${ci})`})});
  Q.forEach((v,i)=>{const e=m(...v),w=m(...Wv[i]),ci=colIdx[i];S.line('g'+i,e[0],e[1],w[0],w[1],{dash:1,c:'var(--line)'});S.dot('v'+i,e[0],e[1],8,{f:`var(--s${ci})`})});
  S.text('lt',436,70,'Word & patch colour key',{b:1,fs:13});
  W.forEach((t,i)=>{const ci=colIdx[i];S.box('k'+i,436,92+i*32,15,15,{f:`var(--s${ci})`,r:3});S.text('kt'+i,460,100+i*32,t,{fs:13})});
  S.box('mk1',436,232,14,14,{f:'var(--surface2)',s:INK2,sw:1.5,r:2});S.text('n1',460,239,'square: frozen word embedding',{fs:12.5,c:INK2});
  S.dot('mk2',443,268,7,{f:INK2});S.text('n2',460,268,'dot: projected image patch',{fs:12.5,c:INK2});
  S.pill('er',436,296,`mean gap = ${f(eVal,2)}`,{f:eVal<.15?mix(3,25):mix(4,25),s:eVal<.15?GOOD:'var(--s4)'})};
 return[
 st('Two finished models. The vision encoder turns a picture into patch vectors; the language model has only ever read words. Both backbones are **frozen**—only a tiny bridge between them will train.',
  ['class Projector'],
  S=>{pic(S,44,96);S.text('t',44,70,'Picture',{b:1});S.text('sp',44,242,'(3, 32, 32)',{mono:1,fs:11.5,c:INK2});
   S.line('a1',178,160,224,160,{arr:1});
   S.box('ve',230,114,146,92,{t:'vision encoder\n(frozen)',f:mix(4,32),s:'var(--s4)'});S.text('sv',303,222,'(B, 4, d_v=4)',{a:'middle',mono:1,fs:11.5,c:INK2});
   S.line('a2',382,160,414,160,{arr:1});
   S.box('pj',420,126,100,68,{t:'Projector\n(trainable)',f:mix(5,28),s:'var(--s5)',dash:1,fs:12.5});
   S.line('a3',526,160,558,160,{arr:1});
   S.box('lm',564,114,152,92,{t:'language model\n(frozen)',f:mix(1,32),s:'var(--s1)'});S.text('sl',640,222,'(B, T, d_t=6)',{a:'middle',mono:1,fs:11.5,c:INK2});
   S.text('nt',380,294,'Only ~3% of parameters (the projector) update; backprop still passes ∂L/∂H through the frozen LM.',{a:'middle',fs:12.5,c:INK2})},
  false,{title:'Frozen pair',eq:'V = Projector(Eyes(img))  →  FrozenLM([V, E_tok(question)])',dims:'d_v=4 → d_t=6'}),

 st('Their vector spaces do not match in width or meaning. The **projector** translates with two linear layers and a GELU (`Linear → GELU → Linear`, hidden width `text_dim`).',
  ['nn.Linear(vision_dim, text_dim), nn.GELU()'],
  S=>{S.text('t',68,62,'Vision features F',{b:1});range(4).forEach(i=>vec(S,'v'+i,68+i*38,116,24,4,4));S.text('sh1',68,242,'(B, 4, d_v=4)',{mono:1,fs:11.5,c:INK2});
   S.line('a',218,170,268,170,{arr:1});
   S.box('pj',276,108,186,124,{t:'Projector\nLinear(4 → 6)\nGELU\nLinear(6 → 6)',f:mix(5,32),s:'var(--s5)',fs:13});
   S.line('b',470,170,520,170,{arr:1});
   S.text('t2',532,62,'Word-sized V',{b:1});range(4).forEach(i=>vec(S,'w'+i,532+i*38,94,22,1,6));S.text('sh2',532,262,'(B, 4, d_t=6)',{mono:1,fs:11.5,c:INK2})},
  false,{title:'Projector MLP',eq:'V = W₂ · GELU(W₁ F + b₁) + b₂',dims:'(B, 4, 4) → (B, 4, 6) → (B, 4, 6)'}),

 st('In the token sequence `ids`, reserve one `<image>` placeholder per visual patch. The boolean mask `hole = ids == image_token` marks where image vectors will be spliced in.',
  ['hole = ids == image_token'],
  S=>{S.text('t',56,56,'Token ids  (B, T=7)',{b:1});
   range(7).forEach(j=>S.text('ix'+j,100+j*94,96,String(j),{a:'middle',mono:1,fs:12,c:INK2}));
   seq(S,112,j=>({f:j<4?mix(4,40):j===6?mix(3,45):'var(--surface2)'}));
   range(7).forEach(j=>S.text('hl'+j,100+j*94,168,j<4?'True':'False',{a:'middle',mono:1,fs:11.5,c:j<4?TODO:INK2}));
   S.legend('lg',56,244,[[mix(4,40),'<image> placeholder (hole=True)'],['var(--surface2)','question tokens',{s:'var(--line)'}],[mix(3,45),'answer token']])},
  false,{title:'Placeholders',eq:'hole = (ids == image_token)',dims:'ids: (B, 7),  hole: (B, 7) bool'}),

 st('Embed all tokens as usual, clone `word_vectors`, and overwrite `out[hole]` with the projected image vectors (all vectors have width **`d_t = 6`**). That is all of multimodal input.',
  ['out = word_vectors.clone()','out[hole] = image_vectors'],
  S=>{S.text('t',56,42,'Token ids',{b:1});
   range(7).forEach(j=>S.text('ix'+j,100+j*94,64,String(j),{a:'middle',mono:1,fs:11.5,c:INK2}));
   seq(S,76,j=>({f:j<4?mix(4,40):j===6?mix(3,45):'var(--surface2)'}),7,56,32);
   range(7).forEach(j=>{S.line('ar'+j,100+j*94,112,100+j*94,148,{arr:1,c:j<4?'var(--s4)':'var(--s1)'});S.text('al'+j,107+j*94,129,j<4?'V['+j+']':'E_tok',{a:'start',mono:1,fs:10,c:INK2})});
   S.text('t2',56,158,'Merged vectors entering LM  (B, T=7, d_t=6)',{b:1,fs:13});
   range(7).forEach(j=>vec(S,'e'+j,89+j*94,174,19,j<4?4:1,6));
   S.legend('lg',56,342,[[mix(4,42),'from projector V (d_t=6)'],[mix(1,42),'from word table E_tok (d_t=6)']])},
  false,{title:'Splice vectors',eq:'out = word_vectors.clone();  out[hole] = V.reshape(-1, D).to(out.dtype)',dims:'(B, 7, 6)  [4 visual + 3 text]'}),

 st('**Count holes per row!** Flat boolean indexing consumes `image_vectors.reshape(-1, D)` as one 8-vector stream `[A1..B4]`. If text A has 3 holes and text B has 5, the total is still 8—and **A4 silently leaks into text B**.',
  ['assert (hole.sum(1) == image_vectors.shape[1]).all()'],
  S=>{S.text('ft',56,34,'Flattened stream: image_vectors.reshape(-1, D)  (8 vectors)',{b:1,fs:13});
   ['A1','A2','A3','A4','B1','B2','B3','B4'].forEach((lb,k)=>S.box('fl'+k,56+k*80,50,72,30,{t:lb,mono:1,fs:12.5,f:mix(k<4?4:5,42),s:k===3?BAD:undefined,b:k===3}));
   [['text A: 3 holes (1 too few)',3],['text B: 5 holes (1 too many)',5]].forEach(([t,k],i)=>{
    S.text('t'+i,56,118+i*108,t,{b:1,fs:13,c:BAD});
    range(6).forEach(j=>{const from=i*3+j,im=j<k,leak=im&&i===1&&from<4;
     S.box(`s${i}_${j}`,56+j*94,134+i*108,86,34,{t:im?(from<4?'A'+(from+1)+(leak?'!':''):'B'+(from-3)):'word',fs:12.5,f:im?mix(from<4?4:5,45):'var(--surface2)',s:leak?BAD:undefined,b:leak})})});
   S.curve('lk',[[332,82],[332,194],[99,194],[99,236]],{dash:1,c:BAD,w:2.2});S.line('lka',99,232,99,240,{arr:1,c:BAD,w:2.2});
   S.text('n',56,316,'3 + 5 = 8 total matches, so flat out[hole] succeeds — A4 lands inside text B!',{b:1,c:BAD,fs:13})},
  false,{title:'Per-row check',eq:'assert (hole.sum(dim=1) == N).all()    (total match ≠ per-row match!)',dims:'flat stream (B·N, D) = (8, 6)'}),

 st('Score **only the answer** (`targets = ids[:, 1:]`, mask `< answer_start − 1` to `−100`). Although the LM weights are frozen, autograd still sends `∂L/∂H` backward through the LM to train the projector.',
  ['targets = ids[:, 1:].clone()','targets[:, :answer_start - 1] = ignore_index'],
  S=>{range(6).forEach(j=>S.text('ix'+j,108+j*94,46,String(j),{a:'middle',mono:1,fs:11.5,c:INK2}));
   lab(S,'l1',58,76,'in');seq(S,58,j=>({f:j<4?mix(4,40):'var(--surface2)'}),6,64,34);
   lab(S,'l2',58,136,'target');range(6).forEach(j=>S.box('y'+j,64+j*94,118,88,34,{t:j===5?'red':'−100',fs:12.5,f:j===5?mix(3,45):'var(--surface2)',s:j===5?GOOD:undefined,o:j===5?1:.55}));
   S.text('an',64+5*94+44,166,'answer_start − 1 = 5',{a:'middle',mono:1,fs:11,c:GOOD});
   S.box('bp',64,218,144,50,{t:'Projector\n(updates θ_proj)',f:mix(5,32),s:'var(--s5)',fs:12.5});
   S.box('bl',294,218,162,50,{t:'Frozen LM\n(∂L/∂W skipped)',f:mix(1,22),s:'var(--line)',fs:12.5});
   S.box('bc',542,218,144,50,{t:'CE Loss\n(slot 5 only)',f:mix(3,28),s:GOOD,fs:12.5});
   S.line('f1',212,243,288,243,{arr:1});S.text('fl1',250,231,'H',{a:'middle',mono:1,fs:11.5,c:INK2});
   S.line('f2',460,243,536,243,{arr:1});S.text('fl2',498,231,'logits',{a:'middle',mono:1,fs:11.5,c:INK2});
   S.line('g1',614,272,614,312,{c:'var(--s5)',w:2,dash:1});S.line('g2',614,312,136,312,{c:'var(--s5)',w:2,dash:1});S.line('g3',136,312,136,274,{arr:1,c:'var(--s5)',w:2,dash:1});
   S.text('gt',375,332,'backward: ∂L/∂H flows through frozen LM layers back to Projector',{a:'middle',mono:1,fs:11.5,c:'var(--s5)'})},
  false,{title:'Loss & grad',eq:'targets[:, :answer_start − 1] = −100;   ∂L/∂θ_proj = (∂L/∂H)(∂H/∂θ_proj)',dims:'targets: (B, T−1=6)',
   q:{prompt:'If every language model weight has `requires_grad = False`, how does the projector still train?',options:['Autograd still propagates ∂L/∂H through the frozen LM back to the projector outputs','It cannot — you must unfreeze at least one LM layer'],answer:0,why:'Freezing LM weights only skips computing ∂L/∂W_LM; the chain rule still computes ∂L/∂H with respect to layer inputs.'}}),

 st('What does the projector learn? Here is a real 2-D projector before training. The projected image patches (dots) sit far from the frozen word embeddings (squares) that describe them.',
  ['return self.net(features)'],
  S=>plane(S,P0,'Before training (step 0)',err0),
  false,{title:'Before training',eq:'V₀ = Projector_init(F)   (misaligned with word space)',dims:'2-D toy projection  |  4 concepts'}),

 st(it?`After ${it} steps, ${err<.15?'each visual patch lands directly on its word embedding. Seeing a red disc now looks identical to reading “red disc”.':'the dots are moving toward their words (mean gap '+f(err,2)+'). Slide to 60 steps to see them align.'}`:'At 0 steps nothing has trained yet. Move the slider to 5, 20, or 60 steps above.',
  ['return self.net(features)'],
  S=>plane(S,P,`After ${it} training steps`,err),
  false,{title:'After training',eq:`V_${it} = Projector_${it}(F)  →  aligns with E_tok  (gap = ${f(err,2)})`,dims:`step ${it} / 60`})
]}});

/* ---------- f3 ---------- */
X('f3_series',{idea:'A forecast model reads a stretch of measurements as a row of patches. The hard parts are around it: bringing every series to the same scale, and saying how sure you are.',
params:[{id:'len',label:'Patch length',kind:'toggle',options:[6,12],default:12},{id:'q',label:'Quantile',kind:'toggle',options:[0.1,0.5,0.9],default:0.9}],
build({len,q}){
 const r=rng(12),T=52,H=20,raw=range(T+H).map(t=>Math.sin(t/12*2*Math.PI)+.35*Math.sin(t/24*2*Math.PI+1)+(r()-.5)*.35);
 const big=raw.map(v=>40+9*v),small=raw.map(v=>6+.8*v),ctx=a=>a.slice(0,T);
 const ms=a=>{const m=sum(a)/a.length;return[m,Math.sqrt(sum(a.map(v=>(v-m)**2))/a.length)]};
 const [mb,sb]=ms(ctx(big)),[mS,sS]=ms(ctx(small)),z=raw.map((_,i)=>(big[i]-mb)/sb);
 const n=Math.floor((T-len)/len)+1,off=T-(len+(n-1)*len);
 const ovS=len/2,ovN=Math.floor((T-len)/ovS)+1,ovOff=T-(len+(ovN-1)*ovS);
 const ln=(m,a,s=0)=>a.map((v,i)=>m(i+s,v));
 const A=(S,yr,t,o={})=>S.axes('ax',86,66,624,204,[0,T+H],yr,{title:t,xl:'hours',xt:[[0,'0'],[24,'24'],[T,`${T} (now)`],[T+H,String(T+H)]],...o});
 const ex=raw.slice(T).map((_,i)=>[(9*(Math.sin((T+i)/12*2*Math.PI)+.35*Math.sin((T+i)/24*2*Math.PI+1))+40-mb)/sb,.115+.003*i]);
 const pin=e=>Math.max(q*e,(q-1)*e);
 return[
 st('Two sensors with the same daily rhythm: one reads around 40, the other around 6. A model fed raw numbers must re-learn the pattern at every scale and breaks on unseen levels.',
  ['def normalize(x'],
  S=>{const m=A(S,[0,56],'Raw sensor readings',{yt:[[0,'0'],[20,'20'],[40,'40'],[56,'56']],yl:'reading'});
   const nw=m(T,0)[0];S.box('fu',nw,66,m(T+H,0)[0]-nw,204,{f:'var(--surface2)',o:.6});
   S.line('now',nw,66,nw,270,{dash:1});S.text('nt',nw+6,78,'now → future',{fs:11.5,c:INK2});
   S.curve('a',ln(m,ctx(big)),{c:'var(--s1)'});S.curve('b',ln(m,ctx(small)),{c:'var(--s2)'});
   S.legend('lg',86,336,[['var(--s1)',`Sensor 1 (μ=${f(mb)}, σ=${f(sb)})`,{line:1}],['var(--s2)',`Sensor 2 (μ=${f(mS)}, σ=${f(sS)})`,{line:1}]],{itemW:250})},
  false,{title:'Raw scales',eq:'x ∈ ℝ^(B × T)   (different offsets & scales per window)',dims:`x: (B, T=${T})`}),

 st(`**RevIN** normalises each window by its own mean and population std (\`unbiased=False\`, \`+ eps\` outside the square root). Both sensors collapse onto the same curve; store \`μ\` and \`σ\` to invert later.`,
  ['mean = x.mean(dim=1, keepdim=True)','return (x - mean) / std, mean, std'],
  S=>{const m=A(S,[-2.6,2.6],'Each window normalised (RevIN)',{y0:1,yt:[[-2,'−2'],[0,'0'],[2,'+2']],yl:'z-score'});
   const nw=m(T,0)[0];S.line('now',nw,66,nw,270,{dash:1});S.text('nt',nw+6,78,'now',{fs:11.5,c:INK2});
   S.curve('a',ln(m,ctx(big).map(v=>(v-mb)/sb)),{c:'var(--s1)',w:5,o:.5});S.curve('b',ln(m,ctx(small).map(v=>(v-mS)/sS)),{c:'var(--s2)',w:2});
   S.legend('lg',86,336,[['var(--s1)','Sensor 1 (norm)',{line:1}],['var(--s2)','Sensor 2 (norm)',{line:1}]],{itemW:170});
   S.pill('st',440,325,`saved: μ₁=${f(mb)}, σ₁=${f(sb)}`,{f:mix(1,16),s:'var(--s1)'})},
  false,{title:'RevIN norm',eq:'z = (x − μ) / (std(x, unbiased=False) + ε)',dims:`z: (B, ${T}),  μ, σ: (B, 1)`}),

 st(`Group ${len} hours per patch (${n} tokens instead of ${T}). Leftover ${off} hours are **dropped at the oldest end** so the last patch ends right at \`t = ${T}\`. The bottom strip shows how an overlapping stride (\`S = ${ovS}\`) also right-aligns to \`t = ${T}\`.`,
  ['start = x.shape[1] - (length','unfold(1, length, stride)'],
  S=>{const m=S.axes('ax',86,56,624,140,[0,T],[-2.6,2.6],{title:`Non-overlapping patches (L=${len}, S=${len}) → ${n} tokens`,y0:1,xt:[[0,'0'],...(off?[[off,String(off)]]:[]),[26,'26'],[T,`${T} (now)`]],yt:[[-2,'−2'],[0,'0'],[2,'+2']],yl:'z'});
   range(n).forEach(i=>{const a=m(off+i*len,0)[0],b=m(off+(i+1)*len,0)[0];S.box('p'+i,a+1,58,b-a-2,136,{f:mix(i%2?1:3,18)});S.text('pl'+i,(a+b)/2,70,'p'+i,{a:'middle',mono:1,fs:11,c:INK2})});
   if(off){const x1=m(0,0)[0],x2=m(off,0)[0];S.box('off',x1,58,x2-x1-1,136,{f:mix(8,30),s:BAD,sw:1});S.text('dl',(x1+x2)/2,126,`drop\n${off}h`,{a:'middle',b:1,fs:11,c:BAD})}
   S.curve('a',ln(m,ctx(z)),{c:'var(--s1)'});
   S.text('ot',86,244,`Overlapping stride S = ${ovS}: ${ovN} patches (start = ${ovOff}, ends at t = ${T})`,{b:1,fs:12.5});
   const mx=t=>86+(t/T)*624;
   if(ovOff){S.box('od',mx(0),262,mx(ovOff)-mx(0),46,{f:mix(8,28),s:BAD,sw:1})}
   range(ovN).forEach(i=>{const a=mx(ovOff+i*ovS),b=mx(ovOff+i*ovS+len),yy=262+(i%2)*25;
    S.box('ov'+i,a+1,yy,b-a-2,21,{t:ovN<=10?'p'+i:'',fs:10,mono:1,f:mix(i%2?3:1,28),s:i%2?'var(--s3)':'var(--s1)',sw:1})});
   S.text('on',86,332,`Formula: n = ⌊(T − L)/S⌋ + 1,  start = T − (L + (n−1)·S)  → newest hour always kept`,{mono:1,fs:11.5,c:INK2})},
  false,{title:'Right patches',eq:`n = ⌊(${T}−${len})/${len}⌋+1 = ${n},  start = ${T}−(${len}+${n-1}·${len}) = ${off}`,dims:`(B, ${T}) → (B, ${n}, ${len})`,
   q:{prompt:'With `T = 336` hours, `length = 50`, `stride = 50`, 36 hours are left over. Which end do we drop?',options:['The oldest 36 hours (0..35) so the last patch ends right at "now"','The newest 36 hours (300..335) so patch 0 starts at 0'],answer:0,why:'The newest readings carry the strongest signal for the immediate horizon, so patches always right-align to the present.'}}),

 st(`An unmasked transformer reads the ${n} patch tokens and projects directly to **all ${H} future hours at once**—avoiding compounding error from feeding single-step predictions back in.`,
  ['def denormalize'],
  S=>{const m=A(S,[-2.6,2.6],'Direct forecast (still normalised)',{y0:1,yt:[[-2,'−2'],[0,'0'],[2,'+2']],yl:'z-score'});
   S.curve('a',ln(m,ctx(z)),{c:'var(--s1)'});S.curve('f',ln(m,ex.map(e=>e[0]),T),{c:'var(--s4)',w:3.5});
   const e=m(T,0)[0];S.line('now',e,66,e,270,{dash:1});S.text('nt',e+6,78,'now → forecast',{fs:12});
   S.legend('lg',86,336,[['var(--s1)','normalised history',{line:1}],['var(--s4)','direct forecast (all 20h)',{line:1}]],{itemW:210})},
  false,{title:'Direct forecast',eq:`y_norm = Head( Flatten(Encoder(patches)) )   (all H=${H} hours at once)`,dims:`(B, ${n}, D) → (B, H=${H})`}),

 st('Multiply by the saved spread `σ` and add the saved mean `μ` to return to sensor units. For a 3-D quantile forecast `(B, H, Q)`, unsqueeze `μ` and `σ` to `(B, 1, 1)` so they broadcast cleanly.',
  ['return y * std + mean'],
  S=>{const m=A(S,[20,60],'Denormalised back to sensor units',{yt:[[20,'20'],[40,'40'],[60,'60']],yl:'reading'});
   S.curve('a',ln(m,ctx(big)),{c:'var(--s1)'});S.curve('f',ln(m,ex.map(e=>e[0]*sb+mb),T),{c:'var(--s4)',w:3.5});
   const e=m(T,40)[0];S.line('now',e,66,e,270,{dash:1});S.text('nt',e+6,78,'now',{fs:12});
   S.pill('dn',86,325,`ŷ = y · ${f(sb)} + ${f(mb)}   (3-D: mean[..., None], std[..., None])`,{f:mix(4,20),s:'var(--s4)'})},
  false,{title:'Denormalize',eq:'ŷ = y · σ + μ   (broadcast (B, H, Q) × (B, 1, 1))',dims:`(B, ${H}, Q) → (B, ${H}, Q)`}),

 st(`**Pinball loss** asks for quantile \`q = ${q}\`. Under-predicting (\`e > 0\`) has slope \`+${f(q)}\`; over-predicting (\`e < 0\`) has slope \`−${f(1-q)}\`. ${q>.5?'Under-predicting is expensive, so the model aims high.':q<.5?'Over-predicting is expensive, so the model aims low.':'Equal slopes on both sides find the median.'}`,
  ['miss = target[..., None] - pred','torch.maximum(quantiles * miss, (quantiles - 1) * miss)'],
  S=>{const m=S.axes('ax',120,66,520,206,[-2,2],[0,2],{title:`Pinball loss ρ_q(e) for q = ${q}`,xl:'error  e = target − pred',yl:'loss',xt:[[-2,'−2'],[-1,'−1'],[0,'0'],[1,'+1'],[2,'+2']],yt:[[0,'0'],[.5,'0.5'],[1,'1.0'],[1.5,'1.5'],[2,'2.0']]});
   const z0=m(0,0),z1=m(0,2);S.line('e0',z0[0],z0[1],z1[0],z1[1],{dash:1,c:'var(--line)'});S.text('e0t',z1[0],56,'e = 0',{a:'middle',mono:1,fs:11.5,c:INK2});
   S.curve('p',range(41).map(i=>{const e=-2+i/10;return m(e,pin(e))}),{w:3.5});
   const a=m(1,pin(1)),b=m(-1,pin(-1));
   S.dot('a',a[0],a[1],7,{f:'var(--s2)'});S.text('at',a[0]+14,Math.min(258,a[1]-14),`e=+1: ${f(pin(1))}`,{a:'start',b:1,fs:12.5,c:'var(--s2)'});
   S.dot('b',b[0],b[1],7,{f:'var(--s3)'});S.text('bt',b[0]-14,Math.min(258,b[1]-14),`e=−1: ${f(pin(-1))}`,{a:'end',b:1,fs:12.5,c:'var(--s3)'});
   const slL=m(-1.55,pin(-1.55)),slR=m(1.55,pin(1.55));
   S.text('sL',slL[0],Math.max(82,Math.min(206,slL[1]-30)),`slope −${f(1-q)}`,{a:'middle',mono:1,fs:12,c:'var(--s3)'});
   S.text('sR',slR[0],Math.max(82,Math.min(206,slR[1]-30)),`slope +${f(q)}`,{a:'middle',mono:1,fs:12,c:'var(--s2)'});
   S.text('op',380,334,`Optimality: E[∂ρ_q/∂ŷ] = 0  ⇒  P(Y ≤ ŷ) = q = ${q}`,{a:'middle',mono:1,fs:12,c:INK2})},
  false,{title:'Pinball loss',eq:'ρ_q(e) = max( q·e, (q−1)·e ),   e = target[..., None] − pred',dims:`(B, ${H}, 1) − (B, ${H}, Q) → scalar`}),

 st('Predict three quantiles (`0.1, 0.5, 0.9`) to get an 80% uncertainty band. Always **measure empirical coverage** on unseen future windows: distribution shift often makes bands narrower than promised.',
  ['quantiles (q,)'],
  S=>{const m=A(S,[-2.6,2.6],'Forecast with 10%–90% band',{y0:1,yt:[[-2,'−2'],[0,'0'],[2,'+2']],yl:'z-score'});
   const up=ex.map(e=>e[0]+1.28*e[1]),dn=ex.map(e=>e[0]-1.28*e[1]),hit=z.slice(T).map((v,i)=>v<=up[i]&&v>=dn[i]),hits=hit.filter(Boolean).length;
   S.curve('band',[...ln(m,up,T),...ln(m,dn,T).reverse()],{c:'var(--s4)',w:1,fill:mix(4,30)});
   S.curve('a',ln(m,ctx(z)),{c:'var(--s1)'});S.curve('f',ln(m,ex.map(e=>e[0]),T),{c:'var(--s4)',w:1.8});
   const nw=m(T,0)[0];S.line('now',nw,66,nw,270,{dash:1});S.text('nt',nw+6,78,'now',{fs:11.5,c:INK2});
   z.slice(T).forEach((v,i)=>{const e=m(T+i,v);S.dot('d'+i,e[0],e[1],5,{f:hit[i]?'var(--s3)':'var(--s8)'})});
   S.legend('lg',86,336,[[mix(4,35),'10%–90% band',{s:'var(--s4)'}],['var(--s3)',`inside (${hits}/${H})`],['var(--s8)',`outside (${H-hits}/${H})`],['var(--s4)','median',{line:1}]],{itemW:155})},
  false,{title:'Quantile band',eq:'Coverage = mean( ŷ_0.1 ≤ y ≤ ŷ_0.9 )   (target 80% on unseen test)',dims:`pred: (B, H=${H}, Q=3)`})
]}});

/* ---------- f4 ---------- */
X('f4_table',{idea:'The model reads a whole table, training rows with labels and test rows without, and fills in the missing labels in one pass. All its learning happened earlier, on millions of rows of invented tables.',
params:[{id:'flip',label:'Label of row 3',kind:'toggle',options:['yes','no'],default:'yes'}],
build({flip}){
 const tr0=[[25,1200,1],[31,1500,1],[28,5200,flip==='yes'?1:0],[52,5000,0],[47,4300,0],[60,2100,0]],te=[[29,3900],[55,4600]],n=6;
 const all=[...tr0.map(r=>r.slice(0,2)),...te];
 const mu=[0,1].map(j=>sum(tr0.map(r=>r[j]))/n),sd=[0,1].map(j=>Math.sqrt(sum(tr0.map(r=>(r[j]-mu[j])**2))/(n-1)));
 const Z=all.map(r=>r.map((v,j)=>(v-mu[j])/sd[j])),y=tr0.map(r=>r[2]);
 const w=te.map((_,t)=>soft(range(n).map(i=>-1.6*((Z[n+t][0]-Z[i][0])**2+(Z[n+t][1]-Z[i][1])**2)))),pr=w.map(a=>dot(a,y)),yes=v=>v===1?'yes':v===0?'no':'?';
 const tab=(S,x,o={})=>{const cw=o.cw??74,h=o.h??29,step=o.step??33,y0=o.y0??72;
  ['age','income','buys?'].forEach((t,j)=>S.text('h'+j,x+j*(cw+4)+cw/2,y0-20,t,{a:'middle',fs:12.5,c:INK2}));
  (o.order||range(8)).forEach((i,k)=>{const Y=y0+k*step+(k>=n?12:0);lab(S,'r'+i,x-8,Y+h/2,i<n?'row '+(i+1):'test '+(i-n+1),{fs:12});
   const v=o.z?Z[i].map(a=>f(a,2)):all[i];[0,1].forEach(j=>S.box(`c${i}_${j}`,x+j*(cw+4),Y,cw,h,{t:v[j],fs:12.5,f:o.z?heat(Z[i][j],2.2):'var(--surface2)'}));
   const L=i<n?yes(y[i]):o.p?yes(+(pr[i-n]>.5)):'?';S.box(`c${i}_2`,x+2*(cw+4),Y,cw,h,{t:L,b:1,fs:12.5,f:L==='yes'?mix(3,45):L==='no'?mix(2,40):mix(4,35),s:i>=n?TODO:undefined})})};
 const sc=(S,x,y0,k,seed,ttl)=>{const r=rng(seed),m=S.axes('ax'+k,x,y0,174,174,[-1,1],[-1,1],{title:ttl,xt:[[-1,'−1'],[0,'0'],[1,'+1']],yt:[[-1,'−1'],[0,'0'],[1,'+1']],xl:'x₁',yl:'x₂'});
  const a=[r()*6.3];range(26).forEach(i=>{const p=[r()*1.8-.9,r()*1.8-.9],v=k===0?p[0]*Math.cos(a[0])+p[1]*Math.sin(a[0]):k===1?p[0]**2+p[1]**2-.52:(p[0]>-.1)!==(p[1]>.15)?1:-1;const e=m(p[0],p[1]);S.dot(`d${k}_${i}`,e[0],e[1],5.5,{f:v>0?'var(--s3)':'var(--s2)'})})};
 const yesTerms=range(n).filter(i=>y[i]===1).map(i=>f(w[0][i],2)).join(' + ');
 return[
 st('Six customers with a known answer and two without. Instead of fitting a model to these six rows, hand the **whole table** to a pretrained transformer—one row per token—to read the posterior predictive in one pass.',
  ['class TableModel'],
  S=>{tab(S,156);
   S.box('b1',434,76,260,184,{t:'Training context D_train\n6 labelled rows\n(age, income, label)',f:mix(1,14),s:'var(--s1)',fs:13});
   S.box('b2',434,274,260,72,{t:'Query rows x_test\n2 unlabelled rows ("?")',f:mix(4,18),s:TODO,fs:13})},
  false,{title:'Whole table',eq:'p(y_test | x_test, D_train)  ≈  TableModel(x, y, n_train)',dims:'x: (B, R=8, F=2),  n_train=6'}),

 st('Ages run to 60, incomes to 5,200. Standardise every column with the mean and unbiased std (`+ 1e-6`) of the **training rows only**, then clamp to `[−5, +5]`. Test rows must never touch these statistics.',
  ['mean = x[:, :n_train].mean(','std = x[:, :n_train].std('],
  S=>{tab(S,106,{z:1});S.box('use',100,66,242,206,{f:'none',s:ACT,sw:2});
   S.box('c1',386,78,334,78,{t:`Column 0: age  (rows 1–6 only)\nμ = ${f(mu[0],1)},   σ = ${f(sd[0],1)}  (unbiased)`,f:mix(1,16),s:'var(--s1)',fs:13});
   S.box('c2',386,174,334,78,{t:`Column 1: income  (rows 1–6 only)\nμ = ${f(mu[1],0)},   σ = ${f(sd[1],0)}  (unbiased)`,f:mix(1,16),s:'var(--s1)',fs:13});
   S.text('un',386,282,'Applied to all 8 rows, then clamped to [−5, +5].',{fs:12.5,c:INK2})},
  false,{title:'Train-only stats',eq:'z = clip( (x − μ_train) / (σ_train + 1e−6),  −5,  +5 )',dims:'μ, σ: (B, 1, 2) from x[:, :6]'}),

 st('Each row token sums two pieces: **`Linear(z_i)`** (its scaled features) plus **`Embed(known_i)`** (its label embedding). Test rows receive the extra `"?"` class id (`self.classes`) so true test labels never enter.',
  ['known[:, n_train:] = self.classes','self.label(known)'],
  S=>{tab(S,64,{z:1,cw:54,h:26,step:31,y0:74});
   S.text('t1',278,54,'Linear(z_i)',{fs:12,c:INK2});S.text('t2',392,54,'Embed(known_i)',{fs:12,c:INK2});S.text('t3',528,54,'Token h_i (D=4)',{fs:12,c:INK2});
   range(8).forEach(i=>{const Y=74+i*31+(i>=n?12:0);
    S.line('a'+i,239,Y+13,268,Y+13,{arr:1});
    S.box('lin'+i,272,Y,86,26,{t:'W·z'+(i+1),mono:1,fs:11.5,f:mix(1,22),s:'var(--s1)',sw:1});
    S.text('pl'+i,370,Y+13,'+',{a:'middle',b:1,fs:14});
    const L=i<n?yes(y[i]):'?';
    S.box('em'+i,382,Y,108,26,{t:`E("${L}")`,mono:1,fs:11.5,f:L==='yes'?mix(3,35):L==='no'?mix(2,32):mix(4,35),s:i>=n?TODO:undefined,sw:1.5});
    S.text('eq'+i,502,Y+13,'=',{a:'middle',b:1,fs:14});
    range(4).forEach(j=>S.box(`v${i}_${j}`,516+j*31,Y,28,26,{f:mix(i<n?(y[i]?3:2):4,16+((i*7+j*5)%4)*11)}))})},
  false,{title:'Row tokens',eq:'h_i = Linear(z_i) + Embed(known_i),   known[:, n_train:] = classes',dims:'(B, 8, 2) + (B, 8) → (B, 8, D)'}),

 st('The **2×2 block mask** (`True = attend`): every row reads all training columns, and each test row also reads itself—never another test row. Predictions stay strictly identical whether serving 1 query or 1,000.',
  ['mask[:, :n_train] = True','return mask | torch.eye'],
  S=>{const nm=[...range(n).map(i=>'r'+(i+1)),'t1','t2'];
   S.mat('M',144,96,range(8).map(i=>range(8).map(j=>+(j<n||i===j))),{cw:52,ch:27,g:3,t:v=>v?'✓':'',f:(v,i,j)=>v?mix(i<n?1:(j<n?3:4),42):'var(--surface2)',rl:nm,cl:nm,rt:'Query ↓',ct:'Key (reads from →)',shape:'(8, 8) bool  (True = attend)'});
   S.legend('lg',604,132,[[mix(1,42),'train → train'],[mix(3,42),'test → train'],[mix(4,42),'test → self'],['var(--surface2)','blocked (0)',{s:'var(--line)'}]],{dir:'v',stepY:26})},
  false,{title:'Block mask',eq:'M = [ 1_(n_tr×n_tr)  0 ;  1_(n_te×n_tr)  I_(n_te×n_te) ]',dims:'mask: (8, 8) bool',
   q:{prompt:'Why block test rows from attending to each other?',options:['So a row’s prediction does not change with batch size or which other queries sit beside it','Because test rows have fewer features than training rows'],answer:0,why:'Blocking test-to-test attention makes inference strictly independent per query row.'}}),

 st(`Test 1 attends over the training rows and weights their labels. Here the weighted vote for “yes” is **${f(100*pr[0],0)}%** (\`Σ w_i · y_i\`). Flip row 3’s label above and watch the probability move in one forward pass.`,
  ['h = self.encoder(h, table_mask('],
  S=>{tab(S,84,{z:1,p:1,cw:64,h:28,step:32,y0:72});
   S.text('wt',336,52,'Attention weight w_i for test 1',{b:1,fs:13});
   w[0].forEach((v,i)=>{const Y=72+i*32;S.box('w'+i,336,Y+3,Math.max(2,v*230),22,{f:y[i]?'var(--s3)':'var(--s2)',r:2});S.text('wv'+i,344+Math.max(2,v*230),Y+14,`${f(v,2)}  (y=${y[i]})`,{fs:12,mono:1})});
   S.legend('lg',336,278,[['var(--s3)','yes (y = 1)'],['var(--s2)','no (y = 0)']],{itemW:130});
   S.box('sm',336,298,386,54,{t:`P(yes | test 1) = Σ w_i · y_i\n= ${yesTerms} = ${f(pr[0],2)} (${f(100*pr[0],0)}%)`,mono:1,fs:12.5,f:mix(pr[0]>.5?3:2,16),s:pr[0]>.5?GOOD:'var(--s2)'})},
  false,{title:'In-context vote',eq:`P(yes | test 1) = Σ w_i · y_i = ${f(pr[0],2)}`,dims:'h_enc: (B, 8, D) → test: (B, 2, D)'}),

 st('Shuffle the training rows and nothing changes: there are **no positional encodings**, so row permutation invariance is built into the architecture.',
  ['return self.head(h[:, n_train:])'],
  S=>{tab(S,110,{z:1,p:1,order:[4,2,0,5,3,1,6,7]});
   S.box('iv',404,96,306,154,{t:`Shuffled training order:\n[row 5, row 3, row 1, row 6, row 4, row 2]\n\nTest 1: ${f(100*pr[0],0)}% yes  (unchanged)\nTest 2: ${f(100*pr[1],0)}% yes  (unchanged)`,f:mix(3,16),s:GOOD,fs:13})},
  false,{title:'Order invariant',eq:'TableModel(π(D_train), x_test) == TableModel(D_train, x_test)',dims:'logits: (B, 2, 2)  [row-order invariant]'}),

 st('Where does it learn this? Offline pretraining on millions of **invented** tables drawn from random synthetic rules—lines, circles, tree splits. Each table is seen once and discarded; a real table at test time is just one more draw.',
  ['class TableModel'],
  S=>{['a line','a circle','two splits'].forEach((t,k)=>sc(S,64+k*232,78,k,40+k,t));
   S.legend('lg',230,336,[['var(--s3)','class yes (y = 1)'],['var(--s2)','class no (y = 0)']],{itemW:165})},
  false,{title:'Synthetic prior',eq:'min_θ E_{(D_tr, x_te, y_te) ~ Prior}[ −log p_θ(y_te | x_te, D_tr) ]',dims:'pretraining on synthetic tasks'}),

 st('Fitting a new table costs one forward pass (milliseconds) rather than gradient descent. The trade-offs follow directly: fixed column layout, `O(R²)` row attention, and strongest accuracy on rules resembling the synthetic prior.',
  ['return self.head(h[:, n_train:])'],
  S=>{[['Fit a model','per table','seconds to hours'],['Read the table (PFN)','one forward pass','milliseconds']].forEach(([a,mid,c],i)=>{
    S.box('a'+i,76,84+i*104,210,58,{t:a,f:mix(i?1:2,36),s:i?'var(--s1)':'var(--s2)',b:1});
    S.line('l'+i,294,113+i*104,434,113+i*104,{arr:1});S.text('m'+i,364,97+i*104,mid,{a:'middle',fs:12,c:INK2});
    S.box('b'+i,444,84+i*104,230,58,{t:c,fs:14,b:1,f:i?mix(3,22):'var(--surface2)',s:i?GOOD:'var(--line)'})});
   S.text('tr',380,316,'Limits: fixed feature count · O(R²) attention over rows · prior mismatch on exotic rules',{a:'middle',fs:12.5,c:INK2})},
  false,{title:'One forward pass',eq:'logits = Head( Encoder(h, M)[:, n_train:] )   (no gradient steps!)',dims:'inference: O(R²·D), ~ms'})
]}});

/* ---------- f5 ---------- */
X('f5_points',{idea:'A laser scanner returns a list of points in space, in no particular order. The model must give the same answer for every order of that list.',
params:[{id:'k',label:'Points per group',kind:'toggle',options:[4,8,14],default:8},{id:'ordMode',label:'Point order',kind:'toggle',options:['order A','order B'],default:'order A'}],
build({k,ordMode}){
 const r=rng(21),N=72,raw=range(N).map(i=>{const t=r()*6.283,u=r();return i<N*.62?[Math.sqrt(u)*Math.cos(t)*.75,Math.sqrt(u)*Math.sin(t)*.75,1.5*(1-Math.sqrt(u))-.55]:[Math.sqrt(u)*Math.cos(t)*.75,Math.sqrt(u)*Math.sin(t)*.75,-.55]});
 const mv=raw.map(p=>[p[0]*1.32+.62,p[1]*1.32-.18,p[2]*1.32+.34]);
 const mean=[0,1,2].map(j=>sum(mv.map(p=>p[j]))/N),cen=mv.map(p=>p.map((v,j)=>v-mean[j])),R=Math.max(...cen.map(p=>Math.hypot(...p))),P=cen.map(p=>p.map(v=>v/R));
 const d2=(a,b)=>sum(a.map((v,j)=>(v-b[j])**2));
 const pick=[0];while(pick.length<8){let b=0,bd=-1;P.forEach((p,i)=>{const d=Math.min(...pick.map(q=>d2(p,P[q])));if(d>bd){bd=d;b=i}});pick.push(b)}
 const near=c=>range(N).sort((a,b)=>d2(P[a],P[c])-d2(P[b],P[c])).slice(0,k),G=pick.map(near),own=i=>G.findIndex(g=>g.includes(i));
 const tip=([x,y,z])=>{const a=1.25;return[x*Math.cos(a)+z*Math.sin(a),y,-x*Math.sin(a)+z*Math.cos(a)]};
 const pr=(p,cx=200,cy=232,s=114)=>[cx+(p[0]*.95-p[1]*.45)*s,cy-(p[2]*.95+p[0]*.12+p[1]*.28)*s];
 const cloud=(S,A,fn=()=>({}),cx,cy,s)=>A.forEach((p,i)=>{const e=pr(p,cx,cy,s),o=fn(i);S.dot('p'+i,e[0],e[1],o.r||5,{f:o.f||'var(--s1)',o:o.o??1,s:o.s||'var(--surface)'})});
 const originMark=(S,cx=200,cy=232)=>{S.line('ox',cx-12,cy,cx+12,cy,{c:INK2,w:1,dash:1});S.line('oy',cx,cy-12,cx,cy+12,{c:INK2,w:1,dash:1});S.dot('oo',cx,cy,4,{f:TODO});S.text('ol',cx+10,cy+14,'(0,0,0)',{mono:1,fs:11,c:INK2})};
 const rel=G.map((g,c)=>g.map(i=>P[i].map((v,j)=>v-P[pick[c]][j]))),rr=rng(5),WW=rand(rr,3,5,2.4),ft=mm(rel[0],WW),mx=range(5).map(j=>Math.max(...ft.map(a=>a[j])));
 const shufOrd=range(k).sort((a,b)=>((a*7+3)%k)-((b*7+3)%k)||a-b),dispOrd=ordMode==='order A'?range(k):shufOrd;
 const list=(S,A,o)=>{S.text('lt',490,38,'Point list (xyz)',{b:1,fs:13});
  ['x','y','z'].forEach((ax,j)=>S.text('hx'+j,524+j*68,58,ax,{a:'middle',mono:1,fs:12,c:INK2}));
  range(7).forEach(i=>{const p=A[o[i]];S.box('l'+o[i],490,72+i*34,210,30,{t:p.map(v=>f(v,2)).join('   '),mono:1,fs:12.5,f:mix(o[i]%7+1,30)})});
  S.text('lm',490,322,`… and ${N-7} more points`,{fs:12,c:INK2})};
 const col=i=>i<7?{f:`var(--s${i%7+1})`,r:7.5}:{o:.45};
 const fpsSteps=[[1,'Attention over all points is expensive, and one point says little. Pick **C = 8 centres** with farthest point sampling (FPS). Start at index 0; every point’s colour shows its distance to the nearest chosen centre.'],
  [2,'**FPS round 1:** pick `argmax(dist)`—the red farthest point—and update every point’s `dist[i]` against **only** this newest centre (`O(N)` per round).'],
  [3,'**FPS round 2:** the distance field cools near the first two picks, pushing the next pick out to the uncovered side of the cone.'],
  [8,'After 8 picks, the centres cover the whole surface evenly. Random sampling would crowd wherever the scanner happened to be densest.']];
 return[
 st(`A cone, scanned as ${N} points in raw scanner coordinates (off-centre and scaled). There is no grid and no reading order—just an unordered set.`,
  ['(b, n, 3)'],
  S=>{originMark(S);cloud(S,mv,col);list(S,mv,range(N))},
  false,{title:'Raw cloud',eq:'P_raw = { p₀, …, p_{N−1} } ⊂ ℝ³   (unordered set)',dims:`xyz: (B, N=${N}, 3)`}),

 st('The exact same cone saved in a different file order. Not one point moved in 3-D space, yet a model that reads rows sequentially would see a completely new input.',
  ['def pool(features)'],
  S=>{originMark(S);cloud(S,mv,col);list(S,mv,[3,6,1,5,0,4,2,...range(N).slice(7)])},
  false,{title:'Shuffled file',eq:'f(π(P)) == f(P)   for every permutation π',dims:`xyz: (B, N=${N}, 3)  [permuted]`}),

 st('**Center and isotropically scale:** subtract the cloud mean so the centroid lands on `(0, 0, 0)`, then divide all three axes by **one** shared radius `R` so proportions survive.',
  ['xyz = xyz - xyz.mean(dim=1','return xyz / radius'],
  S=>{const e=pr([0,0,0]);S.box('c',e[0]-114,e[1]-114,228,228,{r:114,f:'none',s:'var(--line)',dash:1});
   originMark(S);cloud(S,P);
   S.box('st',386,96,330,136,{t:`Isotropic normalisation:\ncentroid − (${f(mean[0],2)}, ${f(mean[1],2)}, ${f(mean[2],2)}) → (0,0,0)\nshared radius R = ${f(R,2)}\nmax ‖p̂_i‖₂ = 1.00  (unit sphere)`,mono:1,fs:12.5,f:mix(1,14),s:'var(--s1)'})},
  false,{title:'Center & scale',eq:'p̂_i = (p_i − mean(p)) / max( max_j ‖p_j − mean(p)‖₂, 1e−6 )',dims:`(B, ${N}, 3) → unit sphere`,
   q:{prompt:'Why divide `x`, `y`, and `z` by ONE shared radius `R` instead of normalising each axis independently?',options:['Per-axis scaling distorts aspect ratios (a tall cylinder and a flat disc look identical)','PyTorch cannot compute max along one axis at a time'],answer:0,why:'Isotropic scaling removes translation and global size while preserving the 3-D shape proportions.'}}),

 ...fpsSteps.map(([m,t])=>st(t,m===1?['chosen = torch.zeros(b, k']:['dist = torch.minimum(dist','last = dist.argmax(dim=1)'],
  S=>{const chosen=pick.slice(0,m),dCur=P.map(p=>Math.min(...chosen.map(c=>d2(p,P[c])))),maxD=Math.max(...dCur,1e-6),nxt=m<8?pick[m]:-1;
   cloud(S,P,i=>{if(chosen.includes(i))return{f:'var(--s1)',r:9};if(i===nxt)return{f:'var(--s8)',r:8.5};
    const u=Math.sqrt(dCur[i]/maxD);return{f:u<.25?mix(1,16):mix(8,18+u*68),r:5}});
   if(nxt>=0){const en=pr(P[nxt]);S.box('nr',en[0]-13,en[1]-13,26,26,{r:13,f:'none',s:BAD,dash:1,sw:1.8})}
   if(m>1&&m<8){range(m-1).forEach(i=>{const a=pr(P[pick[i]]),b=pr(P[pick[i+1]]);S.line('j'+i,a[0],a[1],b[0],b[1],{c:'var(--s1)',arr:1,w:2})})}
   S.text('t',408,78,`FPS: ${m} of 8 centre${m>1?'s':''}`,{b:1});
   S.pill('md',408,104,`max dist² = ${f(maxD,2)}`,{f:mix(8,16),s:BAD});
   S.legend('lg',408,154,[['var(--s1)','chosen centre'],...(nxt>=0?[['var(--s8)','next argmax (farthest)']]:[]),[mix(8,76),'far (large dist[i])'],[mix(1,22),'close (small dist[i])']],{dir:'v',stepY:26})},
  false,{title:`FPS (${m}/8)`,eq:'dist = min(dist, ‖xyz − last‖₂²);   last = argmax(dist)',dims:`chosen: (B, k=8),  step ${m}/8`})),

 st(`Give each centre its **${k} nearest points** via \`torch.cdist(centers, xyz).topk(k, largest=False)\`. These overlapping local neighbourhoods are the “patches” of a 3-D point cloud.`,
  ['idx = torch.cdist(centers, xyz).topk(k'],
  S=>{cloud(S,P,i=>own(i)<0?{o:.22}:{f:`var(--s${own(i)+1})`,r:pick.includes(i)?8.5:5.5},220,205,132);
   G.forEach((g,c)=>g.forEach((i,j)=>{if(i!==pick[c]){const a=pr(P[pick[c]],220,205,132),b=pr(P[i],220,205,132);S.line(`g${c}_${j}`,a[0],a[1],b[0],b[1],{c:`var(--s${c+1})`,w:1,o:.5})}}));
   S.box('gc',448,118,266,124,{t:`Local k-NN grouping:\nC = 8 centres\nk = ${k} nearest points / group\n(groups may overlap)`,f:'var(--surface2)',s:'var(--line)',fs:13})},
  false,{title:'k-NN groups',eq:`idx = topk_smallest( cdist(centers, xyz),  k=${k} )`,dims:`(B, 8, 3) & (B, ${N}, 3) → idx (B, 8, ${k})`}),

 st('Subtract each centre from its group so every patch sits around its own local origin **`(0, 0, 0)`**. A flat patch now looks identical anywhere on the cone; the centre coordinates are added separately as token positions.',
  ['return xyz[rows, idx] - centers[:, :, None]'],
  S=>{G.forEach((g,c)=>{const cx=108+(c%4)*180,cy=104+(c>>2)*168;
    S.line('hx'+c,cx-42,cy,cx+42,cy,{c:'var(--line)',w:1,dash:1});S.line('hy'+c,cx,cy-42,cx,cy+42,{c:'var(--line)',w:1,dash:1});
    S.text('gt'+c,cx,cy+66,'group '+(c+1),{a:'middle',fs:12,c:INK2});
    if(c===0)S.text('go',cx+10,cy-46,'(0,0,0)',{mono:1,fs:10.5,c:INK2});
    g.forEach((i,j)=>{const e=pr(rel[c][j],cx,cy,110);S.dot(`q${c}_${j}`,e[0],e[1],i===pick[c]?7.5:5.5,{f:`var(--s${c+1})`})})})},
  false,{title:'Local coords',eq:'g_{c,m} = xyz[idx[c, m]] − centers[c]    (centre at (0,0,0))',dims:`groups: (B, C=8, k=${k}, 3)`}),

 st(`A point MLP maps each local point to 5 features, then **elementwise max-pool** (\`amax(dim=2)\`) keeps the column maxima. Toggle **Point order** above: the rows permute, while the pooled token stays **100% identical**.`,
  ['return features.amax(dim=2)'],
  S=>{const ch=k===14?17:k===8?26:36,g=k===14?2:3,fs=k===14?10.5:12,y0=76;
   S.text('t',116,34,`Group 1 features (${ordMode})`,{b:1,fs:13});
   ['d0','d1','d2','d3','d4'].forEach((d,j)=>S.text('hd'+j,116+j*59+28,60,d,{a:'middle',mono:1,fs:11.5,c:INK2}));
   dispOrd.forEach((orig,rowIdx)=>{const yy=y0+rowIdx*(ch+g);
    lab(S,'rl'+orig,108,yy+ch/2,'p'+orig,{mono:1,fs:k===14?10.5:11.5});
    ft[orig].forEach((v,j)=>S.box(`F_${orig}_${j}`,116+j*59,yy,56,ch,{t:f(v),fs,f:heat(v,2,1),s:v===mx[j]?TODO:undefined,sw:v===mx[j]?2:0}))});
   S.line('a',422,174,492,174,{arr:1});S.text('al',457,156,'amax(dim=2)',{a:'middle',mono:1,fs:11.5,c:INK2});
   S.text('t2',512,34,'Pooled token (invariant)',{b:1,fs:13});
   mx.forEach((v,j)=>{S.box('m'+j,512,84+j*42,74,34,{t:f(v),fs:13,f:heat(v,2,3),s:GOOD,sw:1.5});S.text('md'+j,596,101+j*42,'d'+j,{mono:1,fs:12,c:INK2})})},
  false,{title:'Max pool',eq:'token_c = amax_{m=0..k−1} φ(g_{c,m})   (symmetric → order invariant)',dims:`(B, 8, k=${k}, 5) → (B, 8, 5)`}),

 st('Tokens pass through an unmasked transformer and mean-pool to classes. Order invariance is built in—but **3-D rotation is not**: tipping an upright cone changes all coordinates, unless you augment with tumbled copies during training.',
  ['def center_and_scale'],
  S=>{cloud(S,P,()=>({}),190,192,122);S.text('t',190,342,'seen in training (upright)',{a:'middle',fs:13,b:1});
   P.forEach((p,i)=>{const e=pr(tip(p),540,188,122);S.dot('u'+i,e[0],e[1],5,{f:'var(--s2)'})});
   S.text('t2',540,342,'same cone, tipped over (new coordinates!)',{a:'middle',fs:13,b:1,c:'var(--s2)'})},
  false,{title:'Rotation gap',eq:'Built-in: permutation invariance;   Data-augmented: 3D SO(3) rotation',dims:'(B, 8, D) → (B, 8 classes)'})
]}});

/* ---------- f6 ---------- */
X('f6_weather',{idea:'Learned weather models look at the state of the whole globe and predict it six hours later, again and again. The data is a flat grid, but the planet is not flat.',
params:[{id:'e',label:'Model speed',kind:'toggle',options:['at the right speed','5% too slow','15% too slow'],default:'5% too slow'},{id:'pad',label:'Padding p',kind:'toggle',options:[1,2],default:2}],
build({e,pad}){
 const H=8,Wd=16,lat=i=>-90+(i+.5)*180/H,cos=range(H).map(i=>Math.cos(lat(i)*Math.PI/180)),wt=cos.map(c=>c/(sum(cos)/H));
 const k=e.startsWith('at')?1:e.startsWith('5')?.95:.85;
 const gauss=(j,c)=>{let d=Math.abs(j-c)%Wd;d=Math.min(d,Wd-d);return Math.exp(-d*d/5)};
 const field=sh=>range(H).map(i=>range(Wd).map(j=>1.5*gauss(j,13+sh)*Math.exp(-((i-5)**2)/2.6)-1.3*gauss(j,5+sh)*Math.exp(-((i-2)**2)/2.6)+.5*gauss(j,9+sh)*Math.exp(-((i-7)**2)/2))),F=field(0);
 const map=(S,A,o={})=>{const cw=o.cw??33,ch=o.ch??28,x0=o.x0??102,y0=o.y0??64;
  A.forEach((r,i)=>r.forEach((v,j)=>S.box(`m${i}_${j}`,x0+j*cw,y0+i*ch,cw-1,ch-1,{f:heat(-v,1.5,1),r:1,o:o.o?o.o(i,j):1,s:o.s?.(i,j),sw:o.s?.(i,j)?2:0})));
  if(o.l!==0)range(H).forEach(i=>{if(i%2===0||o.all)lab(S,'la'+i,x0-8,y0+i*ch+ch/2,`${f(Math.abs(lat(H-1-i)),0)}°${lat(H-1-i)>0?'N':'S'}`,{fs:11.5})})};
 const er=t=>{const a=field(t).flat(),b=field(t*k).flat(),w=range(H).flatMap(i=>range(Wd).map(()=>wt[i]));return Math.sqrt(sum(a.map((v,i)=>w[i]*(v-b[i])**2))/a.length)};
 const E=range(13).map(er),per=range(13).map(t=>{const a=field(t).flat(),b=F.flat();return Math.sqrt(sum(a.map((v,i)=>wt[Math.floor(i/Wd)]*(v-b[i])**2))/a.length)});
 const yMax=Math.ceil(Math.max(...per,...E,.4)*1.15*4)/4;
 return[
 st('One atmospheric snapshot on a flat latitude × longitude grid (8 × 16 here; orange = warm, blue = cold). Real models stack dozens of variables—wind, pressure, humidity—across altitude levels.',
  ['(b, c, lat, lon)'],
  S=>{S.text('t',92,38,'Temperature anomaly on lat × lon grid',{b:1});map(S,F,{x0:92});
   [[0,'0°'],[.25,'90°'],[.5,'180°'],[.75,'270°'],[1,'360°']].forEach(([u,lb],i)=>{const xx=92+u*16*33;S.line('lx'+i,xx,288,xx,294,{c:'var(--line)'});S.text('lt'+i,xx,306,lb,{a:'middle',fs:11.5,c:INK2})});
   S.text('ll',92+8*33,328,'longitude',{a:'middle',fs:12,c:INK2});
   range(11).forEach(i=>{const v=1.5-i*.3;S.box('cb'+i,642,64+i*20,20,19,{f:heat(-v,1.5,1),r:1})});
   S.text('cbh',668,72,'+1.5° warm',{fs:11.5,c:INK2});S.text('cbm',668,174,'0°',{fs:11.5,c:INK2});S.text('cbl',668,276,'−1.5° cold',{fs:11.5,c:INK2})},
  false,{title:'Global grid',eq:'s_t ∈ ℝ^(B × C × H_lat × W_lon)',dims:'(B, C, 8, 16)'}),

 st(`On the flat array every cell looks equal, but on the sphere meridians converge at the poles. A cell in the top row covers only **${f(100*cos[0]/cos[H/2],0)}%** of the area of an equatorial cell.`,
  ['w = torch.cos(lat)'],
  S=>{S.text('t',102,38,'True physical width of each cell (∝ cos φ)',{b:1});
   F.forEach((r,i)=>r.forEach((v,j)=>{const w=33*cos[i],m=102+Wd*33/2;S.box(`m${i}_${j}`,m+(j-Wd/2)*w,64+i*28,Math.max(1,w-1),27,{f:heat(-v,1.5,1),r:1})}));
   range(H).forEach(i=>{if(i%2===0)lab(S,'la'+i,94,64+i*28+14,`${f(Math.abs(lat(H-1-i)),0)}°${lat(H-1-i)>0?'N':'S'}`,{fs:11.5})});
   S.text('an1',644,78,`pole: ${f(100*cos[0]/cos[H/2],0)}%`,{fs:12,c:INK2});S.text('an2',644,176,'equator: 100%',{fs:12,b:1})},
  false,{title:'Real cell area',eq:'φ_i = ((i + 0.5) / H) · π − π/2,   area_i ∝ cos(φ_i)',dims:'φ ∈ (−π/2, +π/2) rad'}),

 st('Weight each row’s squared error by `w_i = cos(φ_i) / mean(cos φ)`. Scaling `w` to **mean 1.0** makes `((pred − target)² · w[:, None]).mean()` equal the exact area-weighted MSE.',
  ['return w / w.mean()','((pred - target).pow(2) * w[:, None]).mean()'],
  S=>{S.text('t',104,36,'Latitude area weights  w_i  (mean = 1.0)',{b:1});
   wt.forEach((v,i)=>{lab(S,'la'+i,96,64+i*28+14,`${f(Math.abs(lat(H-1-i)),0)}°${lat(H-1-i)>0?'N':'S'}`,{fs:11.5});
    S.box('w'+i,104,64+i*28,v*330,25,{f:'var(--s1)',r:2});S.text('wv'+i,104+v*330+8,64+i*28+13,f(v,2),{mono:1,fs:12})});
   const m1=104+330;S.line('mn',m1,54,m1,296,{c:TODO,w:2,dash:1});S.text('mnt',m1,44,'mean = 1.0',{a:'middle',b:1,fs:12,c:TODO});
   S.line('ax',104,296,650,296,{c:'var(--line)'});
   [0,.5,1,1.5].forEach((v,i)=>{const xx=104+v*330;S.line('tk'+i,xx,296,xx,301,{c:'var(--line)'});S.text('tl'+i,xx,313,f(v,1),{a:'middle',fs:11.5,c:INK2})})},
  false,{title:'Area weights',eq:'w_i = cos(φ_i) / mean(cos φ);   MSE_area = mean( (ŷ − y)² · w[:, None] )',dims:'w: (8,),  mean(w) = 1.00'}),

 st(`The date line is not a wall: east meets west periodically. Copy the rightmost \`p = ${pad}\` columns onto the left border and the leftmost \`p = ${pad}\` onto the right border.`,
  ['torch.cat([x[..., -p:], x, x[..., :p]], dim=-1)'],
  S=>{const cw=28,ch=25,x0=156,y0=76;S.text('t',94,18,`Periodic east–west wrap (p = ${pad})`,{b:1});
   map(S,F,{cw,ch,x0,y0,l:0});
   range(H).forEach(i=>range(pad).forEach(k=>{
    S.box(`L${i}_${k}`,x0-(pad-k)*cw-6,y0+i*ch,cw-1,ch-1,{f:heat(-F[i][Wd-pad+k],1.5,1),r:1,s:TODO,sw:1.5});
    S.box(`R${i}_${k}`,x0+Wd*cw+6+k*cw,y0+i*ch,cw-1,ch-1,{f:heat(-F[i][k],1.5,1),r:1,s:TODO,sw:1.5})}));
   const lx=x0-(pad*.5)*cw-6,rx=x0+Wd*cw+6+(pad*.5)*cw;
   S.curve('wa1',[[x0+(Wd-pad*.5)*cw,y0-4],[x0+(Wd-pad*.5)*cw,48],[lx,48],[lx,y0-6]],{c:TODO,w:2,dash:1});
   S.line('wh1',lx,y0-10,lx,y0-3,{arr:1,c:TODO,w:2});
   S.text('wt1',380,40,`copy cols ${Wd-pad}..${Wd-1} → left pad`,{a:'middle',mono:1,fs:11.5,c:TODO});
   S.curve('wa2',[[x0+(pad*.5)*cw,y0+H*ch+4],[x0+(pad*.5)*cw,306],[rx,306],[rx,y0+H*ch+6]],{c:'var(--s3)',w:2,dash:1});
   S.line('wh2',rx,y0+H*ch+10,rx,y0+H*ch+3,{arr:1,c:'var(--s3)',w:2});
   S.text('wt2',380,322,`copy cols 0..${pad-1} → right pad`,{a:'middle',mono:1,fs:11.5,c:'var(--s3)'})},
  false,{title:'East-west wrap',eq:`cat([x[..., −${pad}:], x, x[..., :${pad}]], dim=−1)`,dims:`(B, C, 8, 16) → (B, C, 8, ${16+2*pad})`}),

 st(`Across a pole you come down **half a turn away** (\`.roll(8)\`) and in **reverse row order** (\`.flip(2)\`): stepping 2 rows past \`r0\` visits \`r0\` then \`r1\`. Pad poles **first**, then east–west so the four \`${pad}×${pad}\` corners wrap too.`,
  ['top = x[:, :, :p].flip(2).roll(half','bottom = x[:, :, -p:].flip(2).roll(half'],
  S=>{const cw=25,ch=19,mx=176,my=56+pad*ch+5,gap=5,half=Wd/2;
   S.text('t',120,22,`Spherical pad (p = ${pad}): poles first (.flip + .roll), then east–west`,{b:1,fs:13.5});
   const topRows=range(pad).map(k=>F[pad-1-k].map((_,j)=>F[pad-1-k][(j+half)%Wd]));
   const botRows=range(pad).map(k=>F[H-1-k].map((_,j)=>F[H-1-k][(j+half)%Wd]));
   map(S,F,{cw,ch,x0:mx,y0:my,l:0,s:(i,j)=>i===0&&j===10?TODO:(pad===2&&i===1&&j===10?'var(--s3)':undefined)});
   [0,1,6,7].forEach(i=>lab(S,'mr'+i,mx-pad*cw-gap-6,my+i*ch+ch/2,'r'+i,{mono:1,fs:10.5}));
   range(pad).forEach(k=>{const ty=my-(pad-k)*ch-gap,by=my+H*ch+gap+k*ch;
    lab(S,'tr'+k,mx-pad*cw-gap-6,ty+ch/2,`r${pad-1-k}+8`,{mono:1,fs:10.5,c:pad-1-k===0?TODO:'var(--s3)'});
    lab(S,'br'+k,mx-pad*cw-gap-6,by+ch/2,`r${H-1-k}+8`,{mono:1,fs:10.5,c:INK2});
    range(Wd).forEach(j=>{
     const hiT=(pad-1-k===0&&j===2)?TODO:(pad===2&&pad-1-k===1&&j===2?'var(--s3)':undefined);
     S.box(`T${k}_${j}`,mx+j*cw,ty,cw-1,ch-1,{f:heat(-topRows[k][j],1.5,1),r:1,s:hiT||'var(--line)',sw:hiT?2:.8});
     S.box(`B${k}_${j}`,mx+j*cw,by,cw-1,ch-1,{f:heat(-botRows[k][j],1.5,1),r:1,s:'var(--line)',sw:.8})});
    range(pad).forEach(c=>{
     const lx=mx-(pad-c)*cw-gap,rx=mx+Wd*cw+gap+c*cw;
     S.box(`CTL${k}_${c}`,lx,ty,cw-1,ch-1,{f:heat(-topRows[k][Wd-pad+c],1.5,1),r:1,s:'var(--s5)',dash:1,sw:1.5});
     S.box(`CTR${k}_${c}`,rx,ty,cw-1,ch-1,{f:heat(-topRows[k][c],1.5,1),r:1,s:'var(--s5)',dash:1,sw:1.5});
     S.box(`CBL${k}_${c}`,lx,by,cw-1,ch-1,{f:heat(-botRows[k][Wd-pad+c],1.5,1),r:1,s:'var(--s5)',dash:1,sw:1.5});
     S.box(`CBR${k}_${c}`,rx,by,cw-1,ch-1,{f:heat(-botRows[k][c],1.5,1),r:1,s:'var(--s5)',dash:1,sw:1.5})})});
   range(H).forEach(i=>range(pad).forEach(c=>{
    S.box(`EL${i}_${c}`,mx-(pad-c)*cw-gap,my+i*ch,cw-1,ch-1,{f:heat(-F[i][Wd-pad+c],1.5,1),r:1,s:'var(--line)',sw:.8});
    S.box(`ER${i}_${c}`,mx+Wd*cw+gap+c*cw,my+i*ch,cw-1,ch-1,{f:heat(-F[i][c],1.5,1),r:1,s:'var(--line)',sw:.8})}));
   S.line('p0a',mx+10.5*cw,my+3,mx+2.5*cw,my-gap-ch/2,{arr:1,c:TODO,w:2});
   if(pad===2)S.line('p1a',mx+10.5*cw,my+ch+3,mx+2.5*cw,my-gap-1.5*ch,{arr:1,c:'var(--s3)',w:2});
   S.legend('lg',52,340,[[TODO,'r0, c10 → inner c2'],...(pad===2?[['var(--s3)','r1, c10 → outer c2']]:[]),['var(--s5)','corners: wrap AFTER poles',{dash:1}]],{itemW:216})},
  false,{title:'Polar wrap',eq:`top = x[:, :, :${pad}].flip(2).roll(8, −1);   then east–west pad`,dims:`(B, C, 8, 16) → (B, C, ${8+2*pad}, ${16+2*pad})`,
   q:{prompt:'With padding `p = 2`, which original row sits at index `0` (the outermost padded row above the North Pole)?',options:['Row 1 shifted by half a turn (reversed order via `.flip(2)`)','Row 0 shifted by half a turn (same order as inside the map)'],answer:0,why:'Stepping 1 row past row 0 lands on row 0 across the pole (index 1); stepping 2 rows past lands on row 1 (index 0).'}}),

 st('The network predicts the **6-hour change** `f_θ(s_t)` rather than the full next state. Most weather persists over six hours, so predicting the residual makes zero output equal “nothing changes”.',
  ['state = state + net(state)'],
  S=>{S.text('t',68,40,'Predicted 6-hour change  Δ = f_θ(s_t)',{b:1});
   const D=field(1);map(S,D.map((r,i)=>r.map((v,j)=>v-F[i][j])),{cw:28,ch:24,x0:68,y0:72});
   S.box('s0',564,74,126,34,{t:'state s_t',mono:1,fs:12.5,f:mix(1,22),s:'var(--s1)'});
   S.line('r1',627,108,627,140,{arr:1});
   S.box('fn',564,144,126,38,{t:'net f_θ(s_t)\n= Δ',mono:1,fs:12,f:mix(4,28),s:'var(--s4)'});
   S.line('r2',627,182,627,208,{arr:1});
   S.dot('pl',627,224,14,{f:'var(--surface)',s:ACT});S.text('plt',627,224,'+',{a:'middle',b:1,fs:16});
   S.curve('sk',[[690,91],[716,91],[716,224],[644,224]],{c:'var(--s1)',w:2});S.line('ska',648,224,642,224,{arr:1,c:'var(--s1)',w:2});
   S.line('r3',627,238,627,264,{arr:1});
   S.box('s1',564,268,126,34,{t:'s_{t+1} = s_t + Δ',mono:1,fs:12,f:mix(3,24),s:GOOD})},
  false,{title:'Residual Δ',eq:'s_{t+1} = s_t + f_θ(s_t)',dims:'(B, C, 8, 16) → (B, C, 8, 16)'}),

 st('To forecast further ahead, feed each predicted state straight back into the same network. Four steps make 24 hours; here the weather system has marched 4 columns east across the date line.',
  ['for _ in range(steps)','out.append(state)'],
  S=>{S.text('t',68,40,'After 4 autoregressive steps (+24h)',{b:1});map(S,field(4),{cw:28,ch:24,x0:68,y0:72});
   ['s₀ (0h)','s₁ (+6h)','s₂ (+12h)','s₃ (+18h)','s₄ (+24h)'].forEach((lb,i)=>{
    const yy=64+i*56;S.box('st'+i,570,yy,132,32,{t:lb,mono:1,fs:12,f:i===4?mix(3,28):mix(1,16+i*4),s:i===4?GOOD:'var(--s1)'});
    if(i<4){S.line('ra'+i,636,yy+32,636,yy+52,{arr:1});S.text('rl'+i,646,yy+43,'+ f_θ',{mono:1,fs:10.5,c:INK2})}})},
  false,{title:'4-step rollout',eq:'out = stack([s₁, s₂, …, s_K], dim=1)',dims:'state (B, C, 8, 16) → (B, 4, C, 8, 16)'}),

 st(k===1?'With zero speed error, rollout RMSE stays flat at 0. Switch to 5% or 15% too slow above to watch small one-step mistakes compound.':`Small errors feed back in too. Moving weather ${e} gives RMSE ${f(E[1],2)} at step 1, growing to **${f(E[12],2)}** at step 12—which is why real weather models fine-tune on multi-step rollouts.`,
  ['return torch.stack(out, dim=1)'],
  S=>{const m=S.axes('ax',104,74,592,208,[0,12],[0,yMax],{title:'Forecast error over rollout',xl:'steps ahead (6h each)',yl:'area-weighted RMSE',xt:[[0,'0'],[4,'4 (1d)'],[8,'8 (2d)'],[12,'12 (3d)']],yt:[[0,'0'],[yMax/2,f(yMax/2,2)],[yMax,f(yMax,2)]]});
   S.curve('p',per.map((v,i)=>m(i,v)),{c:'var(--s2)',dash:1});S.curve('m',E.map((v,i)=>m(i,v)),{w:3.5});
   S.legend('lg',280,42,[['var(--s1)',`toy model (${e})`,{line:1}],['var(--s2)','“nothing changes”',{dash:1}]],{itemW:250})},
  false,{title:'Error growth',eq:`RMSE(step 1) = ${f(E[1],2)}  →  RMSE(step 12) = ${f(E[12],2)}`,dims:'12 rollout steps (72h)'})
]}});

/* ---------- f7_incident ---------- */
X('f7_incident',{idea:'A tabular transformer scored 99% in offline notebooks and collapsed to 50% in production. Three silent leaks—label, attention mask, and scaling—hid behind batch evaluation.',
params:[{id:'out',label:'Query batch',kind:'toggle',options:['normal','with 50σ outlier'],default:'with 50σ outlier'}],
build({out}){
 const big=out!=='normal',tr=[.2,-.6,.8,-.3],te=[.5,big?30.7:.4],all=[...tr,...te];
 const ms=a=>{const m=sum(a)/a.length;return[m,Math.sqrt(sum(a.map(v=>(v-m)**2))/(a.length-1))+1e-6]};
 const [mAll,sAll]=ms(all),[mTr,sTr]=ms(tr);
 const zAll=all.map(v=>Math.max(-5,Math.min(5,(v-mAll)/sAll))),zTr=all.map(v=>Math.max(-5,Math.min(5,(v-mTr)/sTr)));
 const spAll=Math.max(...zAll.slice(0,4))-Math.min(...zAll.slice(0,4)),spTr=Math.max(...zTr.slice(0,4))-Math.min(...zTr.slice(0,4));
 const nm=['tr 1','tr 2','tr 3','tr 4','test 1','test 2'],snm=['tr1','tr2','tr3','tr4','te1','te2'];
 return[
 st('**Bug 1.** `forward` masks test labels into `known`, then passes **`y`** instead of `known` into `self.label(...)`! Offline notebooks pass real `y`, so the model memorises a copy shortcut and scores **99.5%**.',
  ['known[:, n_train:] = self.classes','self.label(y)'],
  S=>{S.text('t',62,38,'Offline notebook: real y bypasses known',{b:1,c:BAD});
   nm.forEach((n,i)=>{const y=70+i*38+(i>3?12:0);lab(S,'r'+i,108,y+15,n);
    S.box('k'+i,116,y,136,30,{t:i>3?'known = "?"':'known = '+(i%2?'yes':'no'),fs:12,f:i>3?mix(4,35):mix(1,28)});
    S.box('y'+i,280,y,162,30,{t:'y = '+(i%2?'yes':'no')+(i>3?'  ← leaked!':''),fs:12,f:i>3?mix(8,48):mix(3,26),s:i>3?BAD:undefined})});
   S.box('sc',506,82,208,76,{t:'Offline notebook:\n99.5% accuracy',b:1,fs:15,f:mix(8,20),s:BAD,c:BAD});
   S.box('em',506,216,208,58,{t:'self.label(y)\n(ignores known!)',mono:1,fs:12,f:mix(8,34),s:BAD});
   S.line('by',446,245,500,245,{arr:1,c:BAD,w:2.5});
   S.curve('ig',[[184,306],[184,330],[580,330],[580,280]],{c:INK2,w:1.5,dash:1});S.text('igt',382,346,'known sits unused!',{a:'middle',fs:12,c:INK2})},
  true,{title:'Bug 1: label leak',eq:'h = Linear(z) + self.label(y)    ← BUG: should embed known!',dims:'offline: 99.5% shortcut',
   q:{prompt:'What one unit test makes label leakage impossible to ship?',options:['Flip `y[:, n_train:]` and assert output logits change by 0.0','Check that training loss goes below 0.05'],answer:0,why:'If flipping the test labels changes logits at all, test labels leaked into the forward pass.'}}),

 st('In production, customer labels do not exist (test rows arrive as `"?"`). Because the model learned to copy `self.label(y)` and ignore the features, production accuracy crashes to **50% (coin flip)**.',
  ['self.label(y)'],
  S=>{S.bars('ac',176,284,[99.5,50.1],{w:126,g:84,h:186,max:100,yt:[[0,'0%'],[50,'50%'],[100,'100%']],l:['Offline notebook','Production'],t:v=>f(v,1)+'%',f:(_,i)=>i?'var(--s8)':'var(--s4)',title:'Broken model accuracy',ty:54});
   S.line('ch',152,191,530,191,{dash:1,c:TODO});S.text('cht',538,191,'50% guessing',{fs:12.5,c:TODO})},
  true,{title:'Production cliff',eq:'Prod: h_test = Linear(z) + Embed("?")  ⇒  ~50% coin flip',dims:'99.5% offline → 50.1% prod'}),

 st('**Fix 1:** embed `self.label(known)` so test labels are always masked to `"?"` during training and validation. Now the model must learn from the features, and offline matches production.',
  ['self.label(known)'],
  S=>{S.bars('ac',176,284,[84.2,84.2],{w:126,g:84,h:186,max:100,yt:[[0,'0%'],[50,'50%'],[100,'100%']],l:['Offline notebook','Production'],t:v=>f(v,1)+'%',f:()=>'var(--s3)',title:'Fixed model accuracy',ty:54});
   S.line('ch',152,191,530,191,{dash:1,c:TODO});S.text('cht',538,191,'50% guessing',{fs:12.5,c:INK2})},
  false,{title:'Fix 1: known',eq:'h = Linear(z) + self.label(known)   (max |Δlogits| = 0.0)',dims:'84.2% offline == 84.2% prod'}),

 st('**Bug 2.** `table_mask` returns all `True`. Test rows attend to each other (red cells)—so a customer’s predicted probability drifts depending on which other queries share the batch.',
  ['return torch.ones(n_rows, n_rows'],
  S=>{S.text('t',166,34,'Broken: test rows read each other',{b:1,c:BAD});
   S.mat('M',166,96,range(6).map(()=>range(6).map(()=>1)),{cw:54,ch:31,g:3,t:()=>'✓',f:(_,i,j)=>i>=4&&j>=4&&i!==j?mix(8,50):mix(1,34),s:(_,i,j)=>i>=4&&j>=4&&i!==j?BAD:undefined,rl:nm,cl:nm,rt:'Query ↓',ct:'Key (reads from →)',shape:'(6, 6) bool'});
   S.legend('lg',544,142,[[mix(1,36),'allowed read'],[mix(8,50),'leaked test↔test!',{s:BAD}]],{dir:'v',stepY:26})},
  true,{title:'Bug 2: test leak',eq:'M = 1_(R × R)   ⇒   Attn(q) depends on other queries q′',dims:'batch-coupled predictions!'}),

 st('**Fix 2:** every row reads all training columns (`:n_train`), and each test row reads itself only (`| torch.eye`). Single-row and batched serving now return identical logits.',
  ['mask[:, :n_train] = True','return mask | torch.eye'],
  S=>{S.text('t',166,34,'Fixed: test rows isolated (2×2 block)',{b:1,c:GOOD});
   S.mat('M',166,96,range(6).map(i=>range(6).map(j=>+(j<4||i===j))),{cw:54,ch:31,g:3,t:v=>v?'✓':'',f:(v,i,j)=>v?mix(i<4?1:(j<4?3:4),42):'var(--surface2)',rl:nm,cl:nm,rt:'Query ↓',ct:'Key (reads from →)',shape:'(6, 6) bool'});
   S.legend('lg',544,142,[[mix(1,42),'train → train'],[mix(3,42),'test → train'],[mix(4,42),'test → self'],['var(--surface2)','blocked (0)',{s:'var(--line)'}]],{dir:'v',stepY:26})},
  false,{title:'Fix 2: block mask',eq:'M[n_tr:, n_tr:] = I   ⇒   single_out == batch_out',dims:'(6, 6) bool  [isolated]'}),

 st(`**Bug 3 → Fix 3.** Scaling over *all* rows lets an outlier query inflate \`σ_all ≈ M / √R\`. ${big?'With a 50σ outlier in `te2`, all four training rows squash near zero (red, spread '+f(spAll,2)+')!':'Switch to the **50σ outlier** above to watch all training rows collapse.'} Fit \`μ, σ\` on \`x[:, :n_train]\` only.`,
  ['mean = x[:, :n_train].mean','std = x[:, :n_train].std'],
  S=>{S.bars('a',60,196,zAll,{w:38,g:8,h:80,max:5,ly:44,yt:[[-2,'−2'],[0,'0'],[2,'+2'],[5,'+5']],f:(_,i)=>i===5&&big?'var(--s2)':(big?'var(--s8)':'var(--s1)'),l:snm,title:'Broken: mean/std over ALL rows',ty:48});
   S.bars('b',444,196,zTr,{w:38,g:8,h:80,max:5,ly:44,yt:[[-2,'−2'],[0,'0'],[2,'+2'],[5,'+5']],f:(_,i)=>i===5&&big?'var(--s4)':'var(--s3)',l:snm,title:'Fixed: mean/std over train only',ty:48});
   if(big){S.pill('clp',576,72,'50σ → clamped +5',{f:mix(4,32),s:'var(--s4)',fs:11});S.line('cll',693,95,693,108,{arr:1,c:'var(--s4)',w:1.8})}
   S.box('ca',56,264,276,48,{t:`μ_all = ${f(mAll,2)},  σ_all = ${f(sAll,2)}\ntrain spread: ${f(spAll,2)}${big?'  (squashed!)':''}`,mono:1,fs:11.5,f:big?mix(8,14):'var(--surface2)',s:big?BAD:'var(--line)'});
   S.box('cb',440,264,276,48,{t:`μ_tr = ${f(mTr,2)},  σ_tr = ${f(sTr,2)}\ntrain spread: ${f(spTr,2)}  (preserved)`,mono:1,fs:11.5,f:mix(3,14),s:GOOD});
   S.legend('lg',56,342,[[big?'var(--s8)':'var(--s1)',big?'squashed train rows (red)':'train rows (normal)'],['var(--s3)','untouched train rows (fixed)'],...(big?[['var(--s4)','te2 outlier (clamped +5)']]:[])],{itemW:228})},
  false,{title:'Bug 3 → Fix 3',eq:'σ_all ≈ M / √R → train z-scores collapse;  Fix: fit μ, σ on x[:, :n_train]',dims:`σ_all=${f(sAll,2)} vs σ_tr=${f(sTr,2)}`})
]}});
})();
