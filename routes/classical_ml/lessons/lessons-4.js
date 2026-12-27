/* Act 4 of Route 3 (Classical Machine Learning): Distances, Margins & Kernel Machines. */
(()=>{const{X,st,f,rng,sum,range,mix,heat}=Explain;
const INK2='var(--ink2)',GOOD='var(--good)',BAD='var(--bad)',TODO='var(--todo)',ACT='var(--act)',LINE='var(--line)';
const S1='var(--s1)',S2='var(--s2)',S3='var(--s3)';

/* Small helpers so every scene shows computed numbers */
const randn=r=>{const u=Math.max(1e-12,r()),v=r();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v)};
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
const d2=(a,b)=>a.reduce((s,x,i)=>s+(x-b[i])**2,0);
const chol=A=>{const n=A.length,L=range(n).map(()=>range(n).map(()=>0));
 for(let i=0;i<n;i++)for(let j=0;j<=i;j++){const s=A[i][j]-sum(range(j).map(k=>L[i][k]*L[j][k]));L[i][j]=i===j?Math.sqrt(Math.max(s,1e-12)):s/L[j][j]}return L};
const fwd=(L,b)=>{const x=[];for(let i=0;i<b.length;i++)x.push((b[i]-sum(range(i).map(k=>L[i][k]*x[k])))/L[i][i]);return x};
const bwd=(L,b)=>{const n=b.length,x=Array(n).fill(0);for(let i=n-1;i>=0;i--)x[i]=(b[i]-sum(range(n-i-1).map(k=>L[i+1+k][i]*x[i+1+k])))/L[i][i];return x};
const cholSolve=(A,b)=>{const L=chol(A);return bwd(L,fwd(L,b))};
const commas=v=>Math.round(v).toString().replace(/\B(?=(\d{3})+(?!\d))/g,',');

/* ---------- ml_d1_knn_curse ---------- */
X('ml_d1_knn_curse',{idea:'k-NN has no training step: find the closest stored examples and let them vote. It works as long as "closest" means something, and irrelevant dimensions are what takes that meaning away.',
params:[{id:'k',label:'Neighbors k',kind:'toggle',options:[1,5,15],default:5}],
build({k}){
 const r=rng(12),pts=range(44).map(i=>{const c=i%2;return{x:(c?6.4:3.5)+1.35*randn(r),y:(c?5.9:3.9)+1.25*randn(r),c}}).filter(p=>p.x>0.3&&p.x<9.7&&p.y>0.3&&p.y<9.7);
 const q=[4.1,5.3],ds=pts.map((p,i)=>({i,d:Math.sqrt(d2(q,[p.x,p.y]))})).sort((a,b)=>a.d-b.d),nn=ds.slice(0,k);
 const votes=[0,1].map(c=>nn.filter(o=>pts[o.i].c===c).length),wt=[0,1].map(c=>sum(nn.filter(o=>pts[o.i].c===c).map(o=>1/o.d)));
 const col=c=>c?S2:S1,name=c=>c?'orange':'blue',win=v=>v[1]>v[0]?1:0;
 const plot=(S,lines)=>{const m=S.axes('ax',50,60,390,270,[0,10],[0,10],{title:'Toy data: two classes, one new point'});const[qx,qy]=m(q[0],q[1]);
  if(lines)nn.forEach(o=>{const[a,b]=m(pts[o.i].x,pts[o.i].y);S.line('n'+o.i,qx,qy,a,b,{c:col(pts[o.i].c),w:2});S.dot('r'+o.i,a,b,10,{f:'none',s:TODO,sw:2.5})});
  pts.forEach((p,i)=>{const[a,b]=m(p.x,p.y);S.dot('p'+i,a,b,6,{f:col(p.c)})});S.dot('q',qx,qy,9,{f:'var(--ink)'})};
 const dims=[2,5,10,25,50,100],cloud=(d,s)=>{const g=rng(s);return range(70).map(()=>range(d).map(()=>g()))};
 const conc=dims.map(d=>{const P=cloud(d,5+d);return sum(P.map((a,i)=>{const D=P.filter((_,j)=>j!==i).map(b=>Math.sqrt(d2(a,b)));return Math.min(...D)/Math.max(...D)}))/P.length});
 const spread=d=>{const P=cloud(d,5+d),D=P.slice(1).map(b=>Math.sqrt(d2(P[0],b))),mx=Math.max(...D);return D.map(v=>v/mx)};
 const sp2=spread(2),sp100=spread(100),acc=[97.5,95.0,93.4,85.2,75.0,62.9,47.2],ex=['0','50','100','250','500','1000','2000'];
 return[
 st('**No model, just memory.** Store all training points. When a new point (black) arrives, measure its distance to every stored point.',['return np.sqrt(pairwise_sq_dists(A, B))','D = pairwise_distance(X_te, X_tr, metric=metric)'],S=>{plot(S,false);
  S.text('a',480,90,'Distance in d dimensions:',{b:1});S.text('b',480,120,'√( Σ (aⱼ − bⱼ)² )',{mono:1,fs:15});
  S.text('c',480,170,`${pts.length} stored points`,{c:INK2});S.text('e',480,194,`closest is ${f(ds[0].d,2)} away`,{c:INK2});S.text('g',480,218,`farthest is ${f(ds[ds.length-1].d,2)} away`,{c:INK2})}),
 st(`**The ${k} nearest ${k===1?'point decides':'points vote'}.** Sort by distance and keep the first \`k = ${k}\`. The answer here is **${name(win(votes))}**. Small \`k\` follows every local quirk; large \`k\` averages over a wider area.`,['idx = np.argsort(D, axis=1, kind="mergesort")[:, :k_eff]','nbr_y = y_tr[idx]'],S=>{plot(S,true);
  S.bars('v',510,290,votes,{w:70,g:40,h:170,max:k,l:['blue','orange'],f:(_,i)=>col(i),t:v=>String(v),title:`Votes with k = ${k}`,ty:80})}),
 st(`**Closer neighbors can count for more.** With \`weights="distance"\` each vote is worth \`1 / distance\`. A near neighbor can outvote several far ones. Weighted, the answer is **${name(win(wt))}**${win(wt)===win(votes)?', the same as the plain vote':', the opposite of the plain vote'}.`,['inv_d = 1.0 / np.maximum(nbr_d, 1e-12)','scores[:, ci] = np.sum(w * (nbr_y == c), axis=1)'],S=>{plot(S,true);
  S.bars('v',510,290,wt,{w:70,g:40,h:170,max:sum(wt),l:['blue','orange'],f:(_,i)=>col(i),t:v=>f(v,2),title:'Summed 1 / distance',ty:80})}),
 st(`**The curse of dimensionality.** Scatter 70 random points in a cube and compare each point's nearest neighbor with its farthest. In 2 dimensions the nearest is at **${f(100*conc[0],0)}%** of the farthest distance. In 100 dimensions it is at **${f(100*conc[5],0)}%**: everything is about equally far away.`,['return float(np.mean(d_min[valid] / d_max[valid]))'],S=>{
  S.bars('c',90,300,conc.map(v=>100*v),{w:66,g:34,h:205,max:100,l:dims.map(d=>d+'-D'),t:v=>f(v,0)+'%',title:'Nearest distance as a share of farthest (uniform random points)',ty:44})},false,{q:{prompt:'Every random dimension you add makes the nearest and farthest neighbors look more alike. What does that do to k-NN?',options:['Its votes come from points that are hardly closer than any others, so predictions approach guessing','It gets more accurate, because every extra dimension adds information','Nothing, because k-NN only uses the order of the distances'],answer:0,why:'The order still exists, but when all distances are nearly equal the order is decided by noise in the irrelevant dimensions.'}}),
 st('**Look at one point.** Each tick is the distance from a single point to one of 69 others, scaled so the farthest is 1. In 2-D there are real neighbors. In 100-D the ticks crowd together far from zero, and "nearest" is a photo finish.',['np.fill_diagonal(D_min, np.inf)','d_min = np.min(D_min, axis=1)'],S=>{
  [[sp2,120,'2 dimensions',S1],[sp100,250,'100 dimensions',S2]].forEach(([v,y,t,c],n)=>{S.text('h'+n,80,y-48,t,{b:1});S.line('b'+n,80,y,680,y,{c:LINE,w:2});
   v.forEach((x,i)=>S.line(`t${n}_${i}`,80+600*x,y-22,80+600*x,y+2,{c,w:2}))});
  S.text('l0',80,284,'0 = same place',{fs:12.5,c:INK2});S.text('l1',680,284,'1 = farthest point',{a:'end',fs:12.5,c:INK2})}),
 st('**Real digits, then junk.** On 8×8 images of handwritten digits, 5-NN scores **97.5%** despite having 64 dimensions, because real images fill only a small part of that space. Append 2,000 random columns and accuracy falls to **47.2%**. (Numbers from this mission\'s experiment.)',['return classes[np.argmax(scores, axis=1)]'],S=>{
  S.bars('a',80,300,acc,{w:60,g:28,h:205,max:100,l:ex,t:v=>f(v,1),f:(_,i)=>i?S2:S3,title:'5-NN test accuracy (%) on real digits',ty:44});S.text('x',370,342,'random columns appended to the 64 pixels',{a:'middle',fs:12.5,c:INK2})})]}});

/* ---------- ml_d2_svm_margin ---------- */
X('ml_d2_svm_margin',{idea:'Many lines separate two groups. The SVM picks the one with the widest empty street between them, and only the points at the edge of the street decide where it goes.',
params:[{id:'C',label:'Violation price C',kind:'toggle',options:[1,5,100],default:5}],
build({C}){
 const r=rng(8),pts=range(28).map(i=>{const y=i%2?1:-1;return{x:[y*1.35+0.75*randn(r),y*0.95+0.8*randn(r)],y}}),n=pts.length;
 const obj=(w,b)=>0.5*dot(w,w)+C/n*sum(pts.map(p=>Math.max(0,1-p.y*(dot(w,p.x)+b))));
 const fit=()=>{let w=[0,0],b=0,best=[obj(w,b),w,b];const hist=[best[0]];const lr=0.25/Math.sqrt(Math.max(1,C/4));
  for(let t=1;t<=4000;t++){let gw=[...w],gb=0;pts.forEach(p=>{if(p.y*(dot(w,p.x)+b)<1){gw=gw.map((g,j)=>g-C/n*p.y*p.x[j]);gb-=C/n*p.y}});
   const e=lr/(1+0.01*t);w=w.map((v,j)=>v-e*gw[j]);b-=e*gb;const o=obj(w,b);hist.push(o);if(o<best[0])best=[o,[...w],b]}return{w:best[1],b:best[2],hist}};
 const{w,b,hist}=fit(),nw=Math.sqrt(dot(w,w)),mar=pts.map(p=>p.y*(dot(w,p.x)+b)),sv=mar.map(v=>v<=1.03),nsv=sv.filter(Boolean).length;
 const x0=-4,x1=4,y0=-3.4,y1=3.4;
 const lineAt=(w,b,c)=>{const P=[];const add=(x,y)=>{if(x>=x0-1e-9&&x<=x1+1e-9&&y>=y0-1e-9&&y<=y1+1e-9)P.push([x,y])};
  if(Math.abs(w[1])>1e-9){add(x0,(c-b-w[0]*x0)/w[1]);add(x1,(c-b-w[0]*x1)/w[1])}if(Math.abs(w[0])>1e-9){add((c-b-w[1]*y0)/w[0],y0);add((c-b-w[1]*y1)/w[0],y1)}return P.slice(0,2)};
 const seg=(S,m,id,w,b,c,o)=>{const P=lineAt(w,b,c);if(P.length<2)return;const[a,q]=[m(...P[0]),m(...P[1])];S.line(id,a[0],a[1],q[0],q[1],o)};
 const plot=(S,ring)=>{const m=S.axes('ax',50,60,400,270,[x0,x1],[y0,y1],{title:'Toy data: two classes'});
  pts.forEach((p,i)=>{const[a,q]=m(...p.x);if(ring&&sv[i])S.dot('r'+i,a,q,11,{f:'none',s:TODO,sw:3});S.dot('p'+i,a,q,6,{f:p.y>0?S2:S1})});return m};
 const cand=[[[1,0.2],0.1],[[0.8,1.4],0],[[1,0.9],-0.3]];
 const errs=cand.map(([w,b])=>pts.filter(p=>p.y*(dot(w,p.x)+b)<=0).length);
 const Cs=['0.1','0.3','1','3','10','20'],acc=[88.5,93.3,95.5,97.4,97.4,97.4],sp=[80.7,57,38.3,26.3,18,14.3];
 const show=[0,1,2,3,4,6,10,30,100,400,1500,4000],hm=Math.max(...show.map(t=>hist[t]));
 return[
 st(`**Which line?** These three lines make ${errs.join(', ')} mistakes on the training points. Counting mistakes barely tells them apart, so we need a better question: which line leaves the most room for new points?`,['margins = y * (X @ w + b)'],S=>{const m=plot(S,false);
  cand.forEach(([w,b],i)=>seg(S,m,'c'+i,w,b,0,{c:[S3,ACT,TODO][i],w:2.5}));
  S.text('a',490,110,'Each line is w·x + b = 0.',{b:1});S.text('b',490,140,'Its sign is the predicted class.',{c:INK2,fs:13});S.text('c',490,164,'y (w·x + b) is positive when',{c:INK2,fs:13});S.text('d',490,184,'the prediction is right.',{c:INK2,fs:13})}),
 st(`**The street.** Ask every point to reach \`y (w·x + b) ≥ 1\`. The dashed lines mark where that value is exactly 1. The street between them is \`2 / ||w||\` wide, here **${f(2/nw,2)}**, so a *shorter* \`w\` means a *wider* street.`,['return float(1.0 / max(norm, 1e-12))'],S=>{const m=plot(S,false);
  seg(S,m,'mid',w,b,0,{c:'var(--ink)',w:3});seg(S,m,'up',w,b,1,{c:S2,w:2,dash:1});seg(S,m,'dn',w,b,-1,{c:S1,w:2,dash:1});
  S.text('a',490,110,`||w|| = ${f(nw,2)}`,{b:1});S.text('b',490,138,`half-width 1 / ||w|| = ${f(1/nw,2)}`,{b:1});S.text('c',490,178,'Solid: decision boundary',{c:INK2,fs:13});S.text('d',490,200,'Dashed: edges of the street',{c:INK2,fs:13})}),
 st('**Hinge loss.** Real groups overlap, so some points must break the rule. Each pays `max(0, 1 − y(w·x + b))`: nothing once it is clear of the street, and more the deeper it sits inside or beyond.',['hinge = np.maximum(0.0, 1.0 - margins)'],S=>{
  const m=S.axes('ax',90,65,580,235,[-2,3],[0,3],{title:'Penalty for one point',xl:'y (w·x + b)',yt:[[0,'0'],[1,'1'],[2,'2'],[3,'3']]});
  const one=m(1,0);S.line('v',one[0],65,one[0],300,{dash:1,c:TODO});S.curve('h',[m(-2,3),m(1,0),m(3,0)],{c:S1,w:3.5});
  mar.forEach((v,i)=>{const q=Math.max(-2,Math.min(3,v)),[a,y]=m(q,Math.max(0,1-q));S.dot('p'+i,a,y,5,{f:v<1?BAD:GOOD})});
  S.text('l1',one[0]+12,90,'edge of the street',{fs:12.5,c:INK2});S.text('l2',150,322,'wrong side',{fs:12.5,c:BAD});S.text('l3',430,322,'safe: no penalty',{fs:12.5,c:GOOD})}),
 st(`**Two goals, one price.** Minimize \`½||w||² + C · mean hinge\`. The gradient of the hinge part uses only the points inside the street; everyone else contributes zero. Here is the objective falling over 4,000 steps at \`C = ${C}\`.`,['active = (margins < 1.0).astype(np.float64)','grad_w = w - scale * (X.T @ (active * y))'],S=>{
  const m=S.axes('ax',90,65,580,235,[0,show.length-1],[0,hm*1.05],{title:'Objective during training',yt:[[0,'0'],[hm,f(hm,1)]]});
  S.curve('h',show.map((t,i)=>m(i,hist[t])),{w:3});show.forEach((t,i)=>{const[a,y]=m(i,hist[t]);S.dot('d'+i,a,y,4,{f:S1});S.text('x'+i,a,316,String(t),{a:'middle',fs:12,c:INK2})});
  S.text('xl',670,336,'step',{a:'end',fs:12.5,c:INK2});S.text('e',670,90,`final value ${f(Math.min(...hist),3)}`,{a:'end',b:1})}),
 st(`**Support vectors.** At \`C = ${C}\`, **${nsv} of ${n}** points touch or enter the street (ringed). Delete any of the others and the line stays where it is. The street is **${f(2/nw,2)}** wide. A higher price \`C\` narrows it and leaves fewer support vectors.`,['return np.where(margins <= 1.0 + float(tol))[0]'],S=>{const m=plot(S,true);
  seg(S,m,'mid',w,b,0,{c:'var(--ink)',w:3});seg(S,m,'up',w,b,1,{c:S2,w:2,dash:1});seg(S,m,'dn',w,b,-1,{c:S1,w:2,dash:1});
  S.text('a',490,110,`C = ${C}`,{b:1,fs:16});S.text('b',490,142,`${nsv} support vectors`,{b:1,c:TODO});S.text('c',490,168,`street width ${f(2/nw,2)}`,{b:1});S.text('d',490,206,'Change C above and watch',{c:INK2,fs:13});S.text('e',490,226,'the street move.',{c:INK2,fs:13})},false,{q:{prompt:'You delete a training point that sits far outside the street, on the correct side, and refit. What happens to the boundary?',options:['It does not move, because that point had zero hinge loss and zero gradient','It shifts toward the deleted point','It shifts away from the deleted point'],answer:0,why:'Only points with `y (w·x + b) ≤ 1` affect the solution. (`C` multiplies a mean here, so the price per point changes very slightly when the count changes.)'}}),
 st('**Real tumours.** On breast cancer data, raising `C` from 0.1 to 20 cuts the support vectors from 81% of tumours to 14% and lifts test accuracy from **88.5%** to **97.4%**. Too small a price lets the model ignore mistakes. (Numbers from this mission\'s experiment.)',['loss = 0.5 * float(np.dot(w, w)) + float(C) * float(np.mean(hinge))'],S=>{
  S.bars('a',70,290,acc,{w:34,g:20,h:190,max:100,l:Cs,t:v=>f(v,0),n:3,title:'Test accuracy (%)',ty:60});S.bars('s',420,290,sp,{w:34,g:20,h:190,max:100,l:Cs,t:v=>f(v,0),n:2,title:'Support vectors (%)',ty:60});
  S.text('x1',222,330,'C',{a:'middle',b:1,c:INK2});S.text('x2',572,330,'C',{a:'middle',b:1,c:INK2})})]}});

/* ---------- ml_d3_kernel_svm ---------- */
X('ml_d3_kernel_svm',{idea:'A kernel scores how similar two points are. Swap every dot product for a kernel and a linear method draws curved boundaries, without ever building the high-dimensional features.',
params:[{id:'gamma',label:'RBF γ',kind:'toggle',options:[0.1,2,40],default:2}],
build({gamma}){
 const r=rng(5),pts=range(36).map(i=>{const y=i%2?1:-1,R=(y>0?0.45:1.05)+0.07*randn(r),a=2*Math.PI*(i/36*1)+0.3*randn(r);return{x:[R*Math.cos(a),R*Math.sin(a)],y}}),n=pts.length,C=2;
 const k=(a,b)=>Math.exp(-gamma*d2(a,b)),K=pts.map(a=>pts.map(b=>k(a.x,b.x)));
 const al=Array(n).fill(0),g=pts.map(p=>-p.y); /* g = f(x) - y without bias */
 for(let it=0;it<4000;it++){let i=-1,j=-1,lo=Infinity,hi=-Infinity;
  for(let t=0;t<n;t++){const y=pts[t].y;if((y>0&&al[t]<C)||(y<0&&al[t]>0))if(g[t]<lo){lo=g[t];i=t}if((y>0&&al[t]>0)||(y<0&&al[t]<C))if(g[t]>hi){hi=g[t];j=t}}
  if(hi-lo<1e-3)break;let s=(hi-lo)/Math.max(1e-9,K[i][i]+K[j][j]-2*K[i][j]);
  s=Math.min(s,pts[i].y>0?C-al[i]:al[i],pts[j].y>0?al[j]:C-al[j]);al[i]+=pts[i].y*s;al[j]-=pts[j].y*s;for(let t=0;t<n;t++)g[t]+=s*(K[t][i]-K[t][j])}
 const free=range(n).filter(i=>al[i]>1e-5&&al[i]<C-1e-5),all=range(n).filter(i=>al[i]>1e-5),bs=(free.length?free:all).map(i=>-g[i]),b=sum(bs)/bs.length;
 const score=x=>sum(all.map(i=>al[i]*pts[i].y*k(pts[i].x,x)))+b,tr=pts.filter(p=>score(p.x)*p.y>0).length;
 const plot=(S,m,ring)=>pts.forEach((p,i)=>{const[a,q]=m(...p.x);if(ring&&al[i]>1e-5)S.dot('r'+i,a,q,11,{f:'none',s:TODO,sw:3});S.dot('p'+i,a,q,6,{f:p.y>0?S2:S1})});
 let bestLin=0;for(let t=0;t<48;t++){const a=Math.PI*t/24;for(let c=-1.2;c<=1.2;c+=0.1)bestLin=Math.max(bestLin,pts.filter(p=>(p.x[0]*Math.cos(a)+p.x[1]*Math.sin(a)-c)*p.y>0).length)}
 const pick=[1,9,19,29,0,8,18,28],KP=pick.map(i=>pick.map(j=>K[i][j]));
 const gs=[0.005,0.02,0.05,0.1,0.2,0.5,1,3],ac=[90.2,94.2,95.8,96.5,97.5,97.5,95.8,87.1],svp=[74,51,41,39,47,75,97,100];
 return[
 st(`**No line works.** One class forms an inner ring, the other an outer ring. The best straight line we could find by trying 1,200 of them gets **${bestLin} of ${n}** points right.`,['return X1 @ X2.T'],S=>{const m=S.axes('ax',60,55,290,290,[-1.4,1.4],[-1.4,1.4],{title:'Toy data: two rings'});plot(S,m,false);
  const a=m(-1.4,0.72),c=m(1.4,0.42);S.line('l',a[0],a[1],c[0],c[1],{c:BAD,w:3,dash:1});S.text('t',410,150,'A linear model sees only',{b:1});S.text('u',410,174,'w·x + b, a straight cut.',{b:1})}),
 st('**Add one feature and it becomes easy.** Plot each point by its squared distance from the center, `r² = x₁² + x₂²`. Now a horizontal line separates the classes. The degree-2 polynomial kernel contains this feature automatically.',['return (float(gamma) * (X1 @ X2.T) + float(coef0)) ** int(degree)'],S=>{const m=S.axes('ax',90,55,560,270,[-1.4,1.4],[0,1.7],{title:'The same points, lifted',xl:'x₁',yt:[[0,'0'],[0.5,'0.5'],[1,'1'],[1.5,'1.5']]});
  pts.forEach((p,i)=>{const[a,q]=m(p.x[0],Math.min(1.7,dot(p.x,p.x)));S.dot('p'+i,a,q,6,{f:p.y>0?S2:S1})});const a=m(-1.4,0.55),c=m(1.4,0.55);S.line('l',a[0],a[1],c[0],c[1],{c:GOOD,w:3});S.text('t',640,72,'r²  (vertical axis)',{a:'end',fs:13,c:INK2})}),
 st(`**The kernel trick.** The SVM only ever uses dot products between points, so replace them with a similarity \`K(a, b) = exp(−γ ||a − b||²)\`. Here is \`K\` for 4 inner and 4 outer points at \`γ = ${gamma}\`. ${gamma===40?'Almost everything off the diagonal is zero: each point is similar only to itself.':gamma===0.1?'Everything is near 1: all points look alike.':'Nearby points score high and distant ones low.'}`,['return np.exp(-float(gamma) * pairwise_sq_dists(X1, X2))'],S=>{
  S.mat('k',150,75,KP,{cw:50,ch:30,max:1,t:v=>f(v,2),f:v=>heat(v,1,3),rl:pick.map((_,i)=>i<4?'inner':'outer'),title:`Similarity matrix K (γ = ${gamma})`})}),
 st(`**Dual form.** Each training point gets a weight \`0 ≤ αᵢ ≤ C\`. A new point is scored by adding up its similarity to the training points, times their weights and labels. Only points with \`α > 0\` matter: **${all.length} of ${n}** here.`,['scores = K_te @ (alpha * y_tr) + float(b)','sv_idx = np.where(alpha > 1e-5)[0]'],S=>{
  const s=pts.map((p,i)=>al[i]*p.y),mx=C;S.line('z',60,200,700,200,{c:LINE,w:1.5});S.text('t',60,45,'αᵢ yᵢ for all 36 training points (C = 2)',{b:1});
  s.forEach((v,i)=>{const h=Math.max(1,Math.abs(v)/mx*115);S.box('b'+i,64+i*17.6,v>=0?200-h:200,13,h,{f:v>=0?S2:S1})});S.text('u',60,342,'up: inner ring (+1)  ·  down: outer ring (−1)',{fs:13,c:INK2})}),
 st(`**The boundary at γ = ${gamma}.** Shading shows the predicted class. Training accuracy is **${f(100*tr/n,0)}%** with **${f(100*all.length/n,0)}%** of points as support vectors. ${gamma===40?'The boundary hugs individual points: memorization.':gamma===0.1?'So flat that the ring is hard to capture.':'A smooth closed curve between the rings.'}`,['return np.where(scores >= 0.0, 1, -1)'],S=>{const m=S.axes('ax',60,55,290,290,[-1.4,1.4],[-1.4,1.4],{title:'RBF SVM decision regions'});
  const N=18,w=290/N;range(N).forEach(i=>range(N).forEach(j=>{const v=score([-1.4+(j+0.5)*2.8/N,1.4-(i+0.5)*2.8/N]);S.box(`g${i}_${j}`,60+j*w,55+i*w,w,w,{f:mix(v>=0?2:1,8+Math.min(1,Math.abs(v))*30),r:0})}));plot(S,m,true);
  S.text('a',410,120,`γ = ${gamma}`,{b:1,fs:16});S.text('b',410,152,`${all.length} support vectors (ringed)`,{b:1,c:TODO});S.text('c',410,178,`${tr} of ${n} training points right`,{b:1});S.text('d',410,216,'Faint shading: the score is close to 0.',{fs:13,c:INK2})},false,{q:{prompt:'You push γ much higher and training accuracy hits 100%, with nearly every point a support vector. What should you expect on new data?',options:['Worse accuracy: each point influences only its immediate surroundings, so the model memorized','Better accuracy: more support vectors means more information','The same accuracy, because γ only affects training speed'],answer:0,why:'Large γ makes similarity fade within a tiny radius. A support-vector share near 100% is a warning you can read without a test set.'}}),
 st('**Real digits.** Separating handwritten {3, 9} from {5, 8}, a linear SVM gets 93.4%. RBF peaks at **97.5%** near `γ = 0.2`, then falls to **87.1%** at `γ = 3`, where every training image is a support vector. (Numbers from this mission\'s experiment.)',['K_te = kernel_matrix(X_te, X_tr, kernel=kernel, gamma=gamma, degree=degree, coef0=coef0)'],S=>{
  const m=S.axes('ax',90,60,580,235,[0,7],[30,102],{title:'Digits: γ sweep (%)',yt:[[40,'40'],[60,'60'],[80,'80'],[100,'100']]});const a=m(0,93.4),c=m(7,93.4);S.line('l',a[0],a[1],c[0],c[1],{c:INK2,dash:1});
  S.curve('s',svp.map((v,i)=>m(i,v)),{c:TODO,w:2.5});S.curve('a',ac.map((v,i)=>m(i,v)),{c:S3,w:3.5});gs.forEach((v,i)=>S.text('x'+i,m(i,30)[0],313,String(v),{a:'middle',fs:12,c:INK2}));S.text('xl',380,336,'γ',{a:'middle',b:1,c:INK2});
  S.text('l1',300,190,'support vectors',{b:1,c:TODO,fs:13});S.text('l2',110,130,'test accuracy (dashed: linear SVM)',{b:1,c:GOOD,fs:13})})]}});

/* ---------- ml_d4_rff ---------- */
X('ml_d4_rff',{idea:'An RBF kernel is an average of random cosine waves. Sample enough waves and an ordinary linear model on them does the work of a kernel machine, with no n × n matrix.',
params:[{id:'D',label:'Random features D',kind:'toggle',options:[16,128,1024],default:128}],
build({D}){
 const g=1.5,r=rng(14),W=range(1024).map(()=>Math.sqrt(2*g)*randn(r)),ph=range(1024).map(()=>2*Math.PI*r());
 const xs=range(81).map(i=>i*0.03),ex=xs.map(d=>Math.exp(-g*d*d));
 const z=(x,D)=>range(D).map(j=>Math.sqrt(2/D)*Math.cos(W[j]*x+ph[j]));
 const ap=xs.map(d=>dot(z(d,D),z(0,D))),rm=Math.sqrt(sum(ap.map((v,i)=>(v-ex[i])**2))/xs.length);
 const Ds=[16,32,64,128,256,512,1024];
 const errs=Ds.map(d=>{let t=0,c=0;for(let s=0;s<24;s++){const q=rng(100+s),w=range(d).map(()=>Math.sqrt(2*g)*randn(q)),p=range(d).map(()=>2*Math.PI*q());for(let i=0;i<=80;i+=8){let v=0;for(let j=0;j<d;j++)v+=2/d*Math.cos(w[j]*xs[i]+p[j])*Math.cos(p[j]);t+=(v-ex[i])**2;c++}}return Math.sqrt(t/c)});
 const n=20000,kc=n*n,zc=n*D,acc=[78.9,88.6,92.8,94.9,96.0,97.5];
 const bins=range(13).map(i=>-6+i),cnt=bins.map(b=>W.filter(w=>w>=b-0.5&&w<b+0.5).length/1024);
 return[
 st('**The bill for kernels.** Exact kernel methods build an `n × n` similarity matrix and solve it, which takes on the order of `n³` operations. But this RBF kernel is just a smooth bump: similarity depends only on the distance between two points.',['rng = np.random.default_rng(seed)'],S=>{
  const m=S.axes('ax',90,60,580,240,[0,2.4],[0,1.05],{title:'RBF kernel exp(−γ·distance²), γ = 1.5',xl:'distance between two points',yt:[[0,'0'],[0.5,'0.5'],[1,'1']]});S.curve('k',xs.map((d,i)=>m(d,ex[i])),{w:3.5})}),
 st("**Bochner's theorem.** Any such bump is an average of cosine waves whose frequencies follow a fixed distribution. For the RBF kernel that distribution is a bell curve with variance `2γ`. So: draw random frequencies `w` from it, plus a random shift `b` each.",['W = rng.normal(0.0, math.sqrt(2.0 * float(gamma)), size=(int(d), int(D)))','b = rng.uniform(0.0, 2.0 * math.pi, size=(int(D),))'],S=>{
  S.bars('h',80,300,cnt,{w:36,g:10,h:195,max:0.26,l:bins.map(String),t:v=>f(100*v,0)+'%',title:`1,024 sampled frequencies (standard deviation √(2γ) = ${f(Math.sqrt(2*g),2)})`,ty:44});S.text('x',377,342,'frequency w',{a:'middle',fs:12.5,c:INK2})}),
 st('**One random feature is one wave.** Feature `j` is `√(2/D) · cos(wⱼ·x + bⱼ)`. These are four of them, drawn without the scale factor. None looks anything like a kernel.',['return math.sqrt(2.0 / D) * np.cos(X @ W + b)'],S=>{
  const m=S.axes('ax',90,60,580,240,[0,2.4],[-1.15,1.15],{title:'Four random features',xl:'x',yt:[[-1,'−1'],[0,'0'],[1,'1']]});
  range(4).forEach(j=>S.curve('w'+j,xs.map(x=>m(x,Math.cos(W[j]*x+ph[j]))),{c:`var(--s${j+1})`,w:2.5}))}),
 st(`**Their dot product is the kernel.** Compute \`z(x) · z(x′)\` with \`D = ${D}\` features and compare it with the true bump. The typical error is **${f(rm,3)}**. ${D===16?'With 16 waves it is a rough sketch.':D===128?'Good enough for many tasks.':'The curves nearly coincide.'}`,['Z_tr = rff_transform(X_tr, W, b)','Z_te = rff_transform(X_te, W, b)'],S=>{
  const m=S.axes('ax',90,60,580,240,[0,2.4],[-0.5,1.4],{title:`Kernel vs random features (D = ${D})`,xl:'distance between two points',yt:[[0,'0'],[0.5,'0.5'],[1,'1']]});
  S.curve('k',xs.map((d,i)=>m(d,ex[i])),{c:INK2,w:3,dash:1});S.curve('a',xs.map((d,i)=>m(d,Math.max(-0.5,Math.min(1.4,ap[i])))),{c:S1,w:3});S.text('l1',660,82,'dashed: exact kernel',{a:'end',b:1,c:INK2,fs:13});S.text('l2',660,104,`solid: D = ${D} random waves`,{a:'end',b:1,c:S1,fs:13})}),
 st(`**Error shrinks like 1/√D.** Averaged over 24 random draws, going from 32 to 512 features (16×) cuts the error from ${f(errs[1],3)} to ${f(errs[5],3)}, a factor of **${f(errs[1]/errs[5],1)}**. Theory says √16 = 4.`,['D = W.shape[1]'],S=>{
  S.bars('e',90,300,errs,{w:58,g:26,h:205,l:Ds.map(String),t:v=>f(v,3),f:(_,i)=>Ds[i]===D?S3:S1,title:'Typical kernel error by number of features D',ty:44});S.text('x',370,342,'D',{a:'middle',b:1,c:INK2})},false,{q:{prompt:'You want the kernel error to be half of what it is now. How many random features do you need?',options:['About 4 times as many','About twice as many','About 16 times as many'],answer:0,why:'Error falls as `1/√D`, so halving it takes 2² = 4 times the features.'}}),
 st(`**What you save.** With ${commas(n)} training rows, the exact kernel matrix holds **${commas(kc/1e6)} million** numbers. The feature table at \`D = ${D}\` holds **${f(zc/1e6,2)} million**, and the linear solve is only ${D} × ${D}.`,['A = Z_tr.T @ Z_tr + float(lam) * np.eye(int(D), dtype=np.float64)','w = np.linalg.solve(A, Z_tr.T @ y_tr)'],S=>{
  S.box('k',90,80,230,230,{t:'n × n',f:mix(2,30),s:S2,fs:18,b:1});S.text('kt',90,58,`Exact kernel: ${commas(kc/1e6)} million numbers`,{b:1});const w=Math.max(4,230*D/n*4);S.box('z',450,80,w,230,{f:mix(3,60),s:S3});S.text('zt',400,58,`Random features: ${f(zc/1e6,2)} million numbers`,{b:1});
  S.text('zn',450+w+16,195,`n × D   (D = ${D})`,{b:1,fs:15});S.text('zz',400,332,'width drawn at 4× scale so it is visible',{fs:12.5,c:INK2})}),
 st('**Real digits.** Telling digits 0–4 from 5–9 in 64 dimensions, 32 random features reach 88.6% and 512 reach **97.5%**. The exact kernel gets 99.0%. Harder problems need more waves. (Numbers from this mission\'s experiment.)',['return Z_te @ w'],S=>{
  S.bars('a',90,300,[...acc,99],{w:62,g:24,h:205,max:100,l:[...Ds.slice(0,6).map(String),'exact'],t:v=>f(v,1),f:(_,i)=>i<6?S3:INK2,title:'Test accuracy (%) by D, real digits',ty:44});S.text('x',335,342,'random features D',{a:'middle',fs:12.5,c:INK2})})]}});

/* ---------- ml_d5_gp ---------- */
X('ml_d5_gp',{idea:'A Gaussian process treats the unknown curve itself as random. Condition on the readings you have and you get a prediction everywhere, with an honest statement of uncertainty that grows where data is missing.',
params:[{id:'ls',label:'Lengthscale (hours)',kind:'toggle',options:[1,5,24],default:5}],
build({ls}){
 /* 72 consecutive hours of real Washington DC temperature (UCI bike sharing), in °C */
 const temp=[21.3,20.5,19.7,18.9,18,18,17.2,16.4,17.2,18,20.5,21.3,23,23,24.6,25.4,25.4,26.2,27.1,26.2,26.2,24.6,22.1,22.1,21.3,21.3,21.3,20.5,21.3,20.5,19.7,18.9,18.9,19.7,19.7,21.3,22.1,23,24.6,25.4,25.4,26.2,27.1,26.2,25.4,23,22.1,22.1,20.5,18.9,18.9,18.9,18,18,17.2,17.2,18,18.9,19.7,20.5,22.1,23.8,23.8,25.4,25.4,26.2,26.2,26.2,25.4,24.6,24.6,23];
 const at=[1,4,7,10,13,16,19,22,26,50,53,57,61,65,69],y0=at.map(i=>temp[i]),n=at.length,mu=sum(y0)/n,sd=Math.sqrt(sum(y0.map(v=>(v-mu)**2))/n),y=y0.map(v=>(v-mu)/sd),nv=0.05;
 const post=l=>{const k=(a,b)=>Math.exp(-0.5*((a-b)/l)**2),K=at.map((a,i)=>at.map((b,j)=>k(a,b)+(i===j?nv:0))),L=chol(K),al=bwd(L,fwd(L,y));
  const m=[],s=[];for(let t=0;t<72;t++){const ks=at.map(a=>k(a,t)),v=fwd(L,ks);m.push(dot(ks,al));s.push(Math.sqrt(Math.max(0,1-dot(v,v))))}
  return{m,s,K,fit:-0.5*dot(y,al),cx:-sum(L.map((r,i)=>Math.log(r[i]))),c:-0.5*n*Math.log(2*Math.PI)}};
 const P=post(ls),hid=range(72).filter(i=>!at.includes(i)),cov=p=>100*hid.filter(i=>Math.abs((temp[i]-mu)/sd-p.m[i])<=2*Math.sqrt(p.s[i]**2+nv)).length/hid.length;
 const draws=range(3).map(q=>{const g=rng(31+q),tt=range(37).map(i=>i*2),L=chol(tt.map((a,i)=>tt.map((b,j)=>Math.exp(-0.5*((a-b)/ls)**2)+(i===j?1e-6:0)))),e=tt.map(()=>randn(g));return L.map(r=>dot(r,e))});
 const T=[1,5,24].map(post),ll=T.map(p=>p.fit+p.cx+p.c);
 const clip=v=>Math.max(8,Math.min(36,v)),frame=(S,t)=>S.axes('ax',70,55,620,250,[0,71],[8,36],{title:t,xl:'hour',yt:[[10,'10°'],[20,'20°'],[30,'30°']]});
 const dots=(S,m)=>at.forEach((h,i)=>{const[a,b]=m(h,y0[i]);S.dot('d'+i,a,b,6,{f:'var(--ink)'})});
 const real=(S,m)=>S.curve('real',temp.map((v,i)=>m(i,v)),{c:S3,w:2,dash:1});
 const band=(S,m)=>{const e=P.s.map(s=>2*Math.sqrt(s*s+nv));S.curve('band',[...P.m.map((v,i)=>m(i,clip(mu+sd*(v+e[i])))),...range(72).reverse().map(i=>m(i,clip(mu+sd*(P.m[i]-e[i]))))],{c:'none',w:0,fill:mix(1,22)})};
 const gs=['1','2','3','4','5','6','8','12','18','24'],lm=[-76.2,-68.6,-64.7,-61.8,-61.9,-66.4,-87.3,-193.5,-343.5,-362.9],cv=[100,100,98,97,95,93,90,64,32,31];
 return[
 st('**Fifteen readings, three days.** Real hourly temperatures from Washington DC, with a day hidden in the middle as if the sensor had failed. What was the temperature in between, and how sure can we be?',['return mu, np.maximum(var, 0.0)'],S=>{const m=frame(S,'Temperature readings (°C)');const a=m(27,8)[0],b=m(49,8)[0];S.box('gap',a,55,b-a,250,{f:mix(2,12),r:0});S.text('gt',(a+b)/2,75,'no readings',{a:'middle',fs:13,c:INK2});dots(S,m)}),
 st(`**Before any data: random curves.** A GP says nearby values are correlated, by \`exp(−(a−b)² / 2ℓ²)\`. These three curves are drawn from that belief at \`ℓ = ${ls}\` h, one point every 2 hours. ${ls===1?'They change direction every couple of hours.':ls===5?'They rise and fall within a day.':'They drift over days.'} The lengthscale is what you are assuming about smoothness.`,['return variance * np.exp(-0.5 * pairwise_sq_dists(X1, X2) / lengthscale**2)'],S=>{
  const m=S.axes('ax',70,55,620,250,[0,72],[-3.4,3.4],{title:`Three curves drawn from the prior (ℓ = ${ls} h)`,xl:'hour',yt:[[-2,'−2σ'],[0,'mean'],[2,'+2σ']]});draws.forEach((d,q)=>S.curve('c'+q,d.map((v,i)=>m(i*2,Math.max(-3.4,Math.min(3.4,v)))),{c:`var(--s${q+1})`,w:2.5}))}),
 st(`**Who informs whom.** The kernel matrix for the first eight readings, taken 3 hours apart. At \`ℓ = ${ls}\` h, neighbors correlate at **${f(P.K[0][1],2)}**. The diagonal gets extra \`noise_var\` because each reading is imperfect.`,['L = np.linalg.cholesky(K + (noise_var + 1e-8) * np.eye(len(X_tr)))'],S=>{
  S.mat('k',170,80,P.K.slice(0,8).map(r=>r.slice(0,8)),{cw:48,ch:29,max:1.05,t:v=>f(v,2),rl:at.slice(0,8).map(h=>'hour '+h),title:`Covariance of readings (ℓ = ${ls} h)`})}),
 st(`**Condition on the readings.** Keep only the curves that pass near the dots. Their average is the prediction (blue). The dashed line is what really happened. ${ls===24?'The model is too stiff to follow a daily cycle.':ls===1?'Between dots it falls back to the average almost at once.':'It follows the days and relaxes toward the average in the gap.'}`,['alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_tr))','mu = K_s.T @ alpha'],S=>{const m=frame(S,`Posterior mean (ℓ = ${ls} h)`);real(S,m);S.curve('mu',P.m.map((v,i)=>m(i,clip(mu+sd*v))),{w:3.5});dots(S,m);S.text('l1',690,72,'dashed: actual temperature',{a:'end',b:1,fs:13,c:GOOD})}),
 st(`**Now the uncertainty.** The band is ±2σ. It should contain about 95% of the hidden hours; here it holds **${f(cov(P),0)}%**. ${ls===24?'Narrow and wrong: a bad lengthscale is also wrong about its own certainty.':ls===1?'It covers a lot because it is wide nearly everywhere, which is not very useful.':'It pinches at each reading and swells across the gap.'}`,['v = np.linalg.solve(L, K_s)','var = variance - np.sum(v * v, axis=0)'],S=>{const m=frame(S,`Posterior mean ± 2σ (ℓ = ${ls} h)`);band(S,m);real(S,m);S.curve('mu',P.m.map((v,i)=>m(i,clip(mu+sd*v))),{w:3.5});dots(S,m)},false,{q:{prompt:'With a well-chosen lengthscale, why does the band get wide in the middle of the gap?',options:['No reading there is within a few lengthscales, so the model returns to its prior uncertainty','Temperatures really were more variable in those hours','The Cholesky solve loses precision far from the data'],answer:0,why:'The variance is the prior variance minus what the readings explain. Far from every reading, they explain nothing.'}}),
 st(`**Choosing ℓ without a validation set.** The log marginal likelihood adds a *fit* term and a *simplicity* term. At 24 h the curve is simple but fits these 15 readings badly. The totals are ${ll.map((v,i)=>`${f(v,1)} (${[1,5,24][i]} h)`).join(', ')}, so **${[1,5,24][ll.indexOf(Math.max(...ll))]} h** wins.`,['data_fit = -0.5 * float(np.dot(y_tr, alpha))','complexity = -float(np.sum(np.log(np.diag(L))))'],S=>{const mx=Math.max(...T.map(p=>Math.abs(p.fit)),...T.map(p=>Math.abs(p.cx)));
  S.bars('a',90,180,T.map(p=>p.fit),{w:70,g:26,h:110,max:mx,n:1,f:(_,i)=>[1,5,24][i]===ls?S2:mix(2,50),t:v=>f(v,1),title:'Fit (closer to 0 is better)',ty:60,l:['1 h','5 h','24 h'],ly:-14});
  S.bars('b',430,180,T.map(p=>p.cx),{w:70,g:26,h:110,max:mx,f:(_,i)=>[1,5,24][i]===ls?S1:mix(1,50),t:v=>f(v,1),title:'Simplicity (higher is better)',ty:60});
  ['1 h','5 h','24 h'].forEach((t,i)=>S.text('bl'+i,430+i*96+35,214,t,{a:'middle',fs:12.5,c:INK2}))}),
 st('**The full experiment.** With 60 readings over ten days, the likelihood peaks at **4 h**, where the 2σ band covers 97% of hidden hours. At 24 h it covers only **31%**. The likelihood never saw the hidden values. (Numbers from this mission\'s experiment.)',['return data_fit + complexity - 0.5 * n * math.log(2.0 * math.pi)'],S=>{
  const m=S.axes('ax',80,60,270,230,[0,9],[-380,-40],{title:'Log marginal likelihood',yt:[[-350,'−350'],[-200,'−200'],[-60,'−60']]});S.curve('l',lm.map((v,i)=>m(i,v)),{w:3});const p=m(3,lm[3]);S.dot('pk',p[0],p[1],7,{f:S3});
  const q=S.axes('ay',430,60,270,230,[0,9],[0,105],{title:'Hidden hours inside 2σ band (%)',yt:[[0,'0'],[50,'50'],[95,'95']]});S.curve('c',cv.map((v,i)=>q(i,v)),{c:S2,w:3});const u=q(0,95),v=q(9,95);S.line('n',u[0],u[1],v[0],v[1],{c:INK2,dash:1});
  [0,3,6,9].forEach(i=>{S.text('x'+i,m(i,-380)[0],306,gs[i],{a:'middle',fs:12,c:INK2});S.text('y'+i,q(i,0)[0],306,gs[i],{a:'middle',fs:12,c:INK2})});S.text('xl',215,330,'lengthscale (hours)',{a:'middle',fs:12.5,c:INK2});S.text('yl',565,330,'lengthscale (hours)',{a:'middle',fs:12.5,c:INK2})})]}});

/* ---------- ml_d6_incident ---------- */
X('ml_d6_incident',{idea:'A distance adds up differences across columns, so the column with the biggest units decides who is close. Check the units before trusting any kernel or neighbor.',
params:[{id:'units',label:'Tumour measurements',kind:'toggle',options:['raw','standardized'],default:'raw'}],
build({units}){
 /* six real tumours: mean area, smoothness, concave points. mean and sd from the 300 training tumours */
 const raw=[[633,.0982,.056],[1174,.101,.1021],[1347,.1099,.1474],[747.2,.1043,.0621],[651.9,.1132,.0706],[412.6,.0898,.0335]],mn=[653.5,.09625,.04812],sd=[353.5,.0134,.0368];
 const nm=['M1','M2','M3','B1','B2','B3'],std=raw.map(r=>r.map((v,j)=>(v-mn[j])/sd[j])),U=units==='raw'?raw:std,isRaw=units==='raw';
 const parts=range(3).map(j=>(U[1][j]-U[3][j])**2),tot=sum(parts),K=U.map(a=>U.map(b=>Math.exp(-d2(a,b)/3)));
 const off=sum(K.flatMap((r,i)=>r.filter((_,j)=>j!==i)))/30;
 const fmt=v=>v>=1000?commas(v):v>=0.01?f(v,2):v.toFixed(6);
 return[
 st('**The report.** The tumour classifier is perfect on the 300 patients it trained on. On 269 new patients it scores **61.7%**, exactly what you get by always answering "benign". It has learned nothing that transfers.',['return np.where(scores >= 0.0, 1, -1)'],S=>{
  S.bars('a',170,300,[100,61.7,61.7],{w:100,g:60,h:200,max:100,f:(_,i)=>[S1,BAD,INK2][i],t:v=>f(v,1)+'%',l:['training patients','new patients','always "benign"'],title:'Accuracy of this code (real breast cancer data)',ty:50})},true),
 st(`**Measure one distance.** Two real tumours, three of their 30 measurements, **${units}** values. ${isRaw?'Area is in the hundreds, smoothness around 0.1. Area supplies practically the whole squared distance.':'After standardizing, each column is counted in its own standard deviations, and all three can contribute.'} Flip the toggle to compare.`,['prep = lambda A: np.asarray(A, dtype=np.float64)'],S=>{
  S.mat('v',200,95,[U[1],U[3],parts],{cw:140,ch:38,fs:14,t:(v,i)=>i<2?(isRaw?String(v):f(v,2)):fmt(v),f:(v,i,j)=>i<2?'var(--surface2)':heat(v/tot,1,2),cl:['area','smoothness','concave points'],rl:['malignant tumour','benign tumour','squared difference']});
  S.text('t',200,38,`Two real tumours, ${units} units`,{b:1});S.text('s',200,260,`squared distance = ${fmt(tot)}`,{b:1,fs:16});S.text('p',200,292,`share from area: ${f(100*parts[0]/tot,isRaw?2:0)}%`,{b:1,fs:16,c:isRaw?BAD:GOOD})},true),
 st(`**What the kernel sees.** Similarity is \`exp(−γ · squared distance)\`, with \`γ = 1/3\` for these three columns. With ${units} values the average similarity between different tumours is **${f(off,2)}**. ${isRaw?'The matrix is the identity: every tumour recognizes only itself.':'Now tumours resemble each other to different degrees, so there is something to learn.'}`,['K = np.exp(-gamma * pairwise_sq_dists(Z, Z))'],S=>{
  S.mat('k',150,90,K,{cw:62,ch:36,max:1,t:v=>f(v,2),f:v=>heat(v,1,3),rl:nm,cl:nm,title:'Kernel between six real tumours (M malignant, B benign)'})},true,{q:{prompt:'If the kernel matrix is the identity, why is training accuracy still 100%?',options:['Each training row matches itself with similarity 1, so its own label is simply looked up','The classes are perfectly separable by area','The ridge penalty forces a perfect fit'],answer:0,why:'With `K = I`, the score of a training row depends on its own label only. A new row matches nobody and gets the default answer.'}}),
 st('**The fix.** Learn each column\'s mean and standard deviation from the training rows, and apply the same transform to training *and* new rows inside `predict`. Accuracy on new patients goes from 61.7% to **96.7%**.',['mean, std = standardize_fit(X_tr)','prep = lambda A: standardize_apply(np.asarray(A, dtype=np.float64), mean, std)'],S=>{
  S.bars('a',170,300,[61.7,96.7],{w:120,g:100,h:200,max:100,f:(_,i)=>i?S3:BAD,t:v=>f(v,1)+'%',l:['raw units','standardized'],title:'Accuracy on 269 new patients',ty:50})}),
 st('**The same bug, better hidden.** The wine sorter measures raw distances too. Sulfur dioxide, which supplies 91% of the raw spread, happens to be a decent clue to color, so accuracy still looks fine at 92.5%. Standardizing cuts the error from **7.5%** to **0.75%**.',['nearest = np.argsort(pairwise_sq_dists(X_te, X_tr), axis=1, kind="stable")[:, :k]'],S=>{
  S.bars('a',170,300,[7.5,0.75],{w:120,g:100,h:200,max:8,f:(_,i)=>i?S3:BAD,t:v=>f(v,2)+'%',l:['this code','healthy pipeline'],title:'5-NN error: red or white wine? (1,200 real wines)',ty:50})},true),
 st('**The overconfident forecaster.** The Gaussian process accepts `noise_var` and never uses it. It must then pass exactly through every noisy reading, which makes it swing far outside the data in between. In the demand forecast that means a test error of **more than 100** against **3.5** √rentals.',['A += noise_var * np.eye(len(X_tr))'],S=>{
  const g=rng(4),xs=range(14).map(i=>i*0.72+0.25*g()),ys=xs.map(x=>Math.sin(x*0.7)+0.45*randn(g)),k=(a,b)=>Math.exp(-0.5*((a-b)/1.7)**2);
  const run=nv=>{const al=cholSolve(xs.map((a,i)=>xs.map((b,j)=>k(a,b)+(i===j?nv+1e-9:0))),ys);return range(96).map(i=>[i*0.1,dot(xs.map(x=>k(x,i*0.1)),al)])};
  const m=S.axes('ax',80,60,600,250,[0,9.6],[-4,4],{title:'Toy data: the same readings, with and without the noise term',yt:[[-2,'−2'],[0,'0'],[2,'2']]});const cl=v=>Math.max(-4,Math.min(4,v));
  S.curve('bad',run(0).map(([x,v])=>m(x,cl(v))),{c:BAD,w:2.5});S.curve('ok',run(0.2).map(([x,v])=>m(x,cl(v))),{c:S3,w:3.5});xs.forEach((x,i)=>{const[a,b]=m(x,cl(ys[i]));S.dot('d'+i,a,b,5,{f:'var(--ink)'})});
  S.text('l1',80,336,'red: noise_var ignored',{b:1,fs:13,c:BAD});S.text('l2',300,336,'green: noise_var on the diagonal',{b:1,fs:13,c:GOOD})})]}});
})();
