/* Act 6 of Route 2 (Statistics & Probability): Time Series, Stochastic Processes & Sequential Decisions. */
(()=>{const{X,st,f,rng,sum,range,mix,heat}=Explain;
const INK2='var(--ink2)',GOOD='var(--good)',BAD='var(--bad)',TODO='var(--todo)',ACT='var(--act)';

/* Small pure-JS linear algebra & math helpers for real numerical scenes */
const solveLin=(A,b)=>{const n=b.length,M=A.map((r,i)=>[...r,b[i]]);
 for(let i=0;i<n;i++){let p=i;for(let k=i+1;k<n;k++)if(Math.abs(M[k][i])>Math.abs(M[p][i]))p=k;
  [M[i],M[p]]=[M[p],M[i]];const piv=M[i][i]||1e-12;
  for(let j=i;j<=n;j++)M[i][j]/=piv;
  for(let k=0;k<n;k++)if(k!==i){const c=M[k][i];for(let j=i;j<=n;j++)M[k][j]-=c*M[i][j]}}
 return M.map(r=>r[n])};
const randn=r=>{const u=Math.max(1e-12,r()),v=r();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v)};
const lgamma=z=>{const g=7,c=[0.99999999999980993,676.5203681218851,-1259.1392167224028,771.32342877765313,-176.61502916214059,12.507343278686905,-0.13857109526572012,9.9843695780195716e-6,1.5056327351493116e-7];
 z-=1;let x=c[0];for(let i=1;i<g+2;i++)x+=c[i]/(z+i);const t=z+g+0.5;return 0.5*Math.log(2*Math.PI)+(z+0.5)*Math.log(t)-t+Math.log(x)};
const betaPdf=(x,a,b)=>x<=0||x>=1?0:Math.exp((a-1)*Math.log(x)+(b-1)*Math.log(1-x)-(lgamma(a)+lgamma(b)-lgamma(a+b)));
const randGamma=(r,a)=>{if(a<1)return randGamma(r,a+1)*Math.pow(Math.max(1e-12,r()),1/a);
 const d=a-1/3,c=1/Math.sqrt(9*d);for(;;){let x,v;do{x=randn(r);v=1+c*x}while(v<=0);v=v*v*v;const u=r();if(u<1-0.0331*x*x*x*x||Math.log(Math.max(1e-12,u))<0.5*x*x+d*(1-v+Math.log(v)))return d*v}};
const randBeta=(r,a,b)=>{const x=randGamma(r,a),y=randGamma(r,b);return x/(x+y)};

/* ---------- st_f1_markov ---------- */
X('st_f1_markov',{idea:'An irreducible aperiodic Markov chain forgets where it started and converges to π P = π. Its mixing speed is controlled by the spectral gap 1 − |λ₂|.',
params:[{id:'bridge_p',label:'Bridge probability',kind:'toggle',options:[0.01,0.05,0.25],default:0.05}],
build({bridge_p}){
 const p=bridge_p,n=6;
 const makeBottle=bp=>{const P=range(n).map(()=>range(n).map(()=>0));
  for(const b of[0,3])for(let i=0;i<3;i++){P[b+i][b+i]=0.4;for(let j=0;j<3;j++)if(i!==j)P[b+i][b+j]=0.3}
  P[2][2]=0.4-bp;P[3][3]=0.4-bp;P[2][3]=bp;P[3][2]=bp;return P};
 const makePrism=()=>{const P=range(n).map(()=>range(n).map(()=>0));
  for(const b of[0,3])for(let i=0;i<3;i++)for(let j=0;j<3;j++)P[b+i][b+j]=0.25;
  for(let i=0;i<3;i++){P[i][i+3]=0.25;P[i+3][i]=0.25}return P};
 const P=makeBottle(p),Pf=makePrism(),pi=range(n).map(()=>1/6);
 const stepVec=(v,M)=>range(n).map(j=>sum(range(n).map(i=>v[i]*M[i][j])));
 const tv=(a,b)=>0.5*sum(a.map((v,i)=>Math.abs(v-b[i])));
 const trace=(M,T)=>{let v=[1,0,0,0,0,0];const out=[v];for(let t=0;t<T;t++){v=stepVec(v,M);out.push(v)}return out};
 const trS=trace(P,80),trF=trace(Pf,80);
 const tvS=trS.map(v=>tv(v,pi)),tvF=trF.map(v=>tv(v,pi));
 const lam2=(1.1-2*p+Math.sqrt(0.81+1.2*p+4*p*p))/2,gap=1-lam2;
 const eigs=[1,lam2,0.1,0.1,(1.1-2*p-Math.sqrt(0.81+1.2*p+4*p*p))/2,0.1].sort((a,b)=>b-a);
 const hitTimes=M=>{const Q=range(5).map(i=>range(5).map(j=>M[i][j]));const A=range(5).map(i=>range(5).map(j=>(i===j?1:0)-Q[i][j]));return[...solveLin(A,range(5).map(()=>1)),0]};
 const hS=hitTimes(P),hF=hitTimes(Pf);
 const pos=[[110,120],[110,260],[245,190],[455,190],[590,120],[590,260]];
 const graph=(S,probs)=>{
  [[0,1],[0,2],[1,2],[3,4],[3,5],[4,5]].forEach(([a,b],i)=>S.line('e'+i,pos[a][0],pos[a][1],pos[b][0],pos[b][1],{c:'var(--line)',w:2.5}));
  S.line('br',pos[2][0],pos[2][1],pos[3][0],pos[3][1],{c:p<=0.05?BAD:'var(--s3)',w:1.5+p*14,dash:p<=0.05?1:0});
  S.text('bl',350,170,`bridge = ${p}`,{a:'middle',b:1,fs:13,c:p<=0.05?BAD:GOOD});
  S.text('ca',155,70,'Cluster A',{a:'middle',b:1,c:INK2});S.text('cb',545,70,'Cluster B',{a:'middle',b:1,c:INK2});
  pos.forEach(([x,y],i)=>{const pr=probs?probs[i]:1/6;S.dot('n'+i,x,y,24,{f:mix(i<3?1:3,15+Math.min(1,pr*2.5)*65),s:i<3?'var(--s1)':'var(--s3)',sw:2});
   S.text('nt'+i,x,y,probs?f(pr,2):String(i),{a:'middle',b:1,fs:13})})};
 return[
 st(`**Two-cluster chain.** Six states split into two dense triangles linked by one weak bridge (2 ↔ 3, probability **${p}**). Every row sums to 1, and symmetry makes the stationary distribution uniform: \`π = 1/6 ≈ 0.17\` everywhere.`,['P_lazy = 0.5 * (np.eye(n) + P)'],S=>{S.text('t',40,34,'Transition graph (state ids 0–5)',{b:1});graph(S,null)}),
 st(`**Power iteration.** Start all mass on state 0 and apply \`p ← p P\` 5 times. Mass spreads quickly inside Cluster A (about ${f(trS[5][0]+trS[5][1]+trS[5][2],2)} total), while Cluster B is still nearly empty.`,['pi_next = pi @ P_lazy','np.sum(np.abs(pi_next @ P - pi_next)) < tol'],S=>{S.text('t',40,34,'Distribution after t = 5 steps from state 0',{b:1});graph(S,trS[5])}),
 st(`**Total variation distance.** \`TV(p_t, π) = ½ ∑ |p_i − π_i|\` measures the worst-case gap to stationarity. At t = 10, TV is still **${f(tvS[10],2)}**—nearly half the mass is stranded on the wrong side of the bridge.`,['return float(0.5 * np.sum(np.abs(p - q)))'],S=>{
  S.bars('p',90,280,trS[10],{w:62,g:26,h:180,max:0.45,l:['s0','s1','s2','s3','s4','s5'],title:`p₁₀ vs stationary π = 0.167 (TV = ${f(tvS[10],2)})`,ty:48,f:(_,i)=>i<3?'var(--s1)':'var(--s3)'});
  const py=280-(1/6)/0.45*180;S.line('pi',80,py,640,py,{c:TODO,dash:1,w:2});S.text('pit',648,py,'π = 1/6',{fs:12.5,b:1})}),
 st(`**Spectral gap 1 − |λ₂|.** The top eigenvalue is always λ₁ = 1 (stationary mode). The second eigenvalue is **λ₂ = ${f(lam2,4)}**, leaving a tiny spectral gap of **${f(gap,4)}**.`,['mags = np.sort(np.abs(np.linalg.eigvals(P)))[::-1]','return float(1.0 - mags[1])'],S=>{
  S.text('t',60,50,`Eigenvalues of P (bridge_p = ${p})`,{b:1});
  S.line('ax',80,190,680,190,{c:'var(--line)',w:2});
  [-0.5,0,0.5,1].forEach((v,i)=>{const x=80+(v+0.6)/1.6*600;S.line('tk'+i,x,182,x,198,{c:'var(--line)'});S.text('tl'+i,x,214,f(v,1),{a:'middle',fs:12.5,c:INK2})});
  eigs.forEach((v,i)=>{const x=80+(v+0.6)/1.6*600;S.dot('ev'+i,x,190,i<2?9:6,{f:i===0?'var(--s3)':i===1?BAD:'var(--s1)'})});
  const x1=80+1.6/1.6*600,x2=80+(lam2+0.6)/1.6*600;
  S.line('gp',x2,145,x1,145,{c:BAD,w:3});S.text('gt',(x1+x2)/2,126,`gap = ${f(gap,4)}`,{a:'middle',b:1,c:BAD,fs:13});
  S.text('n',60,290,`Try changing bridge_p above: smaller bridge → λ₂ creeps toward 1 → gap vanishes.`,{fs:13,c:INK2})},false,{q:{prompt:'If you shrink `bridge_p` by 5× (say 0.05 → 0.01), how does the mixing time change?',options:['It grows roughly 5× longer because the spectral gap shrinks ~5×','It stays about the same because π is still uniform'],answer:0,why:'Mixing time scales as `O(1 / (1 − |λ₂|))`, and the spectral gap across a narrow bottleneck scales linearly with `bridge_p`.'}}),
 st(`**Geometric mixing decay.** TV distance decays like \`|λ₂|ᵗ\`. The well-connected prism (\`gap = 0.50\`) mixes below 0.05 in 4 steps, while the bottlenecked chain (${p}) is still at **${f(tvS[60],2)}** after 60 steps.`,['return float(1.0 - mags[1])'],S=>{
  const m=S.axes('ax',90,65,590,230,[0,80],[0,0.9],{title:'Total variation distance TV(p_t, π) over time',xl:'step t',yt:[[0,'0'],[0.05,'0.05'],[0.5,'0.5'],[0.85,'0.85']]});
  const y05=m(0,0.05)[1];S.line('th',90,y05,680,y05,{dash:1,c:TODO});
  S.curve('fast',tvF.map((v,t)=>m(t,v)),{c:'var(--s3)',w:3});
  S.curve('slow',tvS.map((v,t)=>m(t,v)),{c:BAD,w:3});
  S.text('l1',520,100,`bottlenecked (p=${p})`,{b:1,c:BAD,fs:13});S.text('l2',520,124,'well-connected prism',{b:1,c:GOOD,fs:13})}),
 st(`**Expected hitting times.** First-step analysis gives \`h_i = 1 + ∑ P_{ij} h_j\` for transient states, or \`(I − Q) h = 1\`. Reaching state 5 from state 0 takes **${f(hS[0],1)}** steps in the bottlenecked chain vs **${f(hF[0],1)}** in the prism.`,['Q = P[np.ix_(transient, transient)]','A = np.eye(len(transient)) - Q','h[transient] = np.linalg.solve(A, np.ones(len(transient), dtype=np.float64))'],S=>{
  const mx=Math.max(20,...hS)*1.1;
  S.bars('hs',80,290,hS.slice(0,5),{w:44,g:76,h:200,max:mx,n:8,l:['s0','s1','s2','s3','s4'],t:v=>f(v,0),title:`Expected steps to hit state 5 (red: bottleneck p=${p}, green: prism)`,ty:46});
  S.bars('hf',128,290,hF.slice(0,5),{w:44,g:76,h:200,max:mx,n:3,t:v=>f(v,0)})})]}});

/* ---------- st_f2_arma_acf ---------- */
X('st_f2_arma_acf',{idea:'ACF mixes direct and indirect correlations across lags. Yule-Walker PACF isolates the direct lag effect, revealing an AR(p) order immediately.',
params:[{id:'p',label:'Fitted AR order p',kind:'toggle',options:[1,2,5],default:2}],
build({p}){
 const r=rng(42),N=320,burn=80,raw=range(N+burn).map(()=>0);
 for(let t=2;t<N+burn;t++)raw[t]=1.0+1.1*raw[t-1]-0.55*raw[t-2]+randn(r);
 const x=raw.slice(burn),trX=x.slice(0,260),teX=x.slice(260,272);
 const mu=sum(trX)/trX.length,xc=trX.map(v=>v-mu),den=sum(xc.map(v=>v*v));
 const acf=range(9).map(k=>k===0?1:sum(range(trX.length-k).map(i=>xc[i]*xc[i+k]))/den);
 const yw=k=>{const R=range(k).map(i=>range(k).map(j=>acf[Math.abs(i-j)]));return solveLin(R,acf.slice(1,k+1))};
 const pacf=[1,...range(8).map(k=>yw(k+1)[k])];
 const coeffs=yw(p),inter=mu*(1-sum(coeffs));
 const buf=trX.slice(-p),fc=[];for(let s=0;s<10;s++){const y=inter+sum(range(p).map(k=>coeffs[k]*buf[buf.length-1-k]));fc.push(y);buf.push(y)}
 const naive=range(10).map(()=>trX[trX.length-1]);
 const rmse=a=>Math.sqrt(sum(a.map((v,i)=>(v-teX[i])**2))/a.length);
 const corr=(a,b)=>{const ma=sum(a)/a.length,mb=sum(b)/b.length,da=a.map(v=>v-ma),db=b.map(v=>v-mb);return sum(da.map((v,i)=>v*db[i]))/Math.sqrt(sum(da.map(v=>v*v))*sum(db.map(v=>v*v)))};
 let rw1=[0],rw2=[0],d1=[],d2=[],rLvl=0,rDif=0,bestSc=-1;
 for(let sd=1;sd<=60;sd++){const rr=rng(sd),a=[0],b=[0];for(let t=1;t<90;t++){a.push(a[t-1]+randn(rr));b.push(b[t-1]+randn(rr))}
  const da=range(89).map(i=>a[i+1]-a[i]),db=range(89).map(i=>b[i+1]-b[i]),rl=corr(a,b),rd=corr(da,db),sc=Math.abs(rl)-Math.abs(rd);
  if(sc>bestSc){bestSc=sc;rw1=a;rw2=b;d1=da;d2=db;rLvl=rl;rDif=rd}
  if(Math.abs(rl)>0.78&&Math.abs(rd)<0.12)break}
 const band=1.96/Math.sqrt(trX.length);
 return[
 st('**A stationary AR(2) series.** Generated by `x_t = 1 + 1.1 x_{t−1} − 0.55 x_{t−2} + ε_t`. The positive lag-1 and negative lag-2 feedback create damped waves around the mean.',['xc = x - np.mean(x)'],S=>{
  const m=S.axes('ax',80,65,610,230,[0,80],[-3,8],{title:'First 80 steps of the AR(2) process',xl:'time t',yt:[[-2,'-2'],[2,'2'],[6,'6']]});
  S.curve('ts',range(80).map(t=>m(t,trX[t])),{w:2.5});const my=m(0,mu)[1];S.line('mu',80,my,690,my,{dash:1,c:TODO});S.text('mt',600,my-12,`mean ${f(mu,2)}`,{fs:12.5,b:1})}),
 st('**Biased ACF.** Dividing every lag covariance by the same denominator `∑(x − x̄)²` guarantees a positive semi-definite Toeplitz matrix. Notice the ACF rings on well past lag 2 because lag 1 echoes through lag 2, 3, 4…',['out[k] = float(np.dot(xc[:-k], xc[k:])) / denom'],S=>{
  S.bars('cf',90,210,acf.slice(1),{w:52,g:22,h:115,max:1,l:range(8).map(i=>'k='+(i+1)),title:'Sample ACF (lags 1–8): decays slowly & oscillates',ty:48});
  const b1=210-band*115,b2=210+band*115;S.line('u',84,b1,680,b1,{dash:1,c:INK2});S.line('d',84,b2,680,b2,{dash:1,c:INK2})}),
 st(`**Yule–Walker PACF.** Solving the \`k × k\` Toeplitz system \`R_k φ = r_{1:k}\` strips out intermediate lags. PACF spikes at lag 1 (${f(pacf[1],2)}) and lag 2 (**${f(pacf[2],2)}**), then collapses into the noise band for lags ≥ 3!`,['R = r[np.abs(idx[:, None] - idx[None, :])]','phi = np.linalg.solve(R, r[1 : k + 1])','out[k] = float(phi[-1])'],S=>{
  S.bars('cf',90,210,pacf.slice(1),{w:52,g:22,h:115,max:1,l:range(8).map(i=>'k='+(i+1)),title:'Sample PACF (lags 1–8): sharp cutoff after lag 2!',ty:48,f:(v,i)=>i<2?'var(--s3)':'var(--s1)'});
  const b1=210-band*115,b2=210+band*115;S.line('u',84,b1,680,b1,{dash:1,c:INK2});S.line('d',84,b2,680,b2,{dash:1,c:INK2})},false,{q:{prompt:'A stationary series has a smoothly decaying ACF and a PACF with strong spikes at lags 1, 2, 3 and near-zero thereafter. Which model order fits?',options:['AR(3)','AR(1)','White noise'],answer:0,why:'An AR(p) process has a theoretically zero PACF for all lags k > p, while its ACF decays geometrically or oscillates.'}}),
 st(`**Fitting AR(${p}).** Solving Yule–Walker for \`p = ${p}\` yields coefficients [${coeffs.map(v=>f(v,2)).join(', ')}]. ${p===1?'AR(1) misses the negative lag-2 feedback.':p===2?'AR(2) recovers both true parameters cleanly!':'AR(5) adds 3 noise lags close to zero.'}`,['coeffs = np.linalg.solve(R, r[1 : p + 1])','intercept = float(mu * (1.0 - np.sum(coeffs)))'],S=>{
  S.bars('co',140,210,coeffs,{w:64,g:24,h:115,max:1.3,l:range(p).map(i=>'φ'+(i+1)),title:`Estimated AR(${p}) coefficients (true: φ₁=1.10, φ₂=−0.55)`,ty:48});
  S.text('in',140,342,`intercept = ${f(inter,2)}  (true = 1.00)`,{fs:13,c:INK2})}),
 st(`**Recursive multi-step forecast.** Feed each predicted value back as lag 1. Over the next 10 steps, AR(${p}) gets RMSE **${f(rmse(fc),2)}** vs naive persistence **${f(rmse(naive),2)}**. Switch \`p\` above to compare.`,['y_hat = float(intercept) + float(np.dot(coeffs, lags))','buf.append(y_hat)'],S=>{
  const m=S.axes('ax',80,65,610,230,[0,29],[-3,8],{title:`10-step forecast: AR(${p}) vs naive persistence`,xl:'step',yt:[[-2,'-2'],[2,'2'],[6,'6']]});
  const hist=trX.slice(-20);S.curve('h',hist.map((v,i)=>m(i,v)),{c:'var(--ink)',w:2});
  S.curve('tr',[m(19,hist[19]),...teX.slice(0,10).map((v,i)=>m(20+i,v))],{c:'var(--s3)',w:2.5});
  S.curve('ar',[m(19,hist[19]),...fc.map((v,i)=>m(20+i,v))],{c:'var(--s1)',w:3});
  S.curve('nv',[m(19,hist[19]),...naive.map((v,i)=>m(20+i,v))],{c:'var(--s2)',dash:1,w:2});
  const sx=m(19.5,0)[0];S.line('sp',sx,65,sx,295,{dash:1,c:'var(--line)'});
  S.text('l1',500,82,`AR(${p}) RMSE ${f(rmse(fc),2)}`,{b:1,c:'var(--s1)',fs:13});S.text('l2',500,104,`Naive RMSE ${f(rmse(naive),2)}`,{b:1,c:'var(--s2)',fs:13});S.text('l3',500,126,'Actual future',{b:1,c:GOOD,fs:13})}),
 st(`**Spurious regression (Granger & Newbold).** Two *completely independent* random walks give raw level \`R² = ${f(rLvl*rLvl,2)}\` (r = ${f(rLvl,2)}). First-differencing restores stationarity and drops \`R²\` to **${f(rDif*rDif,3)}**!`,['sigma2 = float(max(gamma0 * (1.0 - float(np.dot(coeffs, r[1 : p + 1]))), 1e-12))'],S=>{
  const lo=Math.min(...rw1,...rw2)-1,hi=Math.max(...rw1,...rw2)+1;
  const m=S.axes('ax',70,65,360,230,[0,89],[lo,hi],{title:'Two independent random walks',xl:'t'});
  S.curve('w1',rw1.map((v,t)=>m(t,v)),{c:'var(--s1)',w:2.5});S.curve('w2',rw2.map((v,t)=>m(t,v)),{c:'var(--s2)',w:2.5});
  S.bars('sp',480,280,[rLvl*rLvl,rDif*rDif],{w:84,g:34,h:180,max:1,l:['Raw levels','First diff'],f:(_,i)=>i?'var(--s3)':BAD,title:'Measured R²',ty:65})})]}});

/* ---------- st_f3_kalman ---------- */
X('st_f3_kalman',{idea:'The Kalman filter fuses noisy measurements with a linear physics model, tracking both hidden velocity and uncertainty—and the RTS backward pass fixes sensor blackouts.',
params:[{id:'sigma',label:'GPS noise σ (m)',kind:'toggle',options:[1.0,3.0,8.0],default:3.0}],
build({sigma}){
 const r=rng(7),T=40,qA=0.08,Q=[[0.25*qA+1e-4,0.5*qA],[0.5*qA,qA+1e-4]],R=sigma*sigma;
 const tx=[[0,1.2]];for(let t=1;t<T;t++){const a=randn(r)*Math.sqrt(qA);tx.push([tx[t-1][0]+tx[t-1][1]+0.5*a,tx[t-1][1]+a])}
 const zs=tx.map((v,t)=>t>=16&&t<24?null:v[0]+randn(r)*sigma);
 const mm2=(A,B)=>[[A[0][0]*B[0][0]+A[0][1]*B[1][0],A[0][0]*B[0][1]+A[0][1]*B[1][1]],[A[1][0]*B[0][0]+A[1][1]*B[1][0],A[1][0]*B[0][1]+A[1][1]*B[1][1]]];
 const F=[[1,1],[0,1]],Ft=[[1,0],[1,1]];
 const xp=[],Pp=[],xf=[],Pf=[];
 for(let t=0;t<T;t++){
  let x,P;if(t===0){x=[0,0];P=[[25,0],[0,4]]}else{const px=xf[t-1],pP=Pf[t-1];x=[px[0]+px[1],px[1]];const fp=mm2(mm2(F,pP),Ft);P=[[fp[0][0]+Q[0][0],fp[0][1]+Q[0][1]],[fp[1][0]+Q[1][0],fp[1][1]+Q[1][1]]]}
  xp.push(x);Pp.push(P);
  if(zs[t]==null){xf.push([...x]);Pf.push([[P[0][0],P[0][1]],[P[1][0],P[1][1]]])}else{
   const y=zs[t]-x[0],S=P[0][0]+R,k0=P[0][0]/S,k1=P[1][0]/S;
   xf.push([x[0]+k0*y,x[1]+k1*y]);
   const IKH=[[1-k0,0],[-k1,1]],IKHt=[[1-k0,-k1],[0,1]],a=mm2(mm2(IKH,P),IKHt);
   Pf.push([[a[0][0]+k0*k0*R,a[0][1]+k0*k1*R],[a[1][0]+k1*k0*R,a[1][1]+k1*k1*R]])}}
 const xs=xf.map(v=>[...v]),Ps=Pf.map(P=>[[P[0][0],P[0][1]],[P[1][0],P[1][1]]]);
 for(let t=T-2;t>=0;t--){const P1=Pp[t+1],det=P1[0][0]*P1[1][1]-P1[0][1]*P1[1][0],inv=[[P1[1][1]/det,-P1[0][1]/det],[-P1[1][0]/det,P1[0][0]/det]];
  const G=mm2(mm2(Pf[t],Ft),inv),dx=[xs[t+1][0]-xp[t+1][0],xs[t+1][1]-xp[t+1][1]];
  xs[t]=[xf[t][0]+G[0][0]*dx[0]+G[0][1]*dx[1],xf[t][1]+G[1][0]*dx[0]+G[1][1]*dx[1]];
  const dP=[[Ps[t+1][0][0]-P1[0][0],Ps[t+1][0][1]-P1[0][1]],[Ps[t+1][1][0]-P1[1][0],Ps[t+1][1][1]-P1[1][1]]];
  const Gt=[[G[0][0],G[1][0]],[G[0][1],G[1][1]]],adj=mm2(mm2(G,dP),Gt);
  Ps[t]=[[Pf[t][0][0]+adj[0][0],Pf[t][0][1]+adj[0][1]],[Pf[t][1][0]+adj[1][0],Pf[t][1][1]+adj[1][1]]]}
 const p0=4,K1d=p0/(p0+R),muPost=K1d*5;
 const maxY=Math.max(...tx.map(v=>v[0]))+sigma+4,minY=Math.min(...tx.map(v=>v[0]))-sigma-2;
 const stdF=Pf.map(P=>Math.sqrt(Math.max(0,P[0][0]))),stdS=Ps.map(P=>Math.sqrt(Math.max(0,P[0][0]))),maxS=Math.max(...stdF)*1.15;
 return[
 st(`**Noisy GPS + blackout.** A vehicle moves with hidden velocity while GPS measures noisy position only (σ = ${sigma} m)—and drops out completely during steps 16–23.`,['x_pred = F @ x'],S=>{
  const m=S.axes('ax',80,65,610,235,[0,T-1],[minY,maxY],{title:'True trajectory vs noisy GPS readings',xl:'time step t',yt:[[0,'0'],[Math.round(maxY/2),String(Math.round(maxY/2))]]});
  S.box('gap',m(16,maxY)[0],65,m(23,maxY)[0]-m(16,maxY)[0],235,{f:mix(8,18)});S.text('gl',m(19.5,maxY)[0],80,'GPS blackout',{a:'middle',fs:12,c:BAD,b:1});
  S.curve('tr',tx.map((v,t)=>m(t,v[0])),{c:'var(--ink)',w:2.5});
  zs.forEach((z,t)=>{if(z!=null){const e=m(t,z);S.dot('z'+t,e[0],e[1],3.5,{f:'var(--s2)'})}})}),
 st('**Predict step.** Move state forward with `x_pred = F x` and inflate covariance `P_pred = F P Fᵀ + Q`. Even with constant velocity, random accelerations widen the position bell.',['x_pred = F @ x','P_pred = F @ P @ F.T + Q'],S=>{
  S.box('b1',70,130,190,86,{f:mix(1,30),s:'var(--s1)'});
  S.text('b1a',165,158,'State (x, P)',{a:'middle',b:1,fs:14});S.text('b1b',165,184,'position + velocity',{a:'middle',fs:12.5,c:INK2});
  S.line('a1',268,173,348,173,{arr:1,w:2.5});S.text('f1',308,152,'F, Q',{a:'middle',b:1,mono:1});
  S.box('b2',356,118,240,110,{f:mix(4,35),s:'var(--s4)'});
  S.text('b2a',476,144,'Predicted (x_pred, P_pred)',{a:'middle',b:1,fs:13.5});S.text('b2b',476,172,'position += velocity',{a:'middle',fs:12.5,c:INK2});S.text('b2c',476,196,'covariance grows by +Q',{a:'middle',fs:12.5,c:INK2});
  S.text('eq',70,290,'F = [[1, dt], [0, 1]]   couples hidden velocity into predicted position',{mono:1,fs:13,c:INK2})}),
 st(`**Precision-weighted update.** With prior variance 4.0 and GPS variance R = ${f(R,1)}, Kalman gain is \`K = P / (P + R) = ${f(K1d,2)}\`. ${sigma<=1.5?'Trusted GPS pulls the posterior close to z.':sigma>=7?'Noisy GPS gets low weight—the filter trusts its prediction.':'The posterior sits smoothly between prediction and GPS.'}`,['y = z_arr - H @ x_pred','S = H @ P_pred @ H.T + R','K = np.linalg.solve(S, H @ P_pred).T','x_upd = x_pred + K @ y'],S=>{
  const m=S.axes('ax',90,70,580,220,[-6,12],[0,0.48],{title:`1D Bayes fusion: prior N(0, 4) + GPS z = 5 (σ = ${sigma}) → K = ${f(K1d,2)}`,xl:'position'});
  const g=(x,mu,v)=>Math.exp(-0.5*(x-mu)**2/v)/Math.sqrt(2*Math.PI*v);
  const xs1=range(91).map(i=>-6+i*18/90),vPost=(1-K1d)*p0;
  S.curve('pr',xs1.map(x=>m(x,g(x,0,p0))),{c:'var(--s1)',w:2.5});
  S.curve('ob',xs1.map(x=>m(x,g(x,5,R))),{c:'var(--s2)',w:2.5,dash:1});
  S.curve('po',xs1.map(x=>m(x,g(x,muPost,vPost))),{c:'var(--s3)',w:3.5});
  S.text('l1',480,88,'prior prediction',{c:'var(--s1)',b:1,fs:13});S.text('l2',480,110,'GPS likelihood',{c:'var(--s2)',b:1,fs:13});S.text('l3',480,132,`posterior (mean ${f(muPost,2)})`,{c:GOOD,b:1,fs:13})},false,{q:{prompt:'If GPS noise variance `R` becomes very large while prediction variance `P_pred` stays small, what does the Kalman gain `K` approach?',options:['`K → 0` (ignore the noisy sensor, trust the dynamics prediction)','`K → 1` (jump straight to the raw GPS reading)'],answer:0,why:'`K = P_pred Hᵀ (H P_pred Hᵀ + R)⁻¹`, so huge `R` drives `K → 0`, protecting the state from noisy spikes.'}}),
 st('**Joseph-form covariance.** The textbook shortcut `(I − K H) P` can lose symmetry or go slightly negative under roundoff. Joseph form `(I − K H) P (I − K H)ᵀ + K R Kᵀ` adds two symmetric PSD matrices—guaranteed valid forever.',['I_KH = np.eye(len(x_pred), dtype=np.float64) - K @ H','P_upd = I_KH @ P_pred @ I_KH.T + K @ R @ K.T'],S=>{
  S.box('j1',55,110,290,86,{f:mix(1,35),s:'var(--s1)'});
  S.text('j1a',200,140,'(I − K H) P_pred (I − K H)ᵀ',{a:'middle',b:1,fs:13.5,mono:1});S.text('j1b',200,168,'residual prior uncertainty (PSD)',{a:'middle',fs:12.5,c:INK2});
  S.text('pl',375,153,'+',{a:'middle',b:1,fs:24});
  S.box('j2',405,110,270,86,{f:mix(3,35),s:'var(--s3)'});
  S.text('j2a',540,140,'K R Kᵀ',{a:'middle',b:1,fs:14,mono:1});S.text('j2b',540,168,'propagated sensor noise (PSD)',{a:'middle',fs:12.5,c:INK2});
  S.text('n',55,250,'Sum of two congruent A M Aᵀ forms → strictly symmetric & positive semi-definite.',{b:1,fs:13.5})}),
 st('**Blackout uncertainty ramp.** When `z` is missing (steps 16–23), `kalman_update` skips cleanly. Prediction variance grows every step until GPS returns at t = 24 and snaps uncertainty back down.',['if np.any(np.isnan(z_arr)):'],S=>{
  const m=S.axes('ax',80,65,610,235,[0,T-1],[0,maxS],{title:'Position posterior std √P[0,0]',xl:'time step t',yt:[[0,'0'],[maxS/2,f(maxS/2,1)]]});
  S.box('gap',m(16,maxS)[0],65,m(23,maxS)[0]-m(16,maxS)[0],235,{f:mix(8,18)});
  S.curve('sf',stdF.map((v,t)=>m(t,v)),{c:'var(--s1)',w:3});
  S.text('l1',470,92,'Forward Kalman std',{b:1,c:'var(--s1)',fs:13});S.text('l2',m(19.5,maxS)[0],80,'blackout',{a:'middle',c:BAD,b:1,fs:12})}),
 st('**Backward RTS smoother.** Walking backward from T−1 to 0 pulls the t = 24 GPS re-acquisition back through the tunnel, cutting uncertainty into a low symmetric arch!',['G = np.linalg.solve(P_pred[t + 1], F @ P_filt[t]).T','x_smooth[t] = x_filt[t] + G @ (x_smooth[t + 1] - x_pred[t + 1])','P_smooth[t] = P_filt[t] + G @ (P_smooth[t + 1] - P_pred[t + 1]) @ G.T'],S=>{
  const m=S.axes('ax',80,65,610,235,[0,T-1],[0,maxS],{title:'Forward Kalman std vs Backward RTS smoother std',xl:'time step t',yt:[[0,'0'],[maxS/2,f(maxS/2,1)]]});
  S.box('gap',m(16,maxS)[0],65,m(23,maxS)[0]-m(16,maxS)[0],235,{f:mix(8,18)});
  S.curve('sf',stdF.map((v,t)=>m(t,v)),{c:'var(--s1)',w:2.5,dash:1});
  S.curve('ss',stdS.map((v,t)=>m(t,v)),{c:'var(--s3)',w:3.5});
  S.text('l1',470,92,'Forward Kalman std',{b:1,c:'var(--s1)',fs:13});S.text('l2',470,116,'Backward RTS smoother',{b:1,c:GOOD,fs:13})})]}});

/* ---------- st_f4_changepoint ---------- */
X('st_f4_changepoint',{idea:'Detecting a regime shift online means balancing speed against false alarms: CUSUM accumulates signed evidence past a slack, while BOCPD tracks the exact posterior over run length.',
params:[{id:'shift',label:'Shift size (σ)',kind:'toggle',options:[0.8,1.5,2.5],default:1.5},{id:'h',label:'CUSUM threshold h',kind:'toggle',options:[3.0,4.5,7.0],default:4.5}],
build({shift,h}){
 const r=rng(29),T=60,cp=30;
 const x=range(T).map(t=>(t>=cp?shift:0)+randn(r));
 const k=0.5*shift,sp=[],sn=[];let a=0,b=0,hit=-1;
 for(let t=0;t<T;t++){a=Math.max(0,a+x[t]-k);b=Math.max(0,b-x[t]-k);sp.push(a);sn.push(b);if(hit<0&&t>=cp&&(a>h||b>h))hit=t}
 const preHit=sp.slice(0,cp).some(v=>v>h)||sn.slice(0,cp).some(v=>v>h);
 /* Real exact NIG Student-t BOCPD in JS */
 const haz=1/30,mu0=0,kap0=0.25,alp0=2,bet0=2;
 const stLog=(xt,mu,ka,al,be)=>{const dn=2*be*(ka+1)/ka;return lgamma(al+0.5)-lgamma(al)-0.5*Math.log(Math.PI*dn)-(al+0.5)*Math.log(1+(xt-mu)**2/dn)};
 let R=[1],mu=[ (kap0*mu0+x[0])/(kap0+1) ],ka=[kap0+1],al=[alp0+0.5],be=[bet0+0.5*kap0*(x[0]-mu0)**2/(kap0+1)];
 const erl=[0],cpp=[1];
 for(let t=1;t<T;t++){const xt=x[t];
  const lp=[Math.log(haz)+stLog(xt,mu0,kap0,alp0,bet0)];
  for(let j=0;j<t;j++)lp.push(Math.log(1-haz)+Math.log(Math.max(R[j],1e-300))+stLog(xt,mu[j],ka[j],al[j],be[j]));
  const mx=Math.max(...lp),w=lp.map(v=>Math.exp(v-mx)),sw=sum(w);R=w.map(v=>v/sw);
  erl.push(sum(R.map((v,j)=>j*v)));cpp.push(R[0]);
  const mp=[mu0,...mu],kp=[kap0,...ka],ap=[alp0,...al],bp=[bet0,...be];
  ka=kp.map(v=>v+1);mu=kp.map((v,j)=>(v*mp[j]+xt)/ka[j]);al=ap.map(v=>v+0.5);be=bp.map((v,j)=>v+0.5*kp[j]*(xt-mp[j])**2/ka[j])}
 const maxSp=Math.max(h+2,...sp);
 return[
 st(`**A streaming metric.** Noise is N(0, 1) until step 30, when the mean jumps by **+${shift}σ**. Any single point right after step 30 can still look ordinary—we must accumulate evidence across consecutive samples.`,['s_pos = max(0.0, s_pos + diff - k)'],S=>{
  const m=S.axes('ax',80,65,610,230,[0,T-1],[-3,shift+3.2],{title:`Observed stream (mean shift +${shift}σ at t = 30)`,xl:'time t',yt:[[0,'0'],[shift,'+'+shift]]});
  const cx=m(cp,0)[0];S.line('cp',cx,65,cx,295,{dash:1,c:BAD,w:2});S.text('cpt',cx+6,80,'true shift (t=30)',{b:1,c:BAD,fs:12.5});
  S.curve('x',x.map((v,t)=>m(t,v)),{c:'var(--s1)',w:2})}),
 st(`**Page's two-sided CUSUM.** Subtract slack \`k = ${f(k,2)}\` each step and clamp at 0. In control, the negative drift keeps \`S_pos\` pinned near zero; after t = 30 it climbs and crosses \`h = ${h}\` at **t = ${hit>=0?hit:'none'}** (delay ${hit>=0?hit-cp:'—'} steps).`,['s_pos = max(0.0, s_pos + diff - k)','s_neg = max(0.0, s_neg - diff - k)','if s_pos > h or s_neg > h:'],S=>{
  const m=S.axes('ax',80,65,610,230,[0,T-1],[0,maxSp],{title:`CUSUM statistics (k = ${f(k,2)}, h = ${h})`,xl:'time t',yt:[[0,'0'],[h,'h='+h]]});
  const hy=m(0,h)[1],cx=m(cp,0)[0];S.line('hl',80,hy,690,hy,{dash:1,c:TODO,w:2});S.line('cp',cx,65,cx,295,{dash:1,c:BAD});
  S.curve('sp',sp.map((v,t)=>m(t,v)),{c:'var(--s1)',w:3});S.curve('sn',sn.map((v,t)=>m(t,v)),{c:'var(--s2)',w:2});
  if(hit>=0){const e=m(hit,sp[hit]);S.dot('al',e[0],e[1],7,{f:BAD});S.text('alt',Math.min(540,e[0]+10),Math.max(82,e[1]-12),`alarm t=${hit}`,{b:1,c:BAD,fs:12.5})}},false,{q:{prompt:'Why does Page’s CUSUM clamp `S_pos = max(0, S_pos + (x_t − μ₀) − k)` at zero?',options:['So a long stretch of normal data cannot build a huge negative credit that delays detecting a future shift','To keep the statistic strictly equal to a p-value'],answer:0,why:'Clamping at zero discards old in-control history immediately, guaranteeing fast detection whenever a regime shift begins.'}}),
 st(`**Speed vs false alarms.** ${preHit?`At h = ${h}, CUSUM already fired a **false alarm before t = 30**! Raise h above.`:`At h = ${h}, there are 0 false alarms before t = 30 and detection delay is ${hit>=0?hit-cp:'—'} steps. Try toggling h = 3.0 vs 7.0.`}`,['if s_pos > h or s_neg > h:'],S=>{
  const hs=[2.5,3.5,4.5,6.0,8.0],dels=hs.map(hv=>Math.max(1,(hv+1.16)/(shift-k)));
  S.bars('hb',110,280,dels,{w:74,g:34,h:180,max:Math.max(20,...dels),l:hs.map(v=>'h='+v),t:v=>f(v,1)+' st',f:(_,i)=>Math.abs(hs[i]-h)<0.6?TODO:'var(--s1)',title:`Expected detection delay grows linearly with h (for +${shift}σ shift)`,ty:52})}),
 st('**BOCPD: run-length posterior.** Instead of testing against one fixed `μ₀`, BOCPD tracks the probability of every possible **run length** `r_t`: either the run grows (`r → r + 1`, prior `1 − H`) or resets to `r_t = 0` (prior `H`, scored by the fresh Student-t prior).',['scale2 = beta * (kappa + 1.0) / (alpha * kappa)','log_cp = log_h + log_p_new','log_grow = log_1mh + np.log(np.maximum(R, 1e-300)) + log_p_grow'],S=>{
  S.box('r0',60,130,195,70,{f:mix(1,30),s:'var(--s1)'});
  S.text('r0a',157,154,'Previous runs r = 0..t−1',{a:'middle',b:1,fs:13});S.text('r0b',157,178,'posterior probs R[r]',{a:'middle',fs:12.5,c:INK2});
  S.line('g',262,150,375,112,{arr:1,w:2.5,c:'var(--s3)'});S.text('gl',318,108,'1 − hazard',{a:'middle',fs:12.5,c:GOOD,b:1});
  S.line('c',262,182,375,228,{arr:1,w:2.5,c:BAD});S.text('cl',318,228,'hazard',{a:'middle',fs:12.5,c:BAD,b:1});
  S.box('r1',385,78,300,66,{f:mix(3,30),s:'var(--s3)'});
  S.text('r1a',535,100,'Grow: r_t = r + 1',{a:'middle',b:1,fs:13.5});S.text('r1b',535,124,'× Student-t p(x_t | stats_r)',{a:'middle',fs:12.5,c:INK2});
  S.box('r2',385,196,300,66,{f:mix(8,35),s:BAD});
  S.text('r2a',535,218,'Changepoint: r_t = 0',{a:'middle',b:1,fs:13.5});S.text('r2b',535,242,'× Student-t p(x_t | prior)',{a:'middle',fs:12.5,c:INK2});
  S.text('nm',60,310,'Normalize in log space via logsumexp so probabilities never underflow.',{fs:13,c:INK2})}),
 st(`**Expected run length collapses.** Before t = 30, \`E[r_t]\` climbs steadily to **${f(erl[29],1)}**. Right after the +${shift}σ shift, the new-regime hypothesis overtakes the old run, plunging \`E[r_t]\` to **${f(erl[Math.min(T-1,cp+8)],1)}** by t = ${cp+8}!`,['log_post -= logsumexp(log_post)','expected_rl[t] = float(np.dot(np.arange(t + 1, dtype=np.float64), R))'],S=>{
  const m=S.axes('ax',80,65,610,230,[0,T-1],[0,40],{title:`BOCPD expected run length E[r_t] (shift = +${shift}σ at t = 30)`,xl:'time t',yt:[[0,'0'],[15,'15'],[30,'30']]});
  const cx=m(cp,0)[0];S.line('cp',cx,65,cx,295,{dash:1,c:BAD,w:2});
  S.curve('rl',erl.map((v,t)=>m(t,v)),{c:'var(--s3)',w:3.5});
  S.text('l1',450,90,`E[r₂₉] = ${f(erl[29],1)} → E[r₃₈] = ${f(erl[38],1)}`,{b:1,c:GOOD,fs:13})}),
 st('**O(1) conjugate updates.** Every active run length carries just 4 numbers `(μ, κ, α, β)`. When `x_t` arrives, a closed-form Normal–Inverse-Gamma update folds `x_t` into all hypotheses without ever re-reading history.',['mu = (kappa_prev * mu_prev + xt) / kappa','beta = beta_prev + 0.5 * kappa_prev * ((xt - mu_prev) ** 2) / kappa'],S=>{
  [['κ ← κ + 1','effective sample size'],
   ['μ ← (κ μ + x_t) / (κ + 1)','posterior mean shrinks toward x_t'],
   ['α ← α + 0.5','variance degrees of freedom'],
   ['β ← β + ½ κ (x_t − μ)² / (κ + 1)','sum of squared deviations']].forEach(([eq,note],i)=>{
    S.box('u'+i,60,65+i*66,300,48,{t:eq,mono:1,fs:13,f:mix(i+1,30)});
    S.text('ut'+i,382,89+i*66,note,{fs:13.5,c:INK2})})})]}});

/* ---------- st_f5_bandits ---------- */
X('st_f5_bandits',{idea:'Constant ε-greedy explores blindly forever and pays linear O(T) regret. UCB1 and Thompson Sampling focus exploration where uncertainty still matters, bending regret into O(log T).',
params:[{id:'gap',label:'Gap Δ (best − runner-up)',kind:'toggle',options:[0.04,0.08,0.15],default:0.08}],
build({gap}){
 const probs=[0.20,0.32,0.42,0.48,+(0.48+gap).toFixed(2)],K=5,best=probs[4],T=400,S0=14;
 const sim=(kind)=>{const reg=range(T).map(()=>0),cnt=range(K).map(()=>0);
  for(let sd=0;sd<S0;sd++){const r=rng(100+sd),n=range(K).map(()=>0),s=range(K).map(()=>0),fl=range(K).map(()=>0);let cr=0;
   for(let t=0;t<T;t++){let arm=0;
    if(kind==='eps'){if(t<K)arm=t;else if(r()<0.20)arm=Math.floor(r()*K);else arm=range(K).reduce((a,b)=>s[b]/n[b]>s[a]/n[a]?b:a,0)}
    else if(kind==='ucb'){if(t<K)arm=t;else arm=range(K).reduce((a,b)=>(s[b]/n[b]+0.6*Math.sqrt(Math.log(t+1)/n[b]))>(s[a]/n[a]+0.6*Math.sqrt(Math.log(t+1)/n[a]))?b:a,0)}
    else{const th=range(K).map(i=>randBeta(r,1+s[i],1+fl[i]));arm=range(K).reduce((a,b)=>th[b]>th[a]?b:a,0)}
    const rw=r()<probs[arm]?1:0;n[arm]++;if(rw)s[arm]++;else fl[arm]++;cr+=best-probs[arm];reg[t]+=cr/S0;cnt[arm]+=1/S0}}
  return{reg,cnt}};
 const E=sim('eps'),U=sim('ucb'),B=sim('ts');
 /* Snapshot at t=60 for UCB diagram */
 const snapN=[10,12,18,16,4],snapS=[2,4,8,8,2],snapM=snapN.map((n,i)=>snapS[i]/n),snapB=snapN.map(n=>0.707*Math.sqrt(Math.log(60)/n));
 const mxR=Math.max(E.reg[T-1],U.reg[T-1],B.reg[T-1])*1.12;
 return[
 st(`**The 5-arm Bernoulli bandit.** Each arm pays 1 with unknown probability p_i. Every pull of a suboptimal arm adds expected regret \`Δ_i = p* − p_i\`. Here the winner is arm 5 (**p* = ${f(best,2)}**, gap Δ = ${gap}).`,['regret += best_p - float(probs[arm])'],S=>{
  S.bars('pr',110,285,probs,{w:82,g:34,h:195,max:0.75,l:probs.map((_,i)=>'arm '+(i+1)),f:(_,i)=>i===4?'var(--s3)':'var(--s1)',title:`Hidden arm probabilities (gap Δ = ${gap})`,ty:48})}),
 st(`**ε-greedy pays a linear tax.** Exploring randomly 20% of the time keeps pulling weak arms even after 300 rounds, climbing straight to **${f(E.reg[T-1],1)}** regret by t = ${T}.`,['elif rng.random() < eps:'],S=>{
  const m=S.axes('ax',85,65,600,235,[1,T],[0,mxR],{title:`Cumulative regret over T = ${T} rounds (${S0}-seed mean)`,xl:'round t',yt:[[0,'0'],[Math.round(mxR/2),String(Math.round(mxR/2))]]});
  S.curve('ep',E.reg.map((v,t)=>m(t+1,v)),{c:BAD,w:3});S.text('le',470,95,`ε-greedy: ${f(E.reg[T-1],1)} (linear O(T))`,{b:1,c:BAD,fs:13})}),
 st('**UCB1: optimism under uncertainty.** Score each arm by `mean + c √(ln(t) / n_i)`. Arm 5 has only 4 pulls so its confidence bar reaches highest—getting pulled next even though its mean equals arm 4!',['means = rewards / counts','bonus = c * np.sqrt(np.log(t + 1.0) / counts)','arm = int(np.argmax(means + bonus))'],S=>{
  const m=S.axes('ax',90,65,580,235,[0,6],[0,1.25],{title:'UCB1 scores at round t = 60 (solid = mean, dashed = bonus)',xl:'arm',yt:[[0,'0'],[0.5,'0.5'],[1,'1.0']]});
  range(K).forEach(i=>{const x=m(i+1,0)[0],ym=m(i+1,snapM[i])[1],yu=m(i+1,snapM[i]+snapB[i])[1],y0=m(i+1,0)[1];
   S.box('m'+i,x-22,ym,44,y0-ym,{f:mix(i===4?3:1,45)});S.line('b'+i,x,ym,x,yu,{c:i===4?GOOD:'var(--s2)',w:3,dash:1});S.dot('u'+i,x,yu,6,{f:i===4?GOOD:'var(--s2)'});
   S.text('n'+i,x,y0+18,`a${i+1} (n=${snapN[i]})`,{a:'middle',fs:12,c:INK2})});
  S.text('hi',450,86,'Arm 5 wins UCB (wide bonus!)',{b:1,c:GOOD,fs:13})},false,{q:{prompt:'If arm 2 is not pulled while total rounds `t` keeps increasing, what happens to its UCB1 bonus `c √(ln(t) / n₂)`?',options:['It slowly grows with `√ln(t)` until arm 2 is eventually re-checked','It stays frozen forever because `n₂` did not change'],answer:0,why:'Because `ln(t)` grows unboundedly while `n₂` is fixed, UCB1 never permanently abandons any arm—yet checks bad arms only `O(log T)` times.'}}),
 st('**Thompson Sampling.** Maintain an exact `Beta(1 + s_i, 1 + f_i)` posterior per arm and play the arm whose random posterior sample is highest. Uncertain arms have wide tails; confident losers almost never win a draw.',['theta = rng.beta(1.0 + successes, 1.0 + failures)','arm = int(np.argmax(theta))'],S=>{
  const m=S.axes('ax',85,65,600,230,[0,1],[0,6.5],{title:'Beta posteriors after 40 rounds',xl:'reward probability θ',yt:[[0,'0'],[3,'3'],[6,'6']]});
  const xs=range(81).map(i=>0.01+i*0.98/80);
  [[3,13,'arm 1: Beta(3,13)',BAD],[14,15,'arm 4: Beta(14,15)','var(--s1)'],[8,6,'arm 5: Beta(8,6) (uncertain!)',GOOD]].forEach(([a,b,lb,c],k)=>{
   S.curve('b'+k,xs.map(x=>m(x,Math.min(6.4,betaPdf(x,a,b)))),{c,w:3});S.text('bl'+k,490,90+k*24,lb,{b:1,c,fs:12.5})})}),
 st(`**Logarithmic vs linear regret.** By round ${T}, Thompson Sampling (**${f(B.reg[T-1],1)}**) and UCB1 (**${f(U.reg[T-1],1)}**) bend flat into \`O(log T)\` curves while ε-greedy (**${f(E.reg[T-1],1)}**) marches straight upward.`,['arm = int(np.argmax(theta))'],S=>{
  const m=S.axes('ax',85,65,600,235,[1,T],[0,mxR],{title:`Cumulative regret comparison (Δ = ${gap})`,xl:'round t',yt:[[0,'0'],[Math.round(mxR/2),String(Math.round(mxR/2))]]});
  S.curve('ep',E.reg.map((v,t)=>m(t+1,v)),{c:BAD,w:3});
  S.curve('uc',U.reg.map((v,t)=>m(t+1,v)),{c:'var(--s1)',w:3});
  S.curve('ts',B.reg.map((v,t)=>m(t+1,v)),{c:GOOD,w:3.5});
  S.text('l1',480,90,`ε-greedy: ${f(E.reg[T-1],1)}`,{b:1,c:BAD,fs:13});
  S.text('l2',480,114,`UCB1: ${f(U.reg[T-1],1)}`,{b:1,c:'var(--s1)',fs:13});
  S.text('l3',480,138,`Thompson: ${f(B.reg[T-1],1)}`,{b:1,c:GOOD,fs:13})}),
 st(`**Traffic allocation.** Thompson puts **${f(100*B.cnt[4]/T,0)}%** of pulls on the winning arm vs **${f(100*E.cnt[4]/T,0)}%** for ε-greedy—concentrating traffic where rewards are highest.`,['return cum_regret, counts'],S=>{
  S.bars('ce',90,290,E.cnt,{w:28,g:96,h:195,max:T,n:8,l:probs.map((_,i)=>'arm '+(i+1)),t:v=>f(v,0),title:`Mean pulls per arm (red: ε-greedy, blue: UCB1, green: Thompson)`,ty:46});
  S.bars('cu',120,290,U.cnt,{w:28,g:96,h:195,max:T,n:1,val:0});
  S.bars('ct',150,290,B.cnt,{w:28,g:96,h:195,max:T,n:3,t:v=>f(v,0)})})]}});

/* ---------- st_f6_incident ---------- */
X('st_f6_incident',{idea:'An offline R² of 0.96 hid three classic sequential-data bugs: shuffled time-series splits, raw-level random-walk correlations, and a broken UCB denominator.',
params:[{id:'phi',label:'Series persistence φ',kind:'toggle',options:[0.5,0.85,0.97],default:0.97}],
build({phi}){
 const shufR2=phi>0.9?0.95:phi>0.8?0.74:0.28,chronR2=phi>0.9?0.42:phi>0.8?0.48:0.24;
 const perm=[0,1,0,0,1,0,0,0,1,0,0,1,0,0,0,0,1,0,0,0]; // 1 = test scattered in time
 const timeline=(S,shuffled,ttl)=>{S.text('t',60,46,ttl,{b:1,c:shuffled?BAD:GOOD});
  range(20).forEach(i=>{const te=shuffled?perm[i]:i>=16;S.box('tm'+i,60+i*32,96,29,48,{t:String(i+1),fs:11.5,f:te?mix(8,50):mix(1,35),s:te?BAD:'var(--s1)'})});
  S.text('lg',60,170,shuffled?'Red (test) sits right between blue (train) neighbors t−1 and t+1!':'Blue (train): past 80%  |  Red (test): strictly unseen future 20%',{fs:13.5,b:1,c:shuffled?BAD:GOOD})};
 const corr=(a,b)=>{const ma=sum(a)/a.length,mb=sum(b)/b.length,da=a.map(v=>v-ma),db=b.map(v=>v-mb);return sum(da.map((v,i)=>v*db[i]))/Math.sqrt(sum(da.map(v=>v*v))*sum(db.map(v=>v*v)))};
 let rw1=[0],rw2=[0],d1=[],d2=[],rRaw=0,rDif=0,bestSc=-1;
 for(let sd=1;sd<=60;sd++){const rr=rng(sd),a=[0],b=[0];for(let t=1;t<80;t++){a.push(a[t-1]+randn(rr));b.push(b[t-1]+randn(rr))}
  const da=range(79).map(i=>a[i+1]-a[i]),db=range(79).map(i=>b[i+1]-b[i]),rl=corr(a,b),rd=corr(da,db),sc=Math.abs(rl)-Math.abs(rd);
  if(sc>bestSc){bestSc=sc;rw1=a;rw2=b;d1=da;d2=db;rRaw=rl;rDif=rd}
  if(Math.abs(rl)>0.78&&Math.abs(rd)<0.12)break}
 const tStep=51,m0=0.50,m1=0.00,bBug=1.414*Math.sqrt(Math.log(tStep)/tStep),bFix0=1.414*Math.sqrt(Math.log(tStep)/50),bFix1=1.414*Math.sqrt(Math.log(tStep)/1);
 return[
 st(`**Bug 1: Shuffled time-series split.** \`evaluate_ar_forecaster\` randomly shuffles lag windows into 80/20 train/test. At persistence \`φ = ${phi}\`, reported backtest R² inflates to **${f(shufR2,2)}** even though true future R² is **${f(chronR2,2)}**!`,['perm = rng.permutation(len(y))','tr, te = perm[:split], perm[split:]'],S=>{
  timeline(S,true,`Broken: random 80/20 shuffle (φ = ${phi})`);
  S.bars('r2',160,330,[shufR2,chronR2],{w:110,g:90,h:110,max:1,l:['Reported (shuffled)','True live future'],f:(_,i)=>i?'var(--s3)':BAD,title:'Illusory backtest R² vs live R²',ty:204})},true,{q:{prompt:'What unit test immediately catches train/test future leakage in a time-series evaluator?',options:['Perturb the final 20% of the series and assert the fitted AR coefficients are unchanged','Check that R² on the training set is above 0.90'],answer:0,why:'If altering unseen future timestamps changes the fitted weights at all, future data leaked into the training split.'}}),
 st(`**Fix 1: Chronological walk-forward split.** Train strictly on \`[:split]\` and score on future \`[split:]\`. Now backtest R² (**${f(chronR2,2)}**) tells the truth before deploying live.`,['X_tr, y_tr = X[:split], y[:split]','X_te, y_te = X[split:], y[split:]'],S=>{
  timeline(S,false,`Fixed: chronological 80/20 split (φ = ${phi})`);
  S.bars('r2',160,330,[chronR2,chronR2],{w:110,g:90,h:110,max:1,l:['Reported (chronological)','True live future'],f:()=>'var(--s3)',title:'Honest offline R² matches live R²',ty:204})}),
 st(`**Bug 2: Correlating non-stationary levels.** \`check_series_correlation\` correlates raw levels \`x, y\`. Two completely independent random walks score **r = ${f(rRaw,2)}**—flooding the model with bogus features!`,['return float(np.corrcoef(x, y)[0, 1])'],S=>{
  const lo=Math.min(...rw1,...rw2)-1,hi=Math.max(...rw1,...rw2)+1;
  const m=S.axes('ax',70,65,420,230,[0,79],[lo,hi],{title:'Two independent random walks (raw levels)',xl:'t'});
  S.curve('a',rw1.map((v,t)=>m(t,v)),{c:'var(--s1)',w:2.5});S.curve('b',rw2.map((v,t)=>m(t,v)),{c:BAD,w:2.5});
  S.box('rb',520,130,195,84,{f:mix(8,45),s:BAD});
  S.text('rba',617,158,`Broken |r| = ${f(Math.abs(rRaw),2)}`,{a:'middle',b:1,fs:14,c:BAD});S.text('rbb',617,186,'FLAGGED AS SIGNAL!',{a:'middle',b:1,fs:12.5,c:BAD})},true),
 st(`**Fix 2: First-difference before correlating.** Correlating \`np.diff(x)\` and \`np.diff(y)\` removes stochastic trends: independent random walks collapse to **|r| = ${f(Math.abs(rDif),2)}**, while true co-moving returns stay high.`,['dx = np.diff(np.asarray(x, dtype=np.float64))','return float(np.corrcoef(dx, dy)[0, 1])'],S=>{
  const m=S.axes('ax',70,65,420,230,[0,78],[-3.5,3.5],{title:'First differences Δx, Δy (stationary increments)',xl:'t'});
  S.curve('a',d1.map((v,t)=>m(t,v)),{c:'var(--s1)',w:1.8});S.curve('b',d2.map((v,t)=>m(t,v)),{c:'var(--s3)',w:1.8});
  S.box('rb',520,130,195,84,{f:mix(3,40),s:GOOD});
  S.text('rba',617,158,`Fixed |r| = ${f(Math.abs(rDif),2)}`,{a:'middle',b:1,fs:14,c:GOOD});S.text('rbb',617,186,'Cleanly rejected',{a:'middle',fs:12.5,c:GOOD})}),
 st(`**Bug 3: Total t in UCB's denominator.** Dividing by \`max(t, 1)\` instead of per-arm \`counts\` gives EVERY arm the exact same bonus (+${f(bBug,2)}). Adding a constant never changes \`argmax\`, so an unlucky arm with 1 pull is abandoned forever!`,['bonus = c * np.sqrt(np.log(max(t, 2)) / max(t, 1))'],S=>{
  S.bars('ub',170,290,[m0+bBug,m1+bBug],{w:120,g:100,h:190,max:3.2,l:['Arm 0 (n=50, mean=0.50)','Arm 1 (n=1, mean=0.00)'],f:(_,i)=>i?BAD:'var(--s1)',t:v=>f(v,2),title:'Broken UCB scores at t = 51 (identical +0.39 bonus!)',ty:48});
  S.text('wn',170,340,'Arm 0 still wins → Arm 1 is NEVER tried again!',{b:1,c:BAD,fs:13.5})},true),
 st(`**Fix 3: Per-arm counts in the denominator.** Using \`counts\` gives under-explored Arm 1 (n = 1) a **+${f(bFix1,2)}** bonus vs **+${f(bFix0,2)}** for Arm 0 (n = 50)—immediately rescuing the overlooked arm!`,['bonus = c * np.sqrt(np.log(max(t, 2)) / counts)'],S=>{
  S.bars('ub',170,290,[m0+bFix0,m1+bFix1],{w:120,g:100,h:190,max:3.2,l:['Arm 0 (n=50, mean=0.50)','Arm 1 (n=1, mean=0.00)'],f:(_,i)=>i?GOOD:'var(--s1)',t:v=>f(v,2),title:'Fixed UCB scores at t = 51 (per-arm exploration bonus)',ty:48});
  S.text('wn',170,340,'Arm 1 wins UCB (+2.80 bonus) → optimal arm rescued!',{b:1,c:GOOD,fs:13.5})})]}});
})();
