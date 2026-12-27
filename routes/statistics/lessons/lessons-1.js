/* Route 2 (Statistics & Probability) — Act 1: Probability, Distributions & Information. */
(()=>{const{X,st,f,rng,sum,range,mix,heat}=Explain;
const INK2='var(--ink2)',GOOD='var(--good)',BAD='var(--bad)',TODO='var(--todo)';
const erf=x=>{const s=x<0?-1:1,a=Math.abs(x),t=1/(1+0.3275911*a);return s*(1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t*Math.exp(-a*a))};
const ncdf=x=>0.5*(1+erf(x/Math.SQRT2)),npdf=(x,m=0,s=1)=>Math.exp(-0.5*((x-m)/s)**2)/(Math.sqrt(2*Math.PI)*s);
const sig=x=>x>=0?1/(1+Math.exp(-x)):Math.exp(x)/(1+Math.exp(x));

/* ---------- st_a1_bayes ---------- */
X('st_a1_bayes',{
 idea:'Bayes’ theorem turns a base rate and test accuracy into a posterior probability. Moving into log-odds space turns sequential evidence into simple addition that never underflows.',
 params:[
  {id:'prev',label:'Prevalence (%)',kind:'toggle',options:[0.5,2,10],default:0.5},
  {id:'fpr',label:'False-positive rate (%)',kind:'toggle',options:[1,5],default:1}
 ],
 build({prev,fpr}){
  const p=prev/100,sens=0.99,fpRate=fpr/100,N=10000;
  const sick=N*p,healthy=N-sick,tp=sick*sens,fp=healthy*fpRate;
  const ppv1=tp/(tp+fp),lr=sens/fpRate,lo0=Math.log(p/(1-p)),lo1=lo0+Math.log(lr),lo2=lo1+Math.log(lr),ppv2=sig(lo2);
  const posW=520,tpFrac=tp/(tp+fp);
  const mapLO=v=>90+(Math.max(-6,Math.min(6,v))+6)/12*580;
  const loLine=(S,vals,labels)=>{
   S.line('lo_ax',90,210,670,210,{c:'var(--line)',w:2});
   [-6,-4,-2,0,2,4,6].forEach((v,i)=>{const x=mapLO(v);S.line('lt'+i,x,204,x,216,{c:'var(--line)'});S.text('ll'+i,x,232,v,{a:'middle',fs:12,c:INK2})});
   S.text('lo_xl',670,254,'log-odds  log(p / (1 − p))',{a:'end',fs:12,c:INK2});
   vals.forEach((v,k)=>{const x=mapLO(v);S.dot('ld'+k,x,210,8,{f:k===vals.length-1?'var(--s1)':'var(--s3)'});S.text('lv'+k,x,182-k*26,labels[k],{a:'middle',fs:12.5,b:k===vals.length-1})});
   for(let k=0;k+1<vals.length;k++){const x1=mapLO(vals[k]),x2=mapLO(vals[k+1]);S.line('la'+k,x1+10,210-12-k*24,x2-10,210-12-k*24,{c:'var(--s2)',w:2.5,arr:1});S.text('lj'+k,(x1+x2)/2,196-12-k*24,`+log(${f(lr,1)}) = +${f(Math.log(lr),2)}`,{a:'middle',fs:12,c:'var(--s2)'})}
  };
  const gridRates=[0.02,0.05,0.10,0.15,0.25];
  const logL=gridRates.map(r=>35*Math.log(r)+315*Math.log(1-r));
  const mL=Math.max(...logL),ex=logL.map(v=>Math.exp(v-mL)),Z=sum(ex),post=ex.map(v=>v/Z);
  return[
   st(`**Base rate.** Start with 10,000 people at **${prev}% prevalence**. Only **${f(sick,0)}** actually have the condition; **${f(healthy,0)}** are healthy.`,['tp = p * sens','fp = (1.0 - p) * fpr'],S=>{
    S.text('h',60,48,`Population of 10,000 at ${prev}% prevalence`,{b:1});
    const sw=Math.max(18,Math.min(200,p*580));
    S.box('pop_s',60,96,sw,90,{f:mix(1,55),s:'var(--s1)',t:f(sick,0),fs:13});
    S.box('pop_h',60+sw+6,96,580-sw,90,{f:'var(--surface2)',s:'var(--line)',t:`${f(healthy,0)} healthy`,fs:14});
    S.text('ls',60,210,`Sick: ${f(sick,0)} (${prev}%)`,{fs:13,b:1,c:'var(--s1)'});
    S.text('lh',60,236,`Healthy: ${f(healthy,0)} (${f(100-prev,1)}%)`,{fs:13,c:INK2});
   }),
   st(`**Test counts.** Sensitivity is 99%, so **${f(tp,1)}** sick people test positive. False-positive rate is ${fpr}%, flagging **${f(fp,1)}** healthy people as positive too.`,['tp = p * sens','fp = (1.0 - p) * fpr'],S=>{
    S.text('h',60,48,`Who tests positive? (99% sens, ${fpr}% FPR)`,{b:1});
    S.bars('cnt',120,275,[tp,fp],{w:110,g:60,h:165,max:Math.max(tp,fp,1)*1.15,f:(_,i)=>i?'var(--s2)':'var(--s1)',t:v=>f(v,1),l:['True positives (TP)','False positives (FP)'],ly:20});
    S.text('note',460,150,`Even a rare ${fpr}% alarm`,{fs:13,c:INK2});
    S.text('note2',460,174,`multiplied by ${f(healthy,0)} healthy`,{fs:13,c:INK2});
    S.text('note3',460,198,`produces ${f(fp,1)} false positives.`,{fs:13,b:1,c:'var(--s2)'});
   }),
   st(`**Condition on +.** Throw away everyone who tested negative. Among all ${f(tp+fp,1)} positive screens, true cases are **${f(100*ppv1,1)}%** — that is the posterior PPV.`,['out = tp / (tp + fp)'],S=>{
    S.text('h',60,48,`Among positive tests only: PPV = ${f(100*ppv1,1)}%`,{b:1});
    const w1=Math.max(54,Math.min(posW-58,posW*tpFrac));
    S.box('tp_b',100,126,w1,74,{f:mix(1,60),s:'var(--s1)',t:`TP ${f(tp,1)}`,fs:13.5});
    S.box('fp_b',100+w1,126,posW-w1,74,{f:mix(2,50),s:'var(--s2)',t:`FP ${f(fp,1)}`,fs:13.5});
    S.text('eq',100,242,`P(disease | +) = ${f(tp,1)} / (${f(tp,1)} + ${f(fp,1)}) = ${f(100*ppv1,1)}%`,{b:1,fs:15});
   },false,{q:{prompt:'A disease affects 0.5% of people. A test has 99% sensitivity and 1% false-positive rate. Why is a single positive result only ~33% likely to be true?',options:['Healthy people outnumber sick people 199:1, so 1% of healthy exceeds 99% of sick','Because 99% sensitivity misses most true cases'],answer:0,why:'Base rate dominates: 1% of 9,950 healthy (99.5 FP) is double 99% of 50 sick (49.5 TP).'}}),
   st(`**Log-odds space.** Prior log-odds start at **${f(lo0,2)}**. One positive test adds \`log(LR+) = +${f(Math.log(lr),2)}\`, lifting log-odds to **${f(lo1,2)}** (probability ${f(100*ppv1,1)}%).`,['log_odds = math.log(prior / (1.0 - prior))','log_odds += float(np.sum(np.log(lrs)))'],S=>{
    S.text('h',60,48,'One positive test in log-odds space',{b:1});
    loLine(S,[lo0,lo1],[`prior (${prev}%)`,`1 pos (${f(100*ppv1,1)}%)`]);
   }),
   st(`**Second positive.** An independent second positive adds another \`+${f(Math.log(lr),2)}\` in log-odds, reaching **${f(lo2,2)}**. \`sigmoid\` maps that cleanly to **${f(100*ppv2,1)}%** with zero underflow.`,['log_odds += float(np.sum(np.log(lrs)))','return float(sigmoid(log_odds))'],S=>{
    S.text('h',60,48,`Two independent positives → ${f(100*ppv2,1)}%`,{b:1});
    loLine(S,[lo0,lo1,lo2],[`prior (${prev}%)`,`1 pos (${f(100*ppv1,1)}%)`,`2 pos (${f(100*ppv2,1)}%)`]);
   }),
   st('**Hypothesis grid.** With 5 competing rate hypotheses and 350 observations, raw likelihoods drop below `1e-50`. Adding `log(p) + log(lik)` and subtracting `logsumexp` normalizes the posterior exactly.',['log_joint[valid] = np.log(p[valid]) + np.log(lik[valid])','log_post = log_joint - logsumexp(log_joint)','return np.exp(log_post)'],S=>{
    S.text('h',60,48,'Multi-hypothesis posterior via logsumexp (35 / 350 hits)',{b:1});
    S.bars('gp',110,290,post,{w:76,g:26,h:180,max:1,n:1,l:gridRates.map(r=>'p='+r.toFixed(2)),t:v=>f(100*v,1)+'%',ly:18});
   })
  ];
 }
});

/* ---------- st_a2_moments ---------- */
X('st_a2_moments',{
 idea:'Welford/Pébay recurrences keep streaming moments accurate by tracking deviations from the running mean, while trimmed mean and median-of-means stop heavy-tailed outliers from wrecking location estimates.',
 params:[{id:'spike',label:'Corrupted outlier (ms)',kind:'toggle',options:[50,300,1000],default:300}],
 build({spike}){
  const clean=[48,51,49,53,47,52,50,46,54,49,51,48,52,50,50];
  const data=clean.map((v,i)=>i===11?spike:v);
  const meanRaw=sum(data)/data.length;
  const sorted=[...data].sort((a,b)=>a-b);
  const trimmed=sorted.slice(2,sorted.length-2),trimVal=sum(trimmed)/trimmed.length;
  const blocks=range(5).map(b=>data.slice(b*3,b*3+3)),bMeans=blocks.map(b=>sum(b)/b.length);
  const bSorted=[...bMeans].sort((a,b)=>a-b),momVal=bSorted[2];
  const offErr=[1e-15,1e-13,1e-9,1e-5,1e-1,40,12000],wErr=[1e-15,1e-15,1e-14,1e-14,1e-13,1e-12,1e-11];
  const axErr=S=>S.axes('ax',95,68,570,225,[0,6],[-15,5],{title:'Variance error on 10^k + N(0, 1) stream',xl:'offset exponent k (10^k)',yt:[[-15,'1e-15'],[-10,'1e-10'],[-5,'1e-5'],[0,'1'],[4,'1e4']]});
  const pts=(m,ys)=>ys.map((v,i)=>m(i,Math.log10(v)));
  const wf=[48,52,47,55,49];
  return[
   st('**Cancellation trap.** On `10^9 + N(0, 1)`, squaring every value lands near `10^18`, exhausting float64’s 53-bit mantissa. Naive `sum(x^2) − n·mean^2` loses every digit of variance.',['delta = val - self.mean'],S=>{
    const m=axErr(S);
    S.curve('nv',pts(m,offErr),{c:BAD,w:3});
    S.curve('wf',pts(m,wErr),{c:GOOD,w:3});
    S.text('ln',490,94,'Naive one-pass (breaks)',{c:BAD,b:1,fs:13});
    S.text('lw',490,262,'Welford (exact)',{c:GOOD,b:1,fs:13});
   }),
   st('**Welford delta.** Instead of squaring huge numbers, subtract the running mean first (`delta = x − mean`). Every update touches only tiny `O(1)` residuals.',['delta = val - self.mean','delta_n = delta / n','term1 = delta * delta_n * n1','self.mean += delta_n'],S=>{
    S.text('h',60,48,'One-pass Welford update on 5 streaming values',{b:1});
    let mu=0,m2=0;
    wf.forEach((v,i)=>{
     const d=v-mu;mu+=d/(i+1);m2+=d*(v-mu);
     const y=84+i*52;
     S.box('w'+i,60,y,90,34,{t:`x = ${v}`,f:mix(1,35),fs:13});
     S.text('wd'+i,170,y+17,`δ = ${f(d,2)}`,{mono:1,fs:13,c:INK2});
     S.box('wm'+i,305,y,145,34,{t:`mean = ${f(mu,2)}`,f:'var(--surface2)',fs:13});
     S.box('ws'+i,475,y,195,34,{t:`m2 = ${f(m2,2)}`,f:mix(3,35),fs:13});
    });
   }),
   st('**Higher moments.** Pébay’s recurrence extends Welford to `m3` and `m4` in O(1) memory. Update `m4` first, then `m3`, then `m2`, because each higher sum depends on the *previous* lower central sums.',['self.m4 += (','self.m3 += term1 * delta_n * (n - 2) - 3.0 * delta_n * self.m2','self.m2 += term1'],S=>{
    S.text('h',60,50,'Dependency order inside WelfordStats.update(x)',{b:1});
    [['m4','uses old m2, m3','kurtosis = n·m4 / m2² − 3',80],['m3','uses old m2','skewness = √n·m3 / m2^(3/2)',165],['m2','adds delta·delta_n·n1','variance = m2 / (n − ddof)',250]].forEach(([k,u,fm,y],i)=>{
     S.box('ord'+i,70,y,95,48,{t:k,b:1,f:mix(i+1,45),fs:15});
     S.text('ou'+i,185,y+24,u,{fs:13,c:INK2});
     S.box('of'+i,355,y,320,48,{t:fm,mono:1,fs:13,f:'var(--surface2)'});
    });
   },false,{q:{prompt:'Why must `WelfordStats.update` update `self.m4` *before* `self.m3`, and `self.m3` *before* `self.m2`?',options:['Because the `m4` formula uses the pre-update values of `m2` and `m3`','Because Python evaluates larger exponents faster first'],answer:0,why:'Updating `m2` first would overwrite the previous central sum needed by `m3` and `m4`.'}}),
   st(`**Outlier attack.** Inject a single spike of **${spike} ms** into 15 latency draws around 50 ms. The sample mean jumps to **${f(meanRaw,1)} ms**${spike>100?' — one bad point wrecks the average!':' (try 300 or 1000 ms above!).'}`,['return float(self.m2 / (self.n - ddof))'],S=>{
    S.text('h',55,44,`15 draws (true center 50 ms) — sample mean = ${f(meanRaw,1)} ms`,{b:1});
    S.bars('sp',55,305,data,{w:34,g:8,h:195,max:Math.max(120,spike*1.05),f:(_,i)=>i===11?BAD:'var(--s1)',val:0});
    S.text('sl',55,332,`14 normal points (46–54 ms) + 1 outlier (${spike} ms) → mean = ${f(meanRaw,1)} ms`,{b:1,fs:13,c:spike>100?BAD:INK2});
   }),
   st(`**Trimmed mean.** Sort all 15 values and discard the 2 smallest and 2 largest (grey). Averaging the 11 inner values returns **${f(trimVal,1)} ms** — completely immune to the ${spike} ms spike.`,['return float(np.mean(arr[k : n - k]))'],S=>{
    S.text('h',55,44,`Sorted values — 2 dropped on each tail → trimmed mean = ${f(trimVal,1)} ms`,{b:1});
    S.bars('sp',55,305,sorted,{w:34,g:8,h:195,max:Math.max(120,spike*1.05),f:(_,i)=>i<2||i>=sorted.length-2?'var(--line)':'var(--s3)',val:0});
    S.text('sl',55,332,`Trimmed core mean = ${f(trimVal,1)} ms (sample mean was ${f(meanRaw,1)} ms)`,{b:1,fs:13,c:GOOD});
   }),
   st(`**Median-of-means.** Split the 15 points into 5 blocks of 3. The ${spike} ms spike corrupts only Block 4 (${f(bMeans[3],1)} ms); the **median** of the 5 block means is **${f(momVal,1)} ms**!`,['blocks = np.array_split(arr, b)','return float(np.median(block_means))'],S=>{
    S.text('h',55,44,`5 block means → median-of-means = ${f(momVal,1)} ms`,{b:1});
    S.bars('bm',110,295,bMeans,{w:84,g:28,h:185,max:Math.max(110,Math.max(...bMeans)*1.12),f:(_,i)=>i===3&&spike>100?BAD:'var(--s1)',t:v=>f(v,1),l:['Blk 1','Blk 2','Blk 3','Blk 4','Blk 5'],ly:18});
    S.text('ml',110,342,`Median block mean = ${f(momVal,1)} ms (tolerant as long as < half the blocks are hit)`,{b:1,fs:13,c:GOOD});
   })
  ];
 }
});

/* ---------- st_a3_clt ---------- */
X('st_a3_clt',{
 idea:'Averaging finite-variance draws pulls distributions toward a Gaussian at distribution-dependent speeds, while Hoeffding and Chebyshev give exact finite-sample tail bounds.',
 params:[
  {id:'n',label:'Sample size n',kind:'toggle',options:[1,4,32],default:4},
  {id:'eps',label:'Tail threshold eps',kind:'toggle',options:[0.05,0.1,0.2],default:0.1}
 ],
 build({n,eps}){
  const r=rng(13),M=400,zs=[];
  for(let t=0;t<M;t++){let s=0;for(let k=0;k<n;k++)s+=-Math.log(Math.max(1e-9,r()));zs.push((s/n-1)/(1/Math.sqrt(n)))}
  zs.sort((a,b)=>a-b);
  const bins=range(16).map(()=>0);
  zs.forEach(v=>{const b=Math.floor((v+3.2)/6.4*16);if(b>=0&&b<16)bins[b]++});
  const dens=bins.map(c=>c/(M*0.4));
  let ks=0,ksX=0,ksLo=0,ksHi=0;
  zs.forEach((z,i)=>{
   const u=ncdf(z),dp=(i+1)/M-u,dm=u-i/M;
   if(dp>ks){ks=dp;ksX=z;ksLo=u;ksHi=(i+1)/M}
   if(dm>ks){ks=dm;ksX=z;ksLo=i/M;ksHi=u}
  });
  const ns=[10,25,50,100,200,400];
  const ch=ns.map(k=>Math.min(1,0.25/(k*eps*eps)));
  const hf=ns.map(k=>Math.min(1,2*Math.exp(-2*k*eps*eps)));
  const em=ns.map(k=>Math.max(1e-4,2*(1-ncdf(eps*Math.sqrt(k)/0.5))));
  const mk=Math.min(1,0.5/(0.5+eps));
  return[
   st(`**Averaging softens skew.** Take **n = ${n}** Exponential(1) draws and average them. Standardized to mean 0, SD 1, compare the empirical histogram to N(0, 1) (dashed).`,['means = np.mean(arr, axis=1)','return (means - float(mu)) / (float(sigma) / math.sqrt(n))'],S=>{
    const ymax=Math.max(0.65,Math.max(...dens)*1.12);
    const m=S.axes('hax',75,62,610,235,[-3.2,3.2],[0,ymax],{title:`Standardized Exponential(1) sample means (n = ${n})`,xl:'z-score',yt:[[0,'0'],[ymax/2,f(ymax/2,2)],[ymax,f(ymax,2)]]});
    dens.forEach((d,i)=>{const x0=-3.2+i*0.4,[px,py]=m(x0,d),[px2,py0]=m(x0+0.36,0);S.box('b'+i,px,py,Math.max(1,px2-px),Math.max(1,py0-py),{f:mix(1,55),s:'var(--s1)',sw:1})});
    S.curve('n01',range(81).map(i=>{const x=-3.2+6.4*i/80;return m(x,npdf(x))}),{c:'var(--s2)',w:2.5,dash:1});
   }),
   st(`**KS distance.** Overlay the empirical CDF \`F_m(z)\` and smooth \`Φ(z)\`. The worst vertical gap across BOTH jump sides is **KS = ${f(ks,3)}** at \`z = ${f(ksX,2)}\`.`,['zs = np.sort(np.asarray(z, dtype=np.float64))','u = norm_cdf(zs)','d_plus = float(np.max(i / m - u))','d_minus = float(np.max(u - (i - 1.0) / m))'],S=>{
    const m=S.axes('cax',75,62,610,235,[-3,3],[0,1.02],{title:`Empirical CDF vs Standard Normal Φ(z) — KS = ${f(ks,3)}`,xl:'z',yt:[[0,'0'],[0.5,'0.5'],[1,'1.0']]});
    S.curve('phi',range(61).map(i=>{const x=-3+6*i/60;return m(x,ncdf(x))}),{c:'var(--s2)',w:2.5});
    S.curve('ecdf',range(61).map(i=>{const x=-3+6*i/60,cnt=zs.filter(v=>v<=x).length;return m(x,cnt/M)}),{c:'var(--s1)',w:2.5});
    const kx=Math.max(-3,Math.min(3,ksX)),p1=m(kx,ksLo),p2=m(kx,ksHi);
    S.line('gap',p1[0],p1[1],p2[0],p2[1],{c:BAD,w:3.5});
    S.text('gl',Math.min(540,p1[0]+10),(p1[1]+p2[1])/2,`max gap ${f(ks,3)}`,{c:BAD,b:1,fs:13});
   },false,{q:{prompt:'Why does `ks_distance_to_normal` check both `i/m − Φ(z_i)` and `Φ(z_i) − (i−1)/m`?',options:['Because the empirical CDF jumps vertically at every sample point, so the worst gap can occur just before OR just after the jump','Because Φ(z) is discontinuous at z = 0'],answer:0,why:'At a single point z = 2, the upper gap `1 − Φ(2)` is only 0.023, while the lower gap `Φ(2) − 0` is 0.977.'}}),
   st('**Tails rebel.** At `n = 128`, Uniform and Exponential sit close to N(0, 1). Pareto(α=2.2) has finite variance but infinite 3rd moment, so it lags badly. Cauchy has infinite variance and **never** converges.',['return (means - float(mu)) / (float(sigma) / math.sqrt(n))'],S=>{
    S.text('h',70,48,'Typical KS distance to N(0, 1) at sample size n = 128',{b:1});
    S.bars('dist',110,295,[0.015,0.032,0.135,0.42],{w:95,g:42,h:190,max:0.48,f:(_,i)=>i===3?BAD:i===2?'var(--s2)':'var(--s1)',t:v=>f(v,3),l:['Uniform','Exponential','Pareto(2.2)','Cauchy'],ly:18});
   }),
   st(`**Chebyshev bound.** Without assuming normality, Chebyshev needs only variance (\`var = 0.25\` for fair coins): \`P(|p̂ − 0.5| ≥ ${eps}) ≤ var / (n·ε²)\`, decaying slowly as \`1 / n\`.`,['out = np.minimum(1.0, float(var) / (n_arr * (eps_arr ** 2)))'],S=>{
    const m=S.axes('bax',85,62,600,235,[0,400],[-4,0.1],{title:`Tail bounds for Bernoulli(0.5) at ε = ${eps} (log10 probability)`,xl:'sample size n',yt:[[-4,'1e-4'],[-3,'1e-3'],[-2,'0.01'],[-1,'0.1'],[0,'1.0']]});
    S.curve('mk',ns.map(k=>m(k,Math.log10(mk))),{c:'var(--ink2)',w:2,dash:1});
    S.curve('ch',ns.map((k,i)=>m(k,Math.log10(Math.max(1e-4,ch[i])))),{c:'var(--s2)',w:3});
    S.curve('em',ns.map((k,i)=>m(k,Math.log10(em[i]))),{c:'var(--s3)',w:2.5});
    S.text('lm',530,86,'Markov (flat)',{c:INK2,fs:12.5});
    S.text('lc',490,142,'Chebyshev (1/n)',{c:'var(--s2)',b:1,fs:13});
    S.text('le',475,272,'Actual tail prob',{c:'var(--s3)',b:1,fs:13});
   }),
   st(`**Hoeffding bound.** Boundedness in \`[0, 1]\` unlocks exponential decay: \`2·exp(−2 n ε²)\`. At \`n = 200, ε = ${eps}\`, Chebyshev says **${f(100*ch[4],1)}%**, while Hoeffding ${hf[4]<ch[4]?`tightens to **${f(100*hf[4],2)}%**!`:`gives **${f(100*hf[4],1)}%** (and overtakes Chebyshev once n·ε² > 1.1).`}`,['out = np.minimum(1.0, 2.0 * np.exp(-2.0 * n_arr * (eps_arr ** 2) / (span * span)))'],S=>{
    const m=S.axes('bax',85,62,600,235,[0,400],[-4,0.1],{title:`Hoeffding crushes Chebyshev as n grows (ε = ${eps})`,xl:'sample size n',yt:[[-4,'1e-4'],[-3,'1e-3'],[-2,'0.01'],[-1,'0.1'],[0,'1.0']]});
    S.curve('mk',ns.map(k=>m(k,Math.log10(mk))),{c:'var(--ink2)',w:1.5,dash:1,o:0.5});
    S.curve('ch',ns.map((k,i)=>m(k,Math.log10(Math.max(1e-4,ch[i])))),{c:'var(--s2)',w:2.5});
    S.curve('hf',ns.map((k,i)=>m(k,Math.log10(Math.max(1e-4,hf[i])))),{c:'var(--s1)',w:3.5});
    S.curve('em',ns.map((k,i)=>m(k,Math.log10(em[i]))),{c:'var(--s3)',w:2.5});
    S.text('lc',520,126,'Chebyshev',{c:'var(--s2)',fs:12.5});
    S.text('lh',470,210,'Hoeffding (exp)',{c:'var(--s1)',b:1,fs:13.5});
    S.text('le',475,274,'Actual tail',{c:'var(--s3)',fs:12.5});
   })
  ];
 }
});

/* ---------- st_a4_entropy ---------- */
X('st_a4_entropy',{
 idea:'Entropy counts the average bits of surprise. KL divergence is asymmetric — forward KL covers every mode while reverse KL locks onto one — and mutual information spots nonlinear shapes Pearson r misses.',
 params:[
  {id:'bias',label:'Outcome probabilities P',kind:'toggle',options:['fair','skewed','sharp'],default:'skewed'},
  {id:'sep',label:'Bimodal separation',kind:'toggle',options:[2.0,3.5,5.0],default:3.5}
 ],
 build({bias,sep}){
  const P=bias==='fair'?[0.25,0.25,0.25,0.25]:bias==='skewed'?[0.5,0.25,0.15,0.10]:[0.85,0.08,0.05,0.02];
  const Q=[0.25,0.25,0.25,0.25];
  const H=sum(P.map(p=>p>0?-p*Math.log2(p):0));
  const CE=sum(P.map((p,i)=>p>0?-p*Math.log2(Q[i]):0));
  const KL=CE-H;
  const M=P.map((p,i)=>0.5*(p+Q[i]));
  const JSD=0.5*sum(P.map((p,i)=>p>0?p*Math.log2(p/M[i]):0))+0.5*sum(Q.map((q,i)=>q>0?q*Math.log2(q/M[i]):0));
  const mode=sep/2,sd0=0.35,sdFwd=Math.sqrt(mode*mode+sd0*sd0);
  const xs=range(81).map(i=>-5.5+11*i/80);
  const pMix=x=>0.5*npdf(x,-mode,sd0)+0.5*npdf(x,mode,sd0);
  const r2=rng(42),pxs=range(50).map(()=>r2()*4-2),pys=pxs.map(x=>x*x+(r2()-0.5)*0.5);
  return[
   st(`**Entropy H(P).** Outcome \`i\` has surprise \`−log₂(p_i)\` bits. Averaging surprise by probability gives **H(P) = ${f(H,2)} bits** (max 2.00 for 4 outcomes).`,['mask = arr > 0.0','val = float(-np.sum(arr[mask] * np.log(arr[mask])) / math.log(base))'],S=>{
    S.text('h',60,44,`P (${bias}) — Shannon entropy H(P) = ${f(H,2)} bits`,{b:1});
    S.bars('pp',80,285,P,{w:55,g:18,h:175,max:1,n:1,t:v=>f(v,2),l:['A','B','C','D'],title:'Probabilities P',ty:78});
    S.bars('sp',410,285,P.map(p=>-Math.log2(p)),{w:55,g:18,h:175,max:6,n:3,t:v=>f(v,1)+' b',l:['A','B','C','D'],title:'Surprise −log₂(p_i)',ty:78});
   }),
   st(`**Cross-entropy & KL.** Coding draws from P using a uniform code Q costs **H(P, Q) = ${f(CE,2)} bits**. The extra waste is **KL(P || Q) = ${f(KL,2)} bits**. Putting \`q_i = 0\` where \`p_i > 0\` yields ∞.`,['if np.any(qa[mask] <= 0.0):','val = float(-np.sum(pa[mask] * np.log(qa[mask])) / math.log(base))','val = float(np.sum(pa[mask] * (np.log(pa[mask]) - np.log(qa[mask]))) / math.log(base))'],S=>{
    S.text('h',60,50,'Cross-entropy decomposition: H(P, Q) = H(P) + KL(P || Q)',{b:1});
    const wH=Math.max(10,H/2.2*500),wK=Math.max(6,KL/2.2*500);
    S.box('bh',90,145,wH,68,{f:mix(1,55),s:'var(--s1)',t:`H(P) = ${f(H,2)}`,fs:13.5});
    S.box('bk',90+wH,145,wK,68,{f:mix(2,55),s:'var(--s2)',t:KL>0.05?`KL = ${f(KL,2)}`:'',fs:13.5});
    S.text('tot',90,248,`Total code length H(P, Q) = ${f(CE,2)} bits  (waste = ${f(KL,2)} bits)`,{b:1,fs:14.5});
   }),
   st(`**Forward KL.** Fit one Gaussian to a bimodal mixture (peaks at ±${f(mode,2)}). Minimizing \`KL(P || Q)\` refuses to leave either peak uncovered, so Q stretches across both (\`μ = 0, σ = ${f(sdFwd,2)}\`) — peaking right in the empty valley!`,['val = float(np.sum(pa[mask] * (np.log(pa[mask]) - np.log(qa[mask]))) / math.log(base))'],S=>{
    const m=S.axes('kax',75,62,610,235,[-5.5,5.5],[0,1.22],{title:'Forward KL(P || Q): mode-covering fit',xl:'x',yt:[[0,'0'],[0.6,'0.6'],[1.2,'1.2']]});
    S.curve('p',xs.map(x=>m(x,pMix(x))),{c:'var(--ink)',w:2.5});
    S.curve('q',xs.map(x=>m(x,npdf(x,0,sdFwd))),{c:'var(--s1)',w:3});
    S.text('lp',520,84,'True bimodal P',{b:1,fs:13});
    S.text('lq',475,108,`Forward KL Q (σ=${f(sdFwd,2)})`,{c:'var(--s1)',b:1,fs:13});
   }),
   st(`**Reverse KL.** Flip the order to \`KL(Q || P)\`. Now putting Q mass in the valley gets penalized heavily, so Q snaps tightly onto ONE mode (\`μ ≈ +${f(mode,2)}, σ ≈ ${f(sd0,2)}\`) and ignores the left peak.`,['val = float(np.sum(pa[mask] * (np.log(pa[mask]) - np.log(qa[mask]))) / math.log(base))'],S=>{
    const m=S.axes('kax',75,62,610,235,[-5.5,5.5],[0,1.22],{title:'Reverse KL(Q || P): mode-seeking fit',xl:'x',yt:[[0,'0'],[0.6,'0.6'],[1.2,'1.2']]});
    S.curve('p',xs.map(x=>m(x,pMix(x))),{c:'var(--ink)',w:2.5});
    S.curve('q',xs.map(x=>m(x,npdf(x,mode,sd0))),{c:'var(--s2)',w:3});
    S.text('lp',520,84,'True bimodal P',{b:1,fs:13});
    S.text('lq',475,108,`Reverse KL Q (μ=+${f(mode,2)})`,{c:'var(--s2)',b:1,fs:13});
   },false,{q:{prompt:'Variational inference minimizes `KL(Q || P)` while maximum likelihood minimizes `KL(P || Q)`. Which one tends to lock onto a single mode of a multimodal posterior?',options:['Reverse KL `KL(Q || P)` (mode-seeking)','Forward KL `KL(P || Q)` (mode-covering)'],answer:0,why:'Reverse KL averages under Q, so placing Q mass where P is near zero is severely penalized; dropping a mode is cheap.'}}),
   st(`**Jensen-Shannon.** Mix \`M = ½(P + Q)\` and average \`KL(P || M)\` and \`KL(Q || M)\`. JSD is symmetric, finite even on disjoint supports, and bounded in \`[0, 1]\` bits (here **${f(JSD,3)} bits**).`,['mid = 0.5 * (pa + qa)','return 0.5 * kl_divergence(pa, mid, base=base) + 0.5 * kl_divergence(qa, mid, base=base)'],S=>{
    S.text('h',60,48,`Jensen-Shannon divergence: symmetric midpoint M = ½(P + Q)`,{b:1});
    S.bars('js',120,285,[KL,sum(Q.map((q,i)=>q*Math.log2(q/P[i]))),JSD],{w:115,g:55,h:175,max:Math.max(1.2,KL,sum(Q.map((q,i)=>q*Math.log2(q/P[i])))*1.1),f:(_,i)=>i===2?GOOD:'var(--s1)',t:v=>f(v,3)+' b',l:['KL(P || Q)','KL(Q || P)','JS(P, Q)'],ly:18});
   }),
   st('**Mutual information.** On the parabola `Y = X² + ε`, positive and negative slopes cancel so **Pearson r ≈ 0**. Mutual information `I(X; Y) = KL(P_XY || P_X ⊗ P_Y)` compares the full joint table to independence and cleanly detects > 2 bits!',['indep = np.outer(px, py)','return kl_divergence(j.ravel(), indep.ravel(), base=base)'],S=>{
    const m=S.axes('pax',75,62,360,235,[-2.2,2.2],[-0.3,4.4],{title:'Y = X² + noise (symmetric U-shape)',xl:'X',yt:[[0,'0'],[2,'2'],[4,'4']]});
    pxs.forEach((x,i)=>{const[px,py]=m(x,pys[i]);S.dot('pd'+i,px,py,4.5,{f:'var(--s1)'})});
    S.text('mt',475,110,'Dependence detected:',{b:1,fs:14});
    S.box('mr',475,138,220,46,{t:'|Pearson r| ≈ 0.00',f:mix(2,35),s:'var(--s2)',fs:13.5});
    S.box('mm',475,202,220,46,{t:'Mutual info ≈ 2.2 bits',f:mix(1,45),s:'var(--s1)',fs:13.5});
   })
  ];
 }
});

/* ---------- st_a5_copula ---------- */
X('st_a5_copula',{
 idea:'Pearson correlation only measures linear fit and collapses under a single outlier. Rank correlations survive outliers and monotonic warps, while tail dependence exposes joint crashes hidden by identical Pearson r.',
 params:[
  {id:'outlier',label:'Single outlier',kind:'toggle',options:['off','on'],default:'on'},
  {id:'df',label:'t-copula df',kind:'toggle',options:[2,3,10],default:3}
 ],
 build({outlier,df}){
  const base=[[-1.5,-1.3],[-1.1,-0.9],[-0.8,-1.0],[-0.5,-0.3],[-0.3,-0.5],[0.0,0.1],[0.2,0.4],[0.5,0.3],[0.8,0.9],[1.1,0.8],[1.4,1.5],[1.6,1.3]];
  const pts=outlier==='on'?[...base,[4.2,-4.0]]:base;
  const xs=pts.map(p=>p[0]),ys=pts.map(p=>p[1]);
  const corr=(a,b)=>{const ma=sum(a)/a.length,mb=sum(b)/b.length,da=a.map(v=>v-ma),db=b.map(v=>v-mb);return sum(da.map((v,i)=>v*db[i]))/Math.sqrt(sum(da.map(v=>v*v))*sum(db.map(v=>v*v)))};
  const rnk=a=>a.map(v=>1+a.filter(u=>u<v).length+(a.filter(u=>u===v).length-1)/2);
  const pr=corr(xs,ys),rx=rnk(xs),ry=rnk(ys),sr=corr(rx,ry);
  let C=0,D=0;for(let i=0;i<xs.length;i++)for(let j=i+1;j<xs.length;j++){const s=(xs[j]-xs[i])*(ys[j]-ys[i]);if(s>0)C++;else if(s<0)D++}
  const kt=(C-D)/(C+D);
  const t99=df===2?47:df===3?39:26,g99=19;
  const r1=rng(99),gPts=range(36).map(()=>{const a=(r1()+r1()+r1()-1.5)*1.2,b=0.6*a+0.8*(r1()+r1()+r1()-1.5)*1.2;return[ncdf(a),ncdf(b)]});
  const tPts=range(36).map((_,k)=>{const a=k<7?0.92+r1()*0.075:r1()*0.9,b=k<7?0.91+r1()*0.08:Math.min(0.99,Math.max(0.01,0.6*a+0.4*r1()));return[a,b]});
  return[
   st(`**Pearson r.** On clean linear data, centered products measure slope alignment cleanly. Toggle \`Single outlier\` above: currently **${outlier}**, giving **r = ${f(pr,2)}**.`,['denom = math.sqrt(float(np.sum(dx * dx) * np.sum(dy * dy)))'],S=>{
    const m=S.axes('sax',75,58,410,255,[-2.5,4.8],[-4.5,2.5],{title:`Raw coordinates (outlier ${outlier})`,xl:'x',yt:[[-4,'−4'],[-2,'−2'],[0,'0'],[2,'2']]});
    pts.forEach((p,i)=>{const[px,py]=m(p[0],p[1]);S.dot('d'+i,px,py,6,{f:i===12?BAD:'var(--s1)'})});
    S.text('mt',520,115,'Pearson r',{fs:13,c:INK2});
    S.box('mb',520,136,180,52,{t:f(pr,2),b:1,fs:20,f:outlier==='on'?mix(2,45):mix(1,45),s:outlier==='on'?BAD:'var(--s1)'});
   }),
   st(`**Ranks rescue Spearman.** Replace raw \`x, y\` with average ranks \`rankdata(x), rankdata(y)\`. The outlier moves from \`(4.2, −4.0)\` to just rank \`(13, 1)\` — Spearman stays **ρ = ${f(sr,2)}**!`,['return pearson_r(rankdata(x), rankdata(y))'],S=>{
    const n=pts.length,m=S.axes('sax',75,58,410,255,[0,n+1],[0,n+1],{title:'Rank space: rankdata(x) vs rankdata(y)',xl:'rank(x)',yt:[[1,'1'],[Math.round(n/2),String(Math.round(n/2))],[n,String(n)]]});
    pts.forEach((_,i)=>{const[px,py]=m(rx[i],ry[i]);S.dot('d'+i,px,py,6,{f:i===12?BAD:'var(--s3)'})});
    S.text('mt',520,115,'Spearman ρ',{fs:13,c:INK2});
    S.box('mb',520,136,180,52,{t:f(sr,2),b:1,fs:20,f:mix(3,45),s:'var(--s3)'});
    S.text('cp',520,214,`Pearson was ${f(pr,2)}`,{fs:13,c:INK2});
   }),
   st(`**Kendall tau-b.** Compare every unordered pair \`(i < j)\`: **${C}** concordant pairs (same order) vs **${D}** discordant pairs (reversed) give **τ = ${f(kt,2)}**. Tie terms \`Tx, Ty\` keep \`τ_b\` normalized.`,['c += int(np.sum(prod > 0.0))','denom = math.sqrt((c + d + tx) * (c + d + ty))'],S=>{
    S.text('h',70,48,`Pairwise concordance across ${C+D} pairs`,{b:1});
    S.bars('cd',130,285,[C,D],{w:130,g:80,h:175,max:Math.max(C,D)*1.15,f:(_,i)=>i?BAD:'var(--s1)',t:v=>f(v,0),l:['Concordant (C)','Discordant (D)'],ly:18});
    S.text('eq',470,155,`τ = (${C} − ${D}) / (${C} + ${D})`,{mono:1,fs:14});
    S.text('eq2',470,185,`  = ${f(kt,2)}`,{mono:1,b:1,fs:16,c:'var(--s1)'});
   }),
   st('**Pseudo-observations.** Divide ranks by `n + 1` to map ANY marginals onto the unit square `(u, v) ∈ (0, 1)²`. Now two models with identical `N(0, 1)` marginals and identical `r = 0.60` reveal their **copula**.',['u = rankdata(xa) / (n + 1.0)'],S=>{
    const m1=S.axes('gax',60,68,280,235,[0,1],[0,1],{title:'Gaussian copula (r = 0.60)',xl:'u = F_X(X)',yt:[[0,'0'],[0.5,'0.5'],[1,'1']]});
    const m2=S.axes('tax',420,68,280,235,[0,1],[0,1],{title:`Student-t(df=${df}) copula (r = 0.60)`,xl:'u = F_X(X)',yt:[[0,'0'],[0.5,'0.5'],[1,'1']]});
    gPts.forEach((p,i)=>{const[x,y]=m1(p[0],p[1]);S.dot('gd'+i,x,y,4,{f:'var(--s1)'})});
    tPts.forEach((p,i)=>{const[x,y]=m2(p[0],p[1]);S.dot('td'+i,x,y,4,{f:'var(--s2)'})});
   }),
   st(`**Upper tail dependence.** Zoom into the crash box \`u > 0.90, v > 0.90\`. Both copulas have **identical Pearson r = 0.60**, yet at \`q = 0.99\`, joint extremes occur **${t99}%** of the time under \`t(df=${df})\` vs only **${g99}%** under Gaussian!`,['u = rankdata(xa) / (n + 1.0)','return float(np.mean(v[mask] > q))'],S=>{
    const m1=S.axes('gax',60,68,280,235,[0,1],[0,1],{title:`Gaussian: ${g99}% at q=0.99`,xl:'u',yt:[[0,'0'],[0.9,'0.9'],[1,'1']]});
    const m2=S.axes('tax',420,68,280,235,[0,1],[0,1],{title:`t(df=${df}): ${t99}% at q=0.99`,xl:'u',yt:[[0,'0'],[0.9,'0.9'],[1,'1']]});
    const[gx1,gy1]=m1(0.9,1),[gx2,gy2]=m1(1,0.9);S.box('gb',gx1,gy1,gx2-gx1,gy2-gy1,{f:mix(1,25),s:TODO,dash:1});
    const[tx1,ty1]=m2(0.9,1),[tx2,ty2]=m2(1,0.9);S.box('tb',tx1,ty1,tx2-tx1,ty2-ty1,{f:mix(2,30),s:TODO,dash:1});
    gPts.forEach((p,i)=>{const[x,y]=m1(p[0],p[1]);S.dot('gd'+i,x,y,4,{f:p[0]>0.9&&p[1]>0.9?TODO:'var(--s1)'})});
    tPts.forEach((p,i)=>{const[x,y]=m2(p[0],p[1]);S.dot('td'+i,x,y,4,{f:p[0]>0.9&&p[1]>0.9?BAD:'var(--s2)'})});
   },false,{q:{prompt:'Two asset portfolios have identical N(0, 1) marginals and identical Pearson correlation `r = 0.60`. Can one still suffer twice as many simultaneous 99th-percentile crashes?',options:['Yes — tail dependence is controlled by the copula, not Pearson r','No — identical marginals and Pearson r uniquely determine joint extremes'],answer:0,why:'Gaussian copulas have zero asymptotic tail dependence, whereas Student-t copulas generate strong joint tail shocks at the exact same Pearson r.'}})
  ];
 }
});

/* ---------- st_a6_incident ---------- */
X('st_a6_incident',{
 idea:'Three silent bugs corrupt a telemetry dashboard without raising a single error: base-rate cancellation in Bayes’ rule, floating-point cancellation in variance, and averaging segment ratios.',
 params:[{id:'prev',label:'True fraud base rate (%)',kind:'toggle',options:[0.2,1,5],default:1}],
 build({prev}){
  const p=prev/100,sens=0.95,spec=0.95;
  const truePPV=100*(p*sens)/(p*sens+(1-p)*(1-spec));
  const segs=[['Organic (100k)',1.2],['Social (50k)',1.6],['VIP (1k)',18.0],['Promo (500)',28.0]];
  const rates=[0.1,0.2,0.5,1,2,5,10,20];
  const ppvCurve=r=>100*(r/100*sens)/(r/100*sens+(1-r/100)*(1-spec));
  return[
   st(`**Bug 1: Base rate erased.** Writing \`false_pos = prior * (1 - specificity)\` makes \`prior\` cancel out of the fraction. At **${prev}%** fraud rate, the broken dashboard still reports **95.0%** precision instead of **${f(truePPV,1)}%**!`,['false_pos = prior * (1.0 - specificity)','return float(true_pos / (true_pos + false_pos))'],S=>{
    const m=S.axes('pax',85,62,590,235,[0,7],[0,105],{title:'Reported fraud PPV vs true base rate (95% sens / 95% spec)',xl:'base rate (%)',yt:[[0,'0%'],[50,'50%'],[95,'95%']]});
    S.curve('bad',rates.map((r,i)=>m(i,95)),{c:BAD,w:3.5});
    S.curve('ok',rates.map((r,i)=>m(i,ppvCurve(r))),{c:GOOD,w:2.5,o:0.55});
    S.text('lb',430,82,'Broken code: stuck at 95.0%',{c:BAD,b:1,fs:13});
    S.text('lg',430,178,`True PPV at ${prev}%: ${f(truePPV,1)}%`,{c:GOOD,b:1,fs:13});
   },true),
   st(`**Fix 1: Weight by (1 − prior).** False positives come from the **healthy** population \`(1 − prior)\`. Fixing that one factor restores true PPV (**${f(truePPV,1)}%** at ${prev}% fraud rate).`,['false_pos = (1.0 - prior) * (1.0 - specificity)'],S=>{
    const m=S.axes('pax',85,62,590,235,[0,7],[0,105],{title:'Fixed fraud PPV tracks the base rate cleanly',xl:'base rate (%)',yt:[[0,'0%'],[50,'50%'],[95,'95%']]});
    S.curve('bad',rates.map((r,i)=>m(i,ppvCurve(r))),{c:GOOD,w:3.5});
    S.text('lg',380,145,`Fixed PPV at ${prev}% = ${f(truePPV,1)}%`,{c:GOOD,b:1,fs:14});
   },false,{q:{prompt:'In the buggy `estimate_ppv`, why did changing the `base_rate` knob leave the reported precision frozen at 95.0%?',options:['Because multiplying both numerator and denominator by `prior` caused `prior` to cancel completely','Because Python integer division truncated `prior` to 0'],answer:0,why:'`prior * sens / (prior * sens + prior * (1 - spec))` algebraically equals `sens / (sens + 1 - spec) = 0.95` for every nonzero `prior`.'}}),
   st('**Bug 2: Variance cancellation.** `sum(x²) − sum(x)² / n` subtracts two giant `~10²¹` floats on `10⁹ + noise` timestamps, returning wildly wrong or even negative variance.',['sum_x2 = float(np.sum(arr * arr))','return float((sum_x2 - (sum_x * sum_x) / n) / (n - 1))'],S=>{
    S.text('h',70,48,'Estimated variance on 10^9 + N(0, 1) telemetry stream',{b:1});
    S.bars('vb',135,190,[1.0,-42.0],{w:135,g:95,h:100,max:50,f:(_,i)=>i?BAD:GOOD,t:v=>f(v,1),l:['True variance','Naive sum(x²) bug'],ly:118});
    S.text('vn',135,342,'Catastrophic cancellation can even produce a negative variance!',{b:1,fs:13,c:BAD});
   },true),
   st('**Fix 2: Welford recurrence.** Tracking running `delta = val − mean` eliminates large-offset squaring completely — returning `1.00` accurately in a single pass.',['delta = float(val) - mean','m2 += delta * (float(val) - mean)'],S=>{
    S.text('h',70,48,'Fixed streaming_variance on 10^9 + N(0, 1)',{b:1});
    S.bars('vb',135,280,[1.0,1.0],{w:135,g:95,h:145,max:1.4,f:()=>GOOD,t:v=>f(v,3),l:['True variance','Welford fixed'],ly:18});
   }),
   st('**Bug 3: Averaging ratios.** `np.mean(conv / vis)` gives a 500-visit promo (28%) the exact same weight as 100,000 organic visits (1.2%), inflating overall conversion from **1.53%** to **12.20%**!',['return float(np.mean(conv / vis))'],S=>{
    S.text('h',55,44,'Unweighted average of segment rates gives 12.2% overall!',{b:1});
    S.bars('kb',65,285,[...segs.map(s=>s[1]),12.2],{w:95,g:26,h:180,max:32,f:(_,i)=>i===4?BAD:'var(--s1)',t:v=>f(v,1)+'%',l:[...segs.map(s=>s[0].split(' ')[0]),'BROKEN KPI'],ly:18});
   },true),
   st('**Fix 3: Ratio of sums.** Always aggregate numerators and denominators separately: `sum(conv) / sum(vis) = 2,320 / 151,500 = 1.53%`. Never average ratios across unequal group sizes.',['return float(np.sum(conv) / np.sum(vis))'],S=>{
    S.text('h',55,44,'Weighted ratio of sums recovers true 1.53% overall KPI',{b:1});
    S.bars('kb',65,285,[...segs.map(s=>s[1]),1.53],{w:95,g:26,h:180,max:32,f:(_,i)=>i===4?GOOD:'var(--s1)',t:v=>f(v,2)+'%',l:[...segs.map(s=>s[0].split(' ')[0]),'FIXED KPI'],ly:18});
   })
  ];
 }
});
})();
