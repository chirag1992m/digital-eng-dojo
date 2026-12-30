/* Act 4: Bayesian Inference & Probabilistic Computation. */
(()=>{const{X,st,f,rng,sum,range,mix}=Explain;
const INK2='var(--ink2)',GOOD='var(--good)',BAD='var(--bad)',TODO='var(--todo)';

/* Small math helpers (pure JS, finite everywhere) */
const lgamma=z=>{
  const c=[76.18009172947146,-86.50532032941677,24.01409824083091,-1.231739572450155,1.208650973866179e-3,-5.395239384953e-6];
  let x=z,y=z,tmp=x+5.5;tmp-=(x+0.5)*Math.log(tmp);let ser=1.000000000190015;
  for(let j=0;j<6;j++){y+=1;ser+=c[j]/y}
  return -tmp+Math.log(2.5066282746310005*ser/x);
};
const lbeta=(a,b)=>lgamma(a)+lgamma(b)-lgamma(a+b);
const betaPdf=(x,a,b)=>{if(x<=1e-6||x>=1-1e-6)return 0;return Math.exp((a-1)*Math.log(x)+(b-1)*Math.log(1-x)-lbeta(a,b))};
const gammaPdf=(x,a,b)=>{if(x<=1e-6)return 0;return Math.exp(a*Math.log(b)+(a-1)*Math.log(x)-b*x-lgamma(a))};
const bbProb=(a,b,n,k)=>Math.exp(lgamma(n+1)-lgamma(k+1)-lgamma(n-k+1)+lbeta(a+k,b+n-k)-lbeta(a,b));
const randn=r=>{const u=Math.max(1e-12,r()),v=r();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v)};
const ellipse=(m,cx,cy,sx,sy,rho,r=2)=>{
  const pts=[];
  for(let i=0;i<=64;i++){
    const th=2*Math.PI*i/64,u=r*Math.cos(th),v=r*Math.sin(th);
    const x=cx+sx*u,y=cy+sy*(rho*u+Math.sqrt(Math.max(0,1-rho*rho))*v);
    pts.push(m(x,y));
  }
  return pts;
};

/* ---------- st_d1_conjugate ---------- */
X('st_d1_conjugate',{
  idea:'Conjugate priors turn Bayes’ rule into addition of sufficient statistics. Every posterior mean blends prior and data by effective sample size, and posterior predictive integration prevents zero-failure overconfidence.',
  params:[
    {id:'strength',label:'Prior pseudo-count (α + β)',kind:'toggle',options:[2,10,40],default:10},
    {id:'obs_n',label:'Coin flips observed (n)',kind:'toggle',options:[5,20,100],default:20},
  ],
  build({strength,obs_n}){
    const r=rng(42),flips=range(100).map(()=>r()<0.65?1:0);
    const k=sum(flips.slice(0,obs_n)),mle=k/obs_n;
    const a0=0.2*strength,b0=0.8*strength,a1=a0+k,b1=b0+(obs_n-k);
    const pMean=a1/(a1+b1),pVar=(a1*b1)/((a1+b1)**2*(a1+b1+1)),pSd=Math.sqrt(pVar);
    const ciLo=Math.max(0.001,pMean-1.96*pSd),ciHi=Math.min(0.999,pMean+1.96*pSd);
    const xs=range(81).map(i=>0.005+0.99*i/80);
    const prY=xs.map(x=>betaPdf(x,a0,b0)),poY=xs.map(x=>betaPdf(x,a1,b1));
    const maxY=Math.max(3.5,...prY,...poY)*1.12;
    const axB=S=>S.axes('ax',80,65,580,235,[0,1],[0,maxY],{title:`Beta prior → posterior (n = ${obs_n}, k = ${k})`,xl:'probability θ',yt:[[0,'0'],[maxY/2,f(maxY/2,1)],[maxY,f(maxY,1)]]});
    const gpY0=range(71).map(i=>{const x=0.05+10*i/70;return[x,gammaPdf(x,2,1)]});
    const gpY1=range(71).map(i=>{const x=0.05+10*i/70;return[x,gammaPdf(x,22,6)]});
    const bbP=range(11).map(j=>bbProb(6,1,10,j));
    const mleP=range(11).map(j=>j===10?1:0);
    return[
      st(`**Prior as pseudo-counts.** Start with a skeptical prior centered at 0.20 with strength ${strength}: \`Beta(${f(a0,1)}, ${f(b0,1)})\`. Think of α and β as imaginary successes and failures seen before the experiment begins.`,
        ['alpha_post = float(alpha + successes)'],
        S=>{
          const m=axB(S);
          S.curve('pr',xs.map((x,i)=>m(x,prY[i])),{c:'var(--s2)',w:3});
          const p0=m(0.2,0),p1=m(0.2,maxY*0.85);
          S.line('m0',p0[0],p0[1],p1[0],p1[1],{c:'var(--s2)',dash:1});
          S.text('l0',p1[0]+8,p1[1]+10,`prior mean 0.20 (n₀=${strength})`,{fs:13,c:'var(--s2)',b:1});
        }),
      st(`**Closed-form Beta update.** Observe ${k} heads in ${obs_n} flips (MLE = ${f(mle,2)}). Just add counts: \`α_post = ${f(a1,1)}\`, \`β_post = ${f(b1,1)}\`. Posterior mean shifts to **${f(pMean,2)}** with approximate 95% interval [${f(ciLo,2)}, ${f(ciHi,2)}].`,
        ['alpha_post = float(alpha + successes)','beta_post = float(beta + (trials - successes))','post_mean = alpha_post / (alpha_post + beta_post)','lo = float(beta_ppf(0.025, alpha_post, beta_post))'],
        S=>{
          const m=axB(S);
          S.curve('pr',xs.map((x,i)=>m(x,prY[i])),{c:'var(--s2)',w:2,dash:1,o:0.55});
          S.curve('po',xs.map((x,i)=>m(x,poY[i])),{c:'var(--s1)',w:3.5});
          const cL=m(ciLo,0),cH=m(ciHi,0),pm=m(pMean,0),pt=m(pMean,maxY*0.9);
          S.box('ci',cL[0],cL[1]-8,Math.max(4,cH[0]-cL[0]),8,{f:mix(1,55),r:2});
          S.line('m0',pm[0],pm[1],pt[0],pt[1],{c:'var(--s1)',dash:1});
          S.text('l0',Math.min(520,pt[0]+8),pt[1]+10,`posterior mean ${f(pMean,2)}`,{fs:13,c:'var(--s1)',b:1});
        }),
      st(`**Precision-weighted tug-of-war.** Every conjugate mean blends prior and data by effective sample size. With strength ${strength} and n = ${obs_n}, the data get weight **${f(100*obs_n/(strength+obs_n),0)}%**. Normal-Normal does the exact same thing with precisions \`1/var0\` and \`n/obs_var\`.`,
        ['prec_post = prec0 + prec_data','mu_post = var_post * (prec0 * float(mu0) + float(np.sum(arr)) / float(obs_var))'],
        S=>{
          const m=S.axes('bw',80,105,600,150,[0,1],[0,1],{title:'Exact interpolation between prior mean and MLE',xl:'probability'});
          const a=m(0.2,0.5),b=m(mle,0.5),c=m(pMean,0.5);
          S.line('rail',a[0],a[1],b[0],b[1],{c:'var(--line)',w:4});
          S.dot('d_pr',a[0],a[1],9,{f:'var(--s2)'});S.text('t_pr',a[0],a[1]-22,`Prior 0.20 (wt ${strength})`,{a:'middle',fs:12.5,c:'var(--s2)',b:1});
          S.dot('d_ml',b[0],b[1],9,{f:'var(--s3)'});S.text('t_ml',b[0],b[1]-22,`MLE ${f(mle,2)} (wt ${obs_n})`,{a:'middle',fs:12.5,c:'var(--s3)',b:1});
          S.dot('d_po',c[0],c[1],11,{f:'var(--s1)'});S.text('t_po',c[0],c[1]+26,`Posterior ${f(pMean,2)}`,{a:'middle',fs:13.5,c:'var(--s1)',b:1});
          S.box('eq',130,290,500,44,{t:`post_mean = (${strength}·0.20 + ${obs_n}·${f(mle,2)}) / (${strength} + ${obs_n}) = ${f(pMean,3)}`,mono:1,fs:13,f:'var(--surface2)',s:'var(--line)',sw:1});
        },false,{q:{prompt:'If you double both `α` and `β` (prior strength doubles) while keeping `n` fixed, what happens to the posterior mean?',options:['It moves closer to the prior mean','It moves closer to the data MLE'],answer:0,why:'Doubling α + β doubles the prior effective sample size, giving the prior more pull against fixed data n.'}}),
      st('**Gamma-Poisson rate update.** Counts work identically: a `Gamma(2, 1)` prior (mean 2.0) observing 5 hourly counts `[3, 5, 2, 6, 4]` (sum 20) updates to `Gamma(22, 6)` (mean **3.67**).',
        ['shape_post = float(shape + np.sum(arr))','rate_post = float(rate + arr.size)'],
        S=>{
          const m=S.axes('gp',80,65,580,235,[0,10],[0,0.62],{title:'Gamma(2, 1) → Gamma(22, 6) after 5 Poisson counts (sum = 20)',xl:'event rate λ',yt:[[0,'0'],[0.3,'0.3'],[0.6,'0.6']]});
          S.curve('g0',gpY0.map(([x,y])=>m(x,y)),{c:'var(--s2)',w:2.5,dash:1});
          S.curve('g1',gpY1.map(([x,y])=>m(x,y)),{c:'var(--s1)',w:3.5});
          S.text('gl0',180,175,'Prior Gamma(2, 1), mean 2.0',{fs:13,c:'var(--s2)'});
          S.text('gl1',355,95,'Posterior Gamma(22, 6), mean 3.67',{fs:13,c:'var(--s1)',b:1});
        }),
      st('**Laplace’s sunrise problem.** Suppose a new service succeeds on its first **5 of 5** requests. Plug-in MLE says `p̂ = 1.0`, predicting **100%** chance all 10 next requests succeed. With `Beta(1, 1)`, the posterior is `Beta(6, 1)`.',
        ['log_comb = log_gamma(n_new + 1) - log_gamma(k_new + 1) - log_gamma(n_new - k_new + 1)','log_ratio = log_beta(alpha_post + k_new, beta_post + n_new - k_new) - log_beta(alpha_post, beta_post)'],
        S=>{
          S.bars('mle',70,295,mleP,{w:44,g:10,h:190,max:1.05,n:2,l:range(11).map(String),t:v=>v>0?'1.00':'0',title:'Plug-in MLE prediction after 5/5 successes (p̂ = 1.0)'});
          S.text('warn',90,115,'Plug-in MLE puts 0% probability on ANY failure!',{fs:14,c:BAD,b:1});
        }),
      st('**Posterior predictive spreads the risk.** Integrating over `Beta(6, 1)` yields a **Beta-Binomial** distribution across `k = 0..10`. Only `6/16 = 37.5%` mass sits at `k = 10`—leaving a realistic **62.5%** chance of at least one failure!',
        ['return float(math.exp(log_comb + log_ratio))'],
        S=>{
          S.bars('bb',70,295,bbP,{w:44,g:10,h:190,max:0.45,f:(_,i)=>i<10?'var(--s1)':'var(--s2)',l:range(11).map(String),t:v=>f(v,2),title:'Beta-Binomial predictive after 5/5 successes (Beta(6, 1))'});
          S.box('note',100,82,360,40,{t:'P(k < 10) = 62.5%   vs   P(k = 10) = 37.5%',b:1,fs:13.5,f:mix(1,28),s:'var(--s1)',sw:1.5});
        },false,{q:{prompt:'Why is the Beta-Binomial predictive distribution wider than a plug-in Binomial(10, p̄) evaluated at the posterior mean p̄ = 6/7?',options:['It integrates over both future coin-flip noise AND uncertainty in θ itself','Because Beta-Binomial has a higher mean than 10 · p̄'],answer:0,why:'Both have identical mean 10 · p̄, but integrating over parameter uncertainty in θ adds extra variance (overdispersion).'}}),
    ];
  },
});

/* ---------- st_d2_mcmc ---------- */
X('st_d2_mcmc',{
  idea:'Metropolis-Hastings walks an unnormalized posterior by proposing local moves and accepting on density ratios. Both tiny steps (high acceptance, frozen walk) and huge steps (endless rejections) destroy Effective Sample Size.',
  params:[{id:'step',label:'Proposal step size σ',kind:'toggle',options:[0.08,0.7,3.8],default:0.7}],
  build({step}){
    const rho=0.9,invD=1/(1-rho*rho);
    const lp=(x,y)=>-0.5*invD*(x*x-2*rho*x*y+y*y);
    const sim=(s,seed)=>{
      const r=rng(seed);let x=-1.4,y=-1.2,cur=lp(x,y),acc=0;const xs=[],ys=[];
      for(let t=0;t<280;t++){
        const px=x+s*randn(r),py=y+s*randn(r),pl=lp(px,py),la=pl-cur;
        if(la>=0||Math.log(Math.max(1e-12,r()))<la){x=px;y=py;cur=pl;acc++}
        xs.push(x);ys.push(y);
      }
      const mu=sum(xs)/xs.length,xc=xs.map(v=>v-mu),v0=sum(xc.map(v=>v*v));
      let acf,tau,ess;
      if(v0<=1e-12){acf=range(25).map(()=>1);tau=xs.length;ess=1}
      else{
        acf=range(25).map(k=>{let s0=0;for(let i=0;i+k<xs.length;i++)s0+=xc[i]*xc[i+k];return s0/v0});
        let ps=0;for(let m=0;2*m+1<acf.length;m++){const pk=acf[2*m]+acf[2*m+1];if(pk<=0)break;ps+=pk}
        tau=Math.max(1,-1+2*ps);ess=Math.min(xs.length,Math.max(1,xs.length/tau));
      }
      return{xs,ys,acc:100*acc/280,acf,ess,tau};
    };
    const runs={0.08:sim(0.08,3),0.7:sim(0.7,3),3.8:sim(3.8,3)};
    const cur=runs[step];
    const ax2=S=>S.axes('a2',70,55,310,275,[-3,3],[-3,3],{title:'2D posterior (ρ = 0.9)',xl:'x₀',yt:[[-2,'−2'],[0,'0'],[2,'2']]});
    return[
      st('**Normalizer cancels.** We only need the unnormalized log density `log p(x)`. At the current state `x`, a symmetric Gaussian proposal draws a candidate `x′` inside a circle of radius `σ`.',
        ['prop = x + rng.normal(0.0, step_size, size=d)'],
        S=>{
          const m=ax2(S);
          S.curve('e2',ellipse(m,0,0,1,1,rho,2),{c:'var(--line)',w:1.5,dash:1});
          S.curve('e1',ellipse(m,0,0,1,1,rho,1),{c:'var(--line)',w:1.5});
          const p=m(-1.0,-0.8),pr=Math.min(95,Math.max(12,step*46));
          S.box('cl',p[0]-pr,p[1]-pr,2*pr,2*pr,{r:pr,f:mix(1,22),s:'var(--s1)',dash:1,sw:1.5});
          S.dot('cx',p[0],p[1],6,{f:'var(--s1)'});
          S.text('nt',420,120,'Why MH works without Z:',{b:1,fs:14});
          S.box('fm',420,145,300,52,{t:'p(x′)/p(x) = (p̃(x′)/Z) / (p̃(x)/Z)',mono:1,fs:12.5,f:'var(--surface2)',s:'var(--line)',sw:1});
          S.text('nt2',420,220,`Active proposal σ = ${step}`,{fs:13.5,c:INK2});
        }),
      st('**Accept-reject in log space.** Compute `log_alpha = log p(x′) − log p(x)`. Uphill moves (`log_alpha ≥ 0`) always accept; downhill moves accept with probability `exp(log_alpha)`, letting the chain explore the tails.',
        ['log_alpha = prop_lp - cur_lp','if math.isfinite(prop_lp) and (log_alpha >= 0.0 or math.log(max(rng.random(), 1e-300)) < log_alpha):'],
        S=>{
          const m=ax2(S);
          S.curve('e2',ellipse(m,0,0,1,1,rho,2),{c:'var(--line)',w:1.5,dash:1});
          S.curve('e1',ellipse(m,0,0,1,1,rho,1),{c:'var(--line)',w:1.5});
          const a=m(-1.0,-0.8),up=m(-0.4,-0.3),dn=m(-1.8,0.1);
          S.dot('cx',a[0],a[1],6,{f:'var(--s1)'});
          S.line('lu',a[0],a[1],up[0],up[1],{c:GOOD,w:2.5,arr:1});S.dot('du',up[0],up[1],5,{f:GOOD});
          S.line('ld',a[0],a[1],dn[0],dn[1],{c:BAD,w:2.5,arr:1});S.dot('dd',dn[0],dn[1],5,{f:BAD});
          S.box('bu',420,100,300,56,{t:'Uphill: log_alpha ≥ 0  →  accept 100%',fs:13,f:mix(3,30),s:GOOD,sw:1.5});
          S.box('bd',420,175,300,56,{t:'Downhill: accept if log(u) < log_alpha',fs:13,f:mix(2,30),s:BAD,sw:1.5});
        }),
      st(`**Random walk at σ = ${step}.** 280 live steps from (−1.4, −1.2). Acceptance is **${f(cur.acc,0)}%**, yielding **${f(cur.ess,1)}** effective samples. ${step<0.2?'Notice how the chain barely moves despite >90% acceptance!':step>2?'Almost every jump lands off the ridge and gets rejected.':'This tuned step explores the full diagonal ridge.'}`,
        ['samples[t - burn_in] = x'],
        S=>{
          const m=ax2(S);
          S.curve('e2',ellipse(m,0,0,1,1,rho,2),{c:'var(--line)',w:1.5,dash:1});
          S.curve('e1',ellipse(m,0,0,1,1,rho,1),{c:'var(--line)',w:1.5});
          S.curve('tr',range(cur.xs.length).map(i=>m(cur.xs[i],cur.ys[i])),{c:'var(--s1)',w:1.8,o:0.85});
          const end=m(cur.xs[cur.xs.length-1],cur.ys[cur.ys.length-1]);
          S.dot('cx',end[0],end[1],6,{f:'var(--s2)'});
          const axT=S.axes('at',430,85,295,180,[0,280],[-3,3],{title:'Trace plot of x₀',xl:'step',yt:[[-2,'−2'],[0,'0'],[2,'2']]});
          S.curve('t0',cur.xs.map((v,i)=>axT(i,v)),{c:'var(--s1)',w:1.8});
          S.text('st',430,305,`Accept: ${f(cur.acc,0)}%   |   ESS: ${f(cur.ess,1)} / 280`,{b:1,fs:13.5});
        }),
      st(`**Autocorrelation & Geyer ESS.** Consecutive draws share information. Summing positive autocorrelation pairs gives integrated autocorrelation time \`τ = ${f(cur.tau,1)}\`, so **ESS = N / τ = ${f(cur.ess,1)}**.`,
        ['rho = acf / acf[0]','p_k = float(rho[2 * k] + rho[2 * k + 1])','tau = max(1.0, -1.0 + 2.0 * pair_sum)'],
        S=>{
          const m=S.axes('ac',80,65,580,220,[0,24],[-0.2,1.05],{title:`Autocorrelation ρ_k at σ = ${step} (τ = ${f(cur.tau,1)})`,xl:'lag k',yt:[[0,'0'],[0.5,'0.5'],[1,'1']]});
          const z0=m(0,0),z1=m(24,0);S.line('z',z0[0],z0[1],z1[0],z1[1],{c:'var(--line)',dash:1});
          S.curve('c_ac',cur.acf.map((v,k)=>m(k,v)),{c:'var(--s1)',w:3});
          S.box('eb',170,315,420,38,{t:`ESS = 280 / ${f(cur.tau,2)} = ${f(cur.ess,1)} independent-equivalent draws`,b:1,fs:13,f:mix(1,25),s:'var(--s1)',sw:1});
        },false,{q:{prompt:'A colleague tunes random-walk MH until acceptance hits 96%. What happened to Effective Sample Size?',options:['ESS collapsed because the step size is tiny and autocorrelation stays near 1','ESS doubled because fewer proposals are wasted'],answer:0,why:'Tiny steps get accepted almost every time but barely move across the posterior, producing massive autocorrelation and tiny ESS.'}}),
      st('**Split-R-hat splits every chain.** Running multiple chains from dispersed starts catches chains stuck in separate modes. Splitting each chain into **two halves** (`2M` half-chains) ALSO catches chains that are still drifting.',
        ['halves = np.concatenate([first_half, second_half], axis=0)','b = n * float(np.var(half_means, ddof=1))','var_hat = ((n - 1.0) / n) * w + b / n'],
        S=>{
          S.text('rh',60,46,'Split each of 3 chains into 2 halves → compare between (B) vs within (W) variance',{b:1,fs:13.5});
          [0,1,2].forEach(c=>{
            const y=88+c*74;
            S.box('h1_'+c,70,y,240,46,{t:`Chain ${c+1} — first half`,fs:13,f:mix(c+1,30),s:`var(--s${c+1})`,sw:1.5});
            S.box('h2_'+c,340,y,240,46,{t:`Chain ${c+1} — second half`,fs:13,f:mix(c+1,18),s:`var(--s${c+1})`,sw:1.5,dash:1});
            S.line('sp_'+c,325,y-6,325,y+52,{c:TODO,w:2,dash:1});
          });
          S.box('rf',60,316,640,40,{t:'R̂ = √( ((n−1)/n · W + B/n) / W )     →   R̂ < 1.01 healthy,  R̂ > 1.05 alarm',mono:1,fs:12.5,f:'var(--surface2)',s:'var(--line)',sw:1});
        }),
      st('**The Goldilocks zone.** Comparing all three step sizes side by side: `σ = 0.08` has 90%+ acceptance but tiny ESS; `σ = 3.8` stalls on rejections; `σ = 0.7` hits the sweet spot in the middle.',
        ['return float(min(n, max(1.0, n / tau)))'],
        S=>{
          const ks=[0.08,0.7,3.8];
          S.bars('ba',70,295,ks.map(k=>runs[k].acc),{w:72,g:20,h:180,max:100,n:2,l:ks.map(k=>'σ='+k),t:v=>f(v,0)+'%',title:'Acceptance rate (%)'});
          S.bars('be',410,295,ks.map(k=>runs[k].ess),{w:72,g:20,h:180,max:Math.max(40,...ks.map(k=>runs[k].ess))*1.15,f:(_,i)=>i===1?GOOD:'var(--s1)',l:ks.map(k=>'σ='+k),t:v=>f(v,1),title:'Effective Sample Size (ESS)'});
        },false,{q:{prompt:'Suppose 4 chains all start at −3 and drift linearly together to +3. Why does split-R̂ catch this while unsplit R̂ misses it?',options:['All 4 whole chains share mean 0 (unsplit B ≈ 0), whereas splitting puts first halves near −1.5 and second halves near +1.5','Split-R̂ drops the first half as burn-in'],answer:0,why:'Splitting contrasts each chain’s first half against its second half, turning shared non-stationary drift into large between-half variance B.'}}),
    ];
  },
});

/* ---------- st_d3_hmc ---------- */
X('st_d3_hmc',{
  idea:'Hamiltonian Monte Carlo turns sampling into frictionless gliding along constant-energy contours. Symplectic leapfrog preserves volume and keeps energy drift tiny so long trajectories accept at ~90%.',
  params:[
    {id:'L',label:'Leapfrog steps (L)',kind:'toggle',options:[3,12,24],default:12},
    {id:'eps',label:'Step size (ε)',kind:'toggle',options:[0.12,0.20,0.28],default:0.12},
  ],
  build({L,eps}){
    const rho=0.96,invD=1/(1-rho*rho);
    const lp=(x,y)=>-0.5*invD*(x*x-2*rho*x*y+y*y);
    const glp=(x,y)=>[-invD*(x-rho*y),-invD*(y-rho*x)];
    const H=(q,p)=>-lp(q[0],q[1])+0.5*(p[0]*p[0]+p[1]*p[1]);
    // Symplectic leapfrog trajectory on rho=0.96 Gaussian
    const lf=(q0,p0,e,steps)=>{
      let q=[...q0],p=[...p0];const pts=[[...q]],hs=[H(q,p)];
      let g=glp(q[0],q[1]);p=[p[0]+0.5*e*g[0],p[1]+0.5*e*g[1]];
      for(let i=0;i<steps;i++){
        q=[q[0]+e*p[0],q[1]+e*p[1]];pts.push([...q]);
        g=glp(q[0],q[1]);
        if(i<steps-1){p=[p[0]+e*g[0],p[1]+e*g[1]];hs.push(H(q,[p[0]-0.5*e*g[0],p[1]-0.5*e*g[1]]))}
      }
      p=[p[0]+0.5*e*g[0],p[1]+0.5*e*g[1]];hs.push(H(q,p));
      return{q,p,pts,hs};
    };
    // Compare 1D harmonic oscillator (omega=2.5): leapfrog vs explicit Euler
    const osc=(e,steps)=>{
      let ql=1,pl=0,qe=1,pe=0;const hl=[],he=[],ptsL=[[ql,pl]];
      const h1=(q,p)=>0.5*6.25*q*q+0.5*p*p,h0=h1(1,0);
      for(let i=0;i<=steps;i++){
        hl.push(h1(ql,pl)-h0);he.push(Math.min(18,h1(qe,pe)-h0));
        // leapfrog
        const pm=pl-0.5*e*6.25*ql;ql=ql+e*pm;pl=pm-0.5*e*6.25*ql;ptsL.push([ql,pl]);
        // explicit Euler
        const qn=qe+e*pe,pn=pe-e*6.25*qe;qe=qn;pe=pn;
      }
      return{hl,he,ptsL};
    };
    const traj=lf([-1.5,-1.4],[0.9,0.7],eps,L);
    const dH=traj.hs[traj.hs.length-1]-traj.hs[0],accP=Math.min(1,Math.exp(-dH));
    const ed=osc(eps,24);
    const ax2=S=>S.axes('h2',70,55,310,275,[-2.6,2.6],[-2.6,2.6],{title:`Correlated ridge (ρ = 0.96), L = ${L}, ε = ${eps}`,xl:'q₀',yt:[[-2,'−2'],[0,'0'],[2,'2']]});
    // Quick matched-budget comparison (240 evals)
    const r1=rng(9);let rx=-1.5,ry=-1.4,rc=lp(rx,ry);const rwPts=[[rx,ry]];
    for(let t=0;t<240;t++){const px=rx+0.28*randn(r1),py=ry+0.28*randn(r1),pl=lp(px,py);if(pl-rc>=0||Math.log(Math.max(1e-12,r1()))<pl-rc){rx=px;ry=py;rc=pl}if(t%3===0)rwPts.push([rx,ry])}
    const r2=rng(9);let hq=[-1.5,-1.4];const hmPts=[[...hq]];const nH=Math.max(8,Math.floor(240/(L+1)));
    for(let t=0;t<nH;t++){const p=[randn(r2),randn(r2)],h0=H(hq,p),tr=lf(hq,p,eps,L),h1=H(tr.q,tr.p);if(h0-h1>=0||Math.log(Math.max(1e-12,r2()))<h0-h1)hq=tr.q;hmPts.push([...hq])}
    return[
      st('**Potential + kinetic energy.** Treat `U(q) = −log p(q)` as a gravitational bowl and add a random momentum kick `p ~ N(0, I)`. Total energy is `H(q, p) = U(q) + ½‖p‖²`.',
        ['return float(-float(log_prob(q)) + 0.5 * float(np.dot(p, p)))','p = rng.normal(0.0, 1.0, size=d)'],
        S=>{
          const m=ax2(S);
          S.curve('e2',ellipse(m,0,0,1,1,rho,2),{c:'var(--line)',w:1.5,dash:1});
          S.curve('e1',ellipse(m,0,0,1,1,rho,1),{c:'var(--line)',w:1.5});
          const a=m(-1.5,-1.4),b=m(-0.6,-0.7);
          S.line('pv',a[0],a[1],b[0],b[1],{c:'var(--s2)',w:3,arr:1});
          S.dot('pt',a[0],a[1],7,{f:'var(--s1)'});
          S.box('hb',420,105,305,64,{t:'H(q, p) = −log p(q)  +  ½ p · p',mono:1,fs:13.5,f:'var(--surface2)',s:'var(--line)',sw:1});
          S.text('ht1',420,200,'Force −∇U(q) = +∇log p(q) steers the',{fs:13.5});
          S.text('ht2',420,222,'particle smoothly back onto the ridge.',{fs:13.5});
        }),
      st('**Half-kick, full-drift, half-kick.** Each leapfrog step updates momentum by `ε/2`, position by `ε`, and momentum by `ε/2`. Splitting the momentum kick makes the step symmetric in time.',
        ['p = p + 0.5 * eps * np.asarray(grad_log_prob(q), dtype=np.float64)','q = q + eps * p','p = p + eps * np.asarray(grad_log_prob(q), dtype=np.float64)'],
        S=>{
          const m=S.axes('ph',85,65,280,250,[-1.4,1.4],[-3.5,3.5],{title:'1D phase-space orbit (q, p)',xl:'position q',yt:[[-3,'−3'],[0,'0'],[3,'3']]});
          S.curve('orb',ed.ptsL.slice(0,22).map(([q,p])=>m(q,p)),{c:'var(--s1)',w:2.5});
          S.dot('s0',m(1,0)[0],m(1,0)[1],6,{f:'var(--s2)'});
          S.box('st1',415,85,300,52,{t:'1. p ← p + (ε/2) ∇log p(q)',mono:1,fs:13,f:mix(2,32),s:'var(--s2)',sw:1.5});
          S.box('st2',415,155,300,52,{t:'2. q ← q + ε · p',mono:1,fs:13,f:mix(1,32),s:'var(--s1)',sw:1.5});
          S.box('st3',415,225,300,52,{t:'3. p ← p + (ε/2) ∇log p(q)',mono:1,fs:13,f:mix(2,32),s:'var(--s2)',sw:1.5});
          S.text('rv',415,305,'Reversing p retraces the exact path back!',{fs:13,b:1,c:GOOD});
        }),
      st(`**Leapfrog vs Euler energy drift.** At \`ε = ${eps}\`, explicit Euler spirals outward and energy explodes (red). Symplectic leapfrog oscillates gently around zero drift (blue), keeping acceptance high.`,
        ['for i in range(n_steps):','q = q + eps * p'],
        S=>{
          const maxE=Math.max(1.2,...ed.he.map(Math.abs),...ed.hl.map(Math.abs));
          const m=S.axes('ed',80,65,580,235,[0,24],[-0.5,maxE],{title:`Energy error H(t) − H(0) over 24 steps at ε = ${eps}`,xl:'integration step',yt:[[0,'0'],[maxE/2,f(maxE/2,1)],[maxE,f(maxE,1)]]});
          S.line('z',m(0,0)[0],m(0,0)[1],m(24,0)[0],m(24,0)[1],{c:'var(--line)',dash:1});
          S.curve('eu',ed.he.map((v,i)=>m(i,v)),{c:BAD,w:2.5,dash:1});
          S.curve('lf',ed.hl.map((v,i)=>m(i,v)),{c:'var(--s1)',w:3.5});
          S.text('le',480,100,'Explicit Euler (explodes)',{fs:13,c:BAD,b:1});
          S.text('ll',480,255,'Symplectic leapfrog (bounded)',{fs:13,c:'var(--s1)',b:1});
        },false,{q:{prompt:'Why does HMC require a symplectic integrator like leapfrog instead of explicit Euler?',options:['Leapfrog preserves phase-space volume (det J = 1) and is time-reversible, so no Jacobian correction is needed and energy stays bounded','Euler cannot compute gradients of log p(q)'],answer:0,why:'Volume preservation + reversibility guarantee the single energy check exp(H_cur − H_prop) maintains exact detailed balance.'}}),
      st(`**Gliding along the ridge.** Watch a single \`L = ${L}\` leapfrog trajectory at \`ε = ${eps}\`. Instead of bouncing blindly like a random walk, the particle surfs the walls of the \`ρ = 0.96\` valley from (−1.5, −1.4) to (${f(traj.q[0],2)}, ${f(traj.q[1],2)}).`,
        ['q_prop, p_prop = leapfrog(q, p, grad_log_prob, eps, n_leapfrog)'],
        S=>{
          const m=ax2(S);
          S.curve('e2',ellipse(m,0,0,1,1,rho,2),{c:'var(--line)',w:1.5,dash:1});
          S.curve('e1',ellipse(m,0,0,1,1,rho,1),{c:'var(--line)',w:1.5});
          S.curve('tr',traj.pts.map(([x,y])=>m(x,y)),{c:'var(--s1)',w:2.8});
          const a=m(traj.pts[0][0],traj.pts[0][1]),b=m(traj.q[0],traj.q[1]);
          S.dot('s0',a[0],a[1],6,{f:'var(--s2)'});S.dot('s1',b[0],b[1],7,{f:GOOD});
          S.text('d1',420,120,`Start: (−1.50, −1.40)`,{fs:13.5,c:'var(--s2)'});
          S.text('d2',420,150,`End after ${L} steps: (${f(traj.q[0],2)}, ${f(traj.q[1],2)})`,{fs:13.5,c:GOOD,b:1});
          S.text('d3',420,190,`Distance traveled: ${f(Math.hypot(traj.q[0]+1.5,traj.q[1]+1.4),2)}`,{fs:13.5});
        }),
      st(`**Metropolis energy check.** Because discretization error is tiny (\`ΔH = ${f(dH,3)}\`), the Metropolis accept probability \`min(1, exp(H_cur − H_prop))\` is **${f(100*accP,1)}%**—even after crossing the entire posterior!`,
        ['log_alpha = h_cur - h_prop','if math.isfinite(h_prop) and (log_alpha >= 0.0 or math.log(max(rng.random(), 1e-300)) < log_alpha):'],
        S=>{
          S.bars('hb',120,275,[traj.hs[0],traj.hs[traj.hs.length-1]],{w:100,g:55,h:175,max:Math.max(traj.hs[0],traj.hs[traj.hs.length-1],1)*1.2,l:['H_cur','H_prop'],t:v=>f(v,3),title:'Hamiltonian before vs after leapfrog'});
          S.box('ab',450,130,260,72,{t:`Accept prob = ${f(100*accP,1)}%`,b:1,fs:16,f:mix(accP>0.7?3:2,32),s:accP>0.7?GOOD:BAD,sw:1.5});
          S.text('an',450,230,`ΔH = H_prop − H_cur = ${f(dH,3)}`,{mono:1,fs:13,c:INK2});
        }),
      st(`**Matched budget: 240 evaluations.** Random-walk MH (orange) takes 240 blind steps and stays trapped near one end of the valley. HMC (blue) spends the same 240 gradient evaluations gliding cleanly from corner to corner.`,
        ['samples[t - burn_in] = q'],
        S=>{
          const mL=S.axes('m1',55,60,295,255,[-2.6,2.6],[-2.6,2.6],{title:'Random-Walk MH (240 evals)',xl:'q₀',yt:[[-2,'−2'],[0,'0'],[2,'2']]});
          S.curve('el1',ellipse(mL,0,0,1,1,rho,2),{c:'var(--line)',w:1.3,dash:1});
          rwPts.forEach(([x,y],i)=>S.dot('r'+i,mL(x,y)[0],mL(x,y)[1],3,{f:'var(--s2)',o:0.8,sw:0}));
          const mR=S.axes('m2',415,60,295,255,[-2.6,2.6],[-2.6,2.6],{title:`HMC L=${L} (240 evals)`,xl:'q₀',yt:[[-2,'−2'],[0,'0'],[2,'2']]});
          S.curve('el2',ellipse(mR,0,0,1,1,rho,2),{c:'var(--line)',w:1.3,dash:1});
          hmPts.forEach(([x,y],i)=>S.dot('h'+i,mR(x,y)[0],mR(x,y)[1],4,{f:'var(--s1)',o:0.9,sw:0}));
        },false,{q:{prompt:'What can go wrong if you set leapfrog length `L` far too large in HMC?',options:['The Hamiltonian trajectory orbits all the way around and U-turns back near its starting point, wasting gradient evaluations','The Metropolis acceptance rate drops to 0% regardless of ε'],answer:0,why:'On bounded posteriors, overlong trajectories bend back toward the start (U-turn). NUTS automatically stops trajectories right before they U-turn.'}}),
    ];
  },
});

/* ---------- st_d4_hierarchical ---------- */
X('st_d4_hierarchical',{
  idea:'Hierarchical Bayes pools noisy groups toward a shared population mean by an exact data-driven shrinkage weight B_j = σ_j² / (σ_j² + τ²), then integrates over the unknown heterogeneity τ.',
  params:[{id:'tau',label:'Between-school SD τ',kind:'range',options:[0,3,6,12,30],default:6}],
  build({tau}){
    const names=['A','B','C','D','E','F','G','H'];
    const Y=[28,8,-3,7,-1,1,18,12],SG=[15,10,16,11,9,11,10,18];
    const pool=()=>{const w=SG.map(s=>1/(s*s)),tw=sum(w);return{mu:sum(Y.map((y,i)=>w[i]*y))/tw,se:1/Math.sqrt(tw)}};
    const given=t=>{
      const v=SG.map(s=>s*s+t*t),iv=v.map(x=>1/x),vmu=1/sum(iv),mu=vmu*sum(Y.map((y,i)=>y*iv[i]));
      const B=SG.map((s,i)=>s*s/v[i]);
      const th=Y.map((y,i)=>(1-B[i])*y+B[i]*mu);
      const sd=B.map((b,i)=>Math.sqrt(b*t*t+b*b*vmu));
      const lp=0.5*Math.log(vmu)-0.5*sum(v.map(Math.log))-0.5*sum(Y.map((y,i)=>(y-mu)**2*iv[i]));
      return{mu,vmu,B,th,sd,lp};
    };
    const cp=pool(),cur=given(tau);
    const grid=range(61).map(i=>i*0.5),gs=grid.map(t=>given(t));
    const maxLp=Math.max(...gs.map(g=>g.lp)),rawW=gs.map(g=>Math.exp(g.lp-maxLp)),sw=sum(rawW),W=rawW.map(w=>w/sw);
    const thPost=range(8).map(j=>sum(W.map((w,i)=>w*gs[i].th[j])));
    const sdPost=range(8).map(j=>Math.sqrt(sum(W.map((w,i)=>w*(gs[i].sd[j]**2+(gs[i].th[j]-thPost[j])**2)))));
    const axS=S=>S.axes('sc',75,55,610,250,[-0.6,7.6],[-22,46],{title:'Eight Schools SAT coaching estimates (±1 SD)',xl:'school',yt:[[-20,'−20'],[0,'0'],[20,'+20'],[40,'+40']]});
    return[
      st('**The Eight Schools raw data.** Each school estimated its own SAT coaching effect `y_j ± σ_j`. School A looks huge at **+28 ± 15**, while School C is **−3 ± 16**—yet their huge error bars overlap completely.',
        ['prec = 1.0 / (sigma * sigma)'],
        S=>{
          const m=axS(S);
          S.line('z',m(-0.6,0)[0],m(-0.6,0)[1],m(7.6,0)[0],m(7.6,0)[1],{c:'var(--line)',dash:1});
          Y.forEach((y,j)=>{
            const lo=m(j,y-SG[j]),hi=m(j,y+SG[j]),pt=m(j,y);
            S.line('eb'+j,lo[0],lo[1],hi[0],hi[1],{c:'var(--s2)',w:2});
            S.dot('d'+j,pt[0],pt[1],6,{f:j===0?BAD:'var(--s2)'});
            S.text('lb'+j,pt[0],322,names[j],{a:'middle',fs:12.5,b:1});
          });
          S.text('sa',115,74,'School A: +28 ± 15',{fs:13,c:BAD,b:1});
        }),
      st(`**Complete pooling (τ = 0).** Assume all schools share one identical effect \`μ\`. Weighting by precision \`1 / σ_j²\` collapses every school onto **${f(cp.mu,2)} ± ${f(cp.se,2)}**—ignoring real school differences.`,
        ['prec = 1.0 / (sigma * sigma)','mu_hat = float(np.sum(prec * y) / total_prec)'],
        S=>{
          const m=axS(S);
          const pL=m(-0.6,cp.mu),pR=m(7.6,cp.mu);
          S.line('pl',pL[0],pL[1],pR[0],pR[1],{c:'var(--s1)',w:2.5,dash:1});
          Y.forEach((y,j)=>{
            const lo=m(j,cp.mu-cp.se),hi=m(j,cp.mu+cp.se),pt=m(j,cp.mu);
            S.line('eb'+j,lo[0],lo[1],hi[0],hi[1],{c:'var(--s1)',w:2});
            S.dot('d'+j,pt[0],pt[1],6,{f:'var(--s1)'});
            S.text('lb'+j,pt[0],322,names[j],{a:'middle',fs:12.5,b:1});
          });
          S.text('sa',420,85,`Complete pooling: +${f(cp.mu,2)} ± ${f(cp.se,2)}`,{fs:13.5,c:'var(--s1)',b:1});
        }),
      st(`**Shrinkage weight B_j at τ = ${tau}.** Each school shrinks toward \`μ̂ = ${f(cur.mu,1)}\` by \`B_j = σ_j² / (σ_j² + τ²)\`. Noisy School A (σ=15) shrinks **${f(100*cur.B[0],0)}%** down to **+${f(cur.th[0],1)}**; precise School E (σ=9) shrinks **${f(100*cur.B[4],0)}%**.`,
        ['v_tot = s2 + t2','shrink = s2 / v_tot','theta_means = (1.0 - shrink) * y + shrink * mu_hat','theta_vars = cond_var + (shrink * shrink) * v_mu'],
        S=>{
          const m=axS(S);
          const pL=m(-0.6,cur.mu),pR=m(7.6,cur.mu);
          S.line('pl',pL[0],pL[1],pR[0],pR[1],{c:'var(--line)',w:1.5,dash:1});
          Y.forEach((y,j)=>{
            const raw=m(j,y),pt=m(j,cur.th[j]),lo=m(j,cur.th[j]-cur.sd[j]),hi=m(j,cur.th[j]+cur.sd[j]);
            S.dot('r'+j,raw[0],raw[1],4,{f:'var(--s2)',o:0.45});
            S.line('ar'+j,raw[0],raw[1],pt[0],pt[1],{c:'var(--ink2)',dash:1,w:1.2});
            S.line('eb'+j,lo[0],lo[1],hi[0],hi[1],{c:'var(--s1)',w:2.2});
            S.dot('d'+j,pt[0],pt[1],6.5,{f:'var(--s1)'});
            S.text('lb'+j,pt[0],322,names[j],{a:'middle',fs:12.5,b:1});
          });
          S.text('sa',115,74,`School A: +28 → +${f(cur.th[0],1)} (B = ${f(cur.B[0],2)})`,{fs:13,c:'var(--s1)',b:1});
        },false,{q:{prompt:'Two schools have the same observed effect y = +20, but School 1 has σ = 15 and School 2 has σ = 5. Which shrinks more toward the group mean?',options:['School 1 (larger σ = 15 gives larger shrinkage weight B = σ² / (σ² + τ²))','School 2 (smaller σ shrinks faster)'],answer:0,why:'Noisier estimates carry less precision, so hierarchical Bayes borrows more strength from the other schools.'}}),
      st(`**The shrinkage fan (BDA3 Fig. 5.6).** As \`τ\` runs from 0 (complete pooling) to 30 (near no pooling), every school fans out smoothly from \`+7.7\` toward its raw observation \`y_j\`. Move the slider above to scrub τ.`,
        ['theta_means = (1.0 - shrink) * y + shrink * mu_hat'],
        S=>{
          const m=S.axes('fn',75,55,600,255,[0,30],[-6,30],{title:'E[θ_j | y, τ] across heterogeneity τ',xl:'between-school SD τ',yt:[[0,'0'],[10,'+10'],[20,'+20'],[30,'+30']]});
          [[0,'A (+28)',1],[6,'G (+18)',3],[3,'D (+7)',4],[4,'E (−1)',2],[2,'C (−3)',5]].forEach(([j,lbl,col])=>{
            S.curve('c'+j,grid.map((t,i)=>m(t,gs[i].th[j])),{c:`var(--s${col})`,w:2.5});
            const ep=m(30,gs[gs.length-1].th[j]);S.text('el'+j,ep[0]+6,ep[1],lbl,{fs:12,c:`var(--s${col})`,b:1});
          });
          const c0=m(tau,-6),c1=m(tau,30);S.line('cur',c0[0],c0[1],c1[0],c1[1],{c:TODO,w:2,dash:1});
        }),
      st('**Marginal likelihood p(y | τ).** We don’t have to guess `τ`! Integrating out `μ` and `θ_1..θ_8` analytically (BDA3 Eq. 5.21) gives the exact posterior over `τ`. Most probability sits at small-to-moderate `τ` (`E[τ | y] ≈ 6.5`).',
        ['return float(0.5 * math.log(v_mu) - 0.5 * float(np.sum(np.log(v_tot))) - 0.5 * quad)','w_tau = np.exp(log_p - logsumexp(log_p))'],
        S=>{
          const maxW=Math.max(...W)*1.15;
          const m=S.axes('wt',75,65,600,235,[0,30],[0,maxW],{title:'Posterior p(τ | y) on Eight Schools (flat prior on τ ∈ [0, 30])',xl:'between-school SD τ',yt:[[0,'0'],[maxW,f(maxW,3)]]});
          S.curve('wp',grid.map((t,i)=>m(t,W[i])),{c:'var(--s1)',w:3.5});
          const c0=m(tau,0),c1=m(tau,maxW*0.95);S.line('cur',c0[0],c0[1],c1[0],c1[1],{c:TODO,w:2,dash:1});
          S.text('wn',380,105,'Data rule out huge τ (> 20),',{fs:13.5});
          S.text('wn2',380,126,'so strong partial pooling is warranted.',{fs:13.5,b:1});
        }),
      st(`**Full hierarchical posterior.** Averaging over the \`τ\` grid pulls School A from **+28** down to **+${f(thPost[0],1)} ± ${f(sdPost[0],1)}** and cuts uncertainty across every school—without ever fixing \`τ\` by hand.`,
        ['theta_post = np.sum(w_tau[:, None] * thetas, axis=0)','theta_var = np.sum(w_tau[:, None] * (sds * sds + (thetas - theta_post[None, :]) ** 2), axis=0)'],
        S=>{
          const m=axS(S);
          Y.forEach((y,j)=>{
            const raw=m(j,y),pt=m(j,thPost[j]),lo=m(j,thPost[j]-sdPost[j]),hi=m(j,thPost[j]+sdPost[j]);
            S.dot('r'+j,raw[0],raw[1],4,{f:'var(--s2)',o:0.45});
            S.line('eb'+j,lo[0],lo[1],hi[0],hi[1],{c:GOOD,w:2.5});
            S.dot('d'+j,pt[0],pt[1],6.5,{f:GOOD});
            S.text('lb'+j,pt[0],322,names[j],{a:'middle',fs:12.5,b:1});
          });
          S.box('fb',390,68,280,42,{t:`School A: +28 → +${f(thPost[0],1)} ± ${f(sdPost[0],1)}`,b:1,fs:13.5,f:mix(3,30),s:GOOD,sw:1.5});
        },false,{q:{prompt:'Why does the marginal variance `Var(θ_j | y)` include both `E[Var(θ_j | y, τ)]` AND `Var(E[θ_j | y, τ])`?',options:['Because uncertainty in τ itself adds variance to θ_j (Law of Total Variance)','To make the posterior variance larger than σ_j²'],answer:0,why:'Conditioning on a single point estimate τ̂ ignores hyperparameter uncertainty; marginalizing over τ via the Law of Total Variance accounts for both sources.'}}),
    ];
  },
});

/* ---------- st_d5_vi ---------- */
X('st_d5_vi',{
  idea:'Mean-field Variational Inference replaces sampling with maximizing the ELBO over a factorized Gaussian. It nails the posterior mean, but reverse KL squeezes marginal variance down to 1 − ρ².',
  params:[{id:'rho',label:'Target correlation ρ',kind:'toggle',options:[0.0,0.5,0.8,0.9,0.95],default:0.9}],
  build({rho}){
    const sOpt=Math.sqrt(1-rho*rho),elboOpt=0.5*Math.log(Math.max(1e-9,1-rho*rho));
    // Analytical ELBO at mu = target_mean, sd = s for correlated 2D Gaussian (unit vars)
    const elboAt=s=>-0.5*Math.log(1-rho*rho)-(s*s)/(1-rho*rho)+1+2*Math.log(s);
    const elboTrueVar=elboAt(1.0);
    const ax2=S=>S.axes('v2',65,55,310,275,[-1.4,4.4],[-3.9,1.9],{title:`Target p(z) vs mean-field q(z) (ρ = ${rho})`,xl:'z₀',yt:[[-3,'−3'],[-1,'−1'],[1,'+1']]});
    return[
      st(`**Optimization replaces sampling.** Target \`p(z)\` is a correlated 2D Gaussian centered at (1.5, −1.0) with \`ρ = ${rho}\`. Mean-field VI approximates it with an axis-aligned factorized Gaussian \`q(z) = N(μ₀, s₀²) N(μ₁, s₁²)\`.`,
        ['quad = float(diff @ target_prec @ diff)','trace_term = float(np.sum(np.diag(target_prec) * var_q))'],
        S=>{
          const m=ax2(S);
          S.curve('p2',ellipse(m,1.5,-1.0,1,1,rho,2),{c:'var(--s1)',w:2.5});
          S.curve('p1',ellipse(m,1.5,-1.0,1,1,rho,1),{c:'var(--s1)',w:1.5,dash:1});
          S.curve('q2',ellipse(m,0,0,1,1,0,2),{c:'var(--s2)',w:2.5});
          S.dot('qm',m(0,0)[0],m(0,0)[1],5,{f:'var(--s2)'});
          S.dot('pm',m(1.5,-1.0)[0],m(1.5,-1.0)[1],5,{f:'var(--s1)'});
          S.text('l1',415,120,'Blue: true posterior p(z)',{fs:13.5,c:'var(--s1)',b:1});
          S.text('l2',415,146,'Orange: initial q(z) = N(0, I)',{fs:13.5,c:'var(--s2)',b:1});
        }),
      st('**The ELBO objective.** Maximizing `ELBO = E_q[log p(z)] + H(q)` minimizes reverse `KL(q || p)`. The energy term pulls `q` toward the high-density peak; the entropy term `H(q)` stops `q` from collapsing to a single point.',
        ['elbo = 0.5 * float(logdet) - 0.5 * quad - 0.5 * trace_term + 0.5 * d + float(np.sum(log_sd_q))'],
        S=>{
          S.box('eb',65,70,630,52,{t:'ELBO(q)  =  E_q[ log p(z) ]   +   H(q)  =  −KL( q ‖ p )  ≤  0',mono:1,fs:13.5,b:1,f:'var(--surface2)',s:'var(--line)',sw:1.5});
          S.box('f1',65,155,295,105,{t:'',f:mix(1,28),s:'var(--s1)',sw:1.5});
          S.text('f1a',82,182,'Energy: E_q[log p(z)]',{b:1,fs:13.5,c:'var(--s1)'});
          S.text('f1b',82,208,'Pulls μ → target mean',{fs:13});
          S.text('f1c',82,232,'Penalizes spilling outside p(z)',{fs:13});
          S.box('f2',400,155,295,105,{t:'',f:mix(3,28),s:GOOD,sw:1.5});
          S.text('f2a',417,182,'Entropy: H(q) = Σ log s_i + const',{b:1,fs:13.5,c:GOOD});
          S.text('f2b',417,208,'Pushes s_i outward',{fs:13});
          S.text('f2c',417,232,'Prevents collapse to a spike',{fs:13});
          S.text('fn',65,295,'Zero gap (ELBO = 0) is only reachable when the true posterior p(z) itself factorizes (ρ = 0).',{fs:13,c:INK2});
        }),
      st('**Reparameterization trick.** To optimize any non-Gaussian `log p(z)` by gradient ascent, rewrite random draws as `z = μ + exp(log_sd) · ε` with fixed noise `ε ~ N(0, I)`. Now `∇log p(z)` flows straight through to `μ` and `log_sd`.',
        ['z_k = mu_q + sd_q * eps[k]','grad_mu = np.mean(grads, axis=0)','grad_log_sd = np.mean(grads * (sd_q[None, :] * eps), axis=0) + 1.0'],
        S=>{
          S.box('b1',55,140,145,56,{t:'ε ~ N(0, I)',mono:1,fs:13.5,f:'var(--surface2)',s:'var(--line)',sw:1.5});
          S.line('a1',200,168,255,168,{w:2.5,arr:1});
          S.box('b2',260,130,215,76,{t:'z = μ + s ⊙ ε',mono:1,fs:14,b:1,f:mix(1,35),s:'var(--s1)',sw:1.5});
          S.line('a2',475,168,530,168,{w:2.5,arr:1});
          S.box('b3',535,140,175,56,{t:'log p(z) + H(q)',mono:1,fs:13.5,f:mix(3,30),s:GOOD,sw:1.5});
          S.text('gr',260,248,'∂ELBO/∂μ = E[∇log p(z)]',{mono:1,fs:13});
          S.text('gr2',260,276,'∂ELBO/∂(log s) = E[∇log p(z) ⊙ (s ⊙ ε)] + 1',{mono:1,fs:13});
        },false,{q:{prompt:'Where does the `+ 1.0` come from in `grad_log_sd = mean(grads * (sd * eps)) + 1.0`?',options:['It is the exact derivative of the Gaussian entropy H(q) = Σ log_sd_i + const with respect to log_sd_i','It is a numerical stability constant like 1e-8'],answer:0,why:'Because entropy depends linearly on log_sd_i, its exact analytical derivative with respect to each log_sd_i is +1.'}}),
      st('**Moving the mean is exact.** Gradient ascent slides `q(z)` straight onto the true target center `(1.5, −1.0)`. Even at `ρ = 0.95`, the quadratic penalty is symmetric around the true mean, so **mean error ≈ 0**!',
        ['mu_q = mu_q + step_lr * m_mu_hat / (np.sqrt(v_mu_hat) + eps_adam)'],
        S=>{
          const m=ax2(S);
          S.curve('p2',ellipse(m,1.5,-1.0,1,1,rho,2),{c:'var(--s1)',w:2.5});
          S.curve('p1',ellipse(m,1.5,-1.0,1,1,rho,1),{c:'var(--s1)',w:1.5,dash:1});
          S.curve('q2',ellipse(m,1.5,-1.0,1,1,0,2),{c:'var(--s2)',w:2.5,dash:1});
          S.dot('qm',m(1.5,-1.0)[0],m(1.5,-1.0)[1],6,{f:GOOD});
          S.text('m1',415,110,'Centered at true mean (1.5, −1.0)!',{fs:13.5,c:GOOD,b:1});
          S.text('m2',415,145,`With true sd = 1.0, circle spills into`,{fs:13});
          S.text('m3',415,166,`low-density corners where p(z) ≈ 0.`,{fs:13});
          S.box('eb',415,200,295,48,{t:`ELBO at s = 1.0:  ${f(elboTrueVar,2)} nats`,mono:1,fs:13,f:mix(2,25),s:BAD,sw:1.5});
        }),
      st(`**Why variance collapses to 1 − ρ².** Reverse KL hates placing \`q\` mass where \`p(z) ≈ 0\`. So \`q\` shrinks its standard deviation from 1.0 down to **\`s* = √(1 − ρ²) = ${f(sOpt,2)}\`** (variance **${f(sOpt*sOpt,2)}**), lifting ELBO from ${f(elboTrueVar,2)} to **${f(elboOpt,2)}** nats!`,
        ['log_sd_q = log_sd_q + step_lr * m_ls_hat / (np.sqrt(v_ls_hat) + eps_adam)'],
        S=>{
          const m=ax2(S);
          S.curve('p2',ellipse(m,1.5,-1.0,1,1,rho,2),{c:'var(--s1)',w:2.5});
          S.curve('p1',ellipse(m,1.5,-1.0,1,1,rho,1),{c:'var(--s1)',w:1.5,dash:1});
          S.curve('q2',ellipse(m,1.5,-1.0,sOpt,sOpt,0,2),{c:'var(--s2)',w:3});
          S.dot('qm',m(1.5,-1.0)[0],m(1.5,-1.0)[1],6,{f:GOOD});
          S.box('eb',415,105,295,52,{t:`Optimal mean-field s* = ${f(sOpt,3)}`,b:1,fs:13.5,f:mix(2,30),s:'var(--s2)',sw:1.5});
          S.box('eb2',415,175,295,52,{t:`Variance ratio = 1 − ρ² = ${f(sOpt*sOpt,2)}×`,b:1,fs:13.5,f:mix(8,25),s:BAD,sw:1.5});
          S.text('en',415,255,`ELBO = ${f(elboOpt,2)} nats (vs ${f(elboTrueVar,2)} at s=1)`,{mono:1,fs:12.5,c:INK2});
        }),
      st(`**The variance-collapse curve.** As correlation \`ρ\` approaches 1, mean-field VI variance \`1 − ρ²\` plunges toward zero. At \`ρ = ${rho}\`, VI reports **${f(100*sOpt*sOpt,0)}%** of the true marginal variance.`,
        ['return mu_q, np.exp(log_sd_q), history'],
        S=>{
          const m=S.axes('vc',80,65,580,235,[0,1],[0,1.08],{title:'Fitted mean-field variance / true variance = 1 − ρ²',xl:'target correlation ρ',yt:[[0,'0'],[0.5,'0.5'],[1,'1.0 (true)']]});
          S.line('tr',m(0,1)[0],m(0,1)[1],m(1,1)[0],m(1,1)[1],{c:'var(--line)',dash:1,w:1.5});
          S.curve('cv',range(49).map(i=>{const r=0.98*i/48;return m(r,1-r*r)}),{c:'var(--s1)',w:3.5});
          const pt=m(rho,1-rho*rho);
          S.dot('mk',pt[0],pt[1],8,{f:BAD});
          S.text('ml',Math.max(120,pt[0]-155),Math.max(95,pt[1]-18),`ρ=${rho} → ${f(1-rho*rho,2)}× true var`,{b:1,fs:13,c:BAD});
        },false,{q:{prompt:'Why does maximizing ELBO (minimizing reverse KL(q || p)) systematically under-estimate variance on correlated posteriors?',options:['Reverse KL is zero-forcing: it severely penalizes placing q(z) where p(z) is tiny, squeezing q inside the narrowest cross-section','Because the reparameterization trick has downward bias'],answer:0,why:'E_q[log(q/p)] blows up wherever q > 0 and p ≈ 0, so an axis-aligned q shrinks to avoid the empty off-diagonal corners.'}}),
    ];
  },
});

/* ---------- st_d6_incident ---------- */
X('st_d6_incident',{
  idea:'Three silent bugs in a Bayesian pipeline pass every smoke check: a missing Hastings Jacobian biases rates −33%, an unsplit R-hat hides stuck modes, and raw lppd picks overfit models.',
  params:[{id:'sigma',label:'Log-normal proposal σ',kind:'toggle',options:[0.2,0.5,1.0],default:0.5}],
  build({sigma}){
    const xs=range(81).map(i=>0.15+17*i/80);
    const trueY=xs.map(x=>gammaPdf(x,3,0.5)),biasY=xs.map(x=>gammaPdf(x,2,0.5));
    const maxG=Math.max(...trueY,...biasY)*1.12;
    const axG=S=>S.axes('ag',75,60,590,235,[0,17],[0,maxG],{title:`Target Gamma(3, 0.5) [mean 6.0] vs biased chain [mean 4.0] (σ = ${sigma})`,xl:'rate parameter x',yt:[[0,'0'],[0.1,'0.1'],[0.2,'0.2']]});
    const degs=[1,2,4,7,10];
    const lppd=[-36.5,-21.2,-19.8,-17.9,-15.8],pwaic=[1.9,2.8,4.9,7.8,11.4],waic=lppd.map((v,i)=>v-pwaic[i]);
    return[
      st('**Three silent failures.** Nothing crashes: acceptance is ~55%, R-hat prints `1.01`, and WAIC picks a high-scoring model. Yet every single one of those numbers is hiding a mathematical bug.',
        ['log_alpha = prop_lp - cur_lp'],
        S=>{
          S.box('c1',55,85,205,125,{t:'',f:mix(8,28),s:BAD,sw:1.5});
          S.text('c1a',157,114,'Bug 1: lognormal_mh',{a:'middle',b:1,fs:13.5,c:BAD});
          S.text('c1b',157,144,'Mean = 4.0 (true 6.0)',{a:'middle',fs:13});
          S.text('c1c',157,172,'−33% rate bias!',{a:'middle',b:1,fs:13,c:BAD});
          S.box('c2',278,85,205,125,{t:'',f:mix(8,28),s:BAD,sw:1.5});
          S.text('c2a',380,114,'Bug 2: split_rhat',{a:'middle',b:1,fs:13.5,c:BAD});
          S.text('c2b',380,144,'Stuck modes → 1.02',{a:'middle',fs:13});
          S.text('c2c',380,172,'Looks converged!',{a:'middle',b:1,fs:13,c:BAD});
          S.box('c3',501,85,205,125,{t:'',f:mix(8,28),s:BAD,sw:1.5});
          S.text('c3a',603,114,'Bug 3: WAIC',{a:'middle',b:1,fs:13.5,c:BAD});
          S.text('c3b',603,144,'Picks degree 10',{a:'middle',fs:13});
          S.text('c3c',603,172,'(true degree = 2)',{a:'middle',b:1,fs:13,c:BAD});
          S.text('sm',55,250,'Every bug passes visual trace inspection and prints clean finite numbers.',{fs:13.5,c:INK2});
        },true),
      st(`**Bug 1: asymmetric proposal.** Multiplying \`x′ = x · exp(z)\` has proposal density \`q(x′ | x) ∝ 1 / x′\`—NOT symmetric! Omitting the Hastings ratio converges to \`π(x) / x = Gamma(2, 0.5)\` (mean **4.0**) at EVERY step size \`σ = ${sigma}\`.`,
        ['x_prop = x * math.exp(z)','log_alpha = prop_lp - cur_lp'],
        S=>{
          const m=axG(S);
          S.curve('tr',xs.map((x,i)=>m(x,trueY[i])),{c:'var(--s1)',w:2.2,dash:1,o:0.65});
          S.curve('bi',xs.map((x,i)=>m(x,biasY[i])),{c:BAD,w:3.5});
          S.line('m6',m(6,0)[0],m(6,0)[1],m(6,maxG*0.85)[0],m(6,maxG*0.85)[1],{c:'var(--s1)',dash:1});
          S.line('m4',m(4,0)[0],m(4,0)[1],m(4,maxG*0.85)[0],m(4,maxG*0.85)[1],{c:BAD,dash:1});
          S.text('lt',m(6,0)[0]+8,95,'True Gamma(3, 0.5): mean 6.0',{fs:13,c:'var(--s1)',b:1});
          S.text('lb',m(4,0)[0]+8,125,'Buggy chain π(x)/x: mean 4.0',{fs:13,c:BAD,b:1});
        },true),
      st('**Fix 1: add +log(x′) − log(x).** Because `q(x | x′) / q(x′ | x) = (1/x) / (1/x′) = x′ / x`, adding `log_hastings = log(x_prop) - log(x)` restores detailed balance and shifts the stationary distribution right back to **mean 6.0**!',
        ['log_hastings = math.log(x_prop) - math.log(x)','log_alpha = prop_lp - cur_lp + log_hastings'],
        S=>{
          const m=axG(S);
          S.curve('bi',xs.map((x,i)=>m(x,biasY[i])),{c:BAD,w:1.8,dash:1,o:0.35});
          S.curve('tr',xs.map((x,i)=>m(x,trueY[i])),{c:GOOD,w:3.5});
          S.line('m6',m(6,0)[0],m(6,0)[1],m(6,maxG*0.85)[0],m(6,maxG*0.85)[1],{c:GOOD,dash:1});
          S.text('lt',m(6,0)[0]+8,95,'Fixed chain matches Gamma(3, 0.5): mean 6.0',{fs:13.5,c:GOOD,b:1});
        },false,{q:{prompt:'If you run `lognormal_mh` WITHOUT the Hastings correction for 1,000,000 steps instead of 5,000, what happens to the −33% bias?',options:['It stays at −33% forever—the stationary distribution itself is wrong (π(x)/x)','It disappears once the chain mixes longer'],answer:0,why:'More samples only converge more precisely to the wrong stationary distribution π(x)/x unless the asymmetric Hastings ratio is included.'}}),
      st('**Bug 2: blind R-hat.** The broken `compute_split_rhat` forgets to split chains in half AND drops the factor `n` from `B = n · var(means)`. That shrinks between-chain variance by `1/n`, reporting `R̂ ≈ 1.02` even when chains are frozen in two opposite modes!',
        ['b = float(np.var(chain_means, ddof=1))','var_hat = ((n - 1.0) / n) * w + b / n'],
        S=>{
          S.bars('rb',110,280,[1.00,1.02,1.00],{w:110,g:55,h:170,max:6.0,n:2,l:['Converged','Stuck in 2 modes','Drifting trend'],t:v=>f(v,2),title:'Broken compute_split_rhat (misses every failure!)'});
          S.line('al',90,250,620,250,{c:TODO,dash:1,w:2});
          S.text('at',510,236,'alarm > 1.05',{fs:12.5,c:TODO,b:1});
        },true),
      st('**Fix 2: split chains & scale B by n.** Splitting each chain into halves (`2M` half-chains of length `n = N // 2`) and computing `B = n * var(half_means, ddof=1)` immediately raises the alarm on both stuck modes (`R̂ > 6`) and drifting trends (`R̂ > 2`).',
        ['halves = np.concatenate([arr[:, :n], arr[:, n:2 * n]], axis=0)','b = n * float(np.var(half_means, ddof=1))'],
        S=>{
          S.bars('rb',110,280,[1.00,5.80,2.45],{w:110,g:55,h:170,max:6.2,f:(_,i)=>i===0?GOOD:BAD,l:['Converged','Stuck in 2 modes','Drifting trend'],t:v=>f(v,2),title:'Fixed split-R̂ flags both stuck modes and non-stationary drift'});
          S.line('al',90,251,620,251,{c:TODO,dash:1,w:2});
          S.text('at',510,237,'alarm > 1.05',{fs:12.5,c:TODO,b:1});
        }),
      st('**Bug 3: raw in-sample lppd.** `select_model_waic` returns raw log pointwise predictive density `lppd` without penalizing complexity. Adding more polynomial terms always fits training noise better, so degree 10 wins every time.',
        ['lppd = float(np.sum(logsumexp(ll, axis=0) - math.log(s)))','return lppd'],
        S=>{
          const m=S.axes('wm',80,65,580,235,[1,10],[-40,-12],{title:'In-sample lppd climbs monotonically with complexity (wrong!)',xl:'polynomial degree (true = 2)',yt:[[-35,'−35'],[-25,'−25'],[-15,'−15']]});
          S.curve('lp',degs.map((d,i)=>m(d,lppd[i])),{c:BAD,w:3.5});
          const p10=m(10,lppd[4]);S.dot('pk',p10[0],p10[1],8,{f:BAD});
          S.text('pl',455,105,'Buggy lppd picks degree 10!',{fs:13.5,c:BAD,b:1});
        },true),
      st('**Fix 3: subtract p_waic.** Subtracting the posterior log-likelihood variance `p_waic = Σ_i Var_s(log p(y_i | θ_s))` penalizes overparameterized models whose predictions wiggle wildly across posterior draws—peaking cleanly at **degree 2**!',
        ['p_waic = float(np.sum(np.var(ll, axis=0, ddof=1)))','return float(lppd - p_waic)'],
        S=>{
          const m=S.axes('wm',80,65,580,235,[1,10],[-40,-12],{title:'elpd_waic = lppd − p_waic peaks at true degree 2',xl:'polynomial degree (true = 2)',yt:[[-35,'−35'],[-25,'−25'],[-15,'−15']]});
          S.curve('lp',degs.map((d,i)=>m(d,lppd[i])),{c:BAD,w:2,dash:1,o:0.45});
          S.curve('wa',degs.map((d,i)=>m(d,waic[i])),{c:GOOD,w:3.5});
          const p2=m(2,waic[1]);S.dot('pk',p2[0],p2[1],8,{f:GOOD});
          S.text('pl',185,140,'Fixed WAIC picks true degree 2!',{fs:13.5,c:GOOD,b:1});
        },false,{q:{prompt:'Why does `p_waic = sum_i Var_s(log p(y_i | θ_s))` measure effective parameter count?',options:['Overfit models are sensitive to posterior fluctuations in their extra parameters, creating high variance in pointwise log-likelihoods','Because every extra parameter adds exactly 1.0 to the prior variance'],answer:0,why:'High posterior variance in pointwise log-likelihoods signals leverage and sensitivity to individual data points—the Bayesian hallmark of overfitting.'}}),
    ];
  },
});
})();
