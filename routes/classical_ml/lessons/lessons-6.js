/* Act 6 of Route 3 (Classical ML): Interpretability, Anomaly Detection, Ensembling & Production ML. */
(()=>{const{X,st,f,rng,sum,range,mix,heat}=Explain;
const INK2='var(--ink2)',GOOD='var(--good)',BAD='var(--bad)',TODO='var(--todo)',LINE='var(--line)';
const randn=r=>{const u=Math.max(1e-12,r()),v=r();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v)};
const mean=a=>sum(a)/a.length,sig=z=>1/(1+Math.exp(-z));
const shuffle=(a,r)=>{const b=[...a];for(let i=b.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[b[i],b[j]]=[b[j],b[i]]}return b};
const solve2=(a,b,c,p,q)=>{const D=a*c-b*b;return[(c*p-b*q)/D,(a*q-b*p)/D]};
/* horizontal bars with labels on the left */
const hbars=(S,id,x,y,rows,o={})=>{const w=o.w??360,h=o.h??26,g=o.g??12,max=o.max??Math.max(...rows.map(r=>r[1]));
 rows.forEach(([l,v,c],i)=>{const Y=y+i*(h+g),L=Math.max(2,v/max*w);S.text(`${id}l${i}`,x-10,Y+h/2,l,{a:'end',fs:13});S.box(`${id}b${i}`,x,Y,L,h,{f:c||'var(--s1)',r:2});S.text(`${id}v${i}`,x+L+8,Y+h/2,(o.t||(q=>f(q,2)))(v),{fs:13,b:1})})};

/* ---------- ml_f1_shap ---------- */
X('ml_f1_shap',{idea:'Permutation importance asks what breaks when a feature is scrambled. Shapley values split one prediction fairly by averaging a feature’s contribution over every order of arrival.',
params:[{id:'inter',label:'Interaction strength c',kind:'toggle',options:[0,4,8],default:4}],
build({inter}){
 const c=inter,fn=(a,b,z)=>3*a+2*b+c*a*b+0*z,r=rng(11);
 const rows=range(60).map(()=>[randn(r),randn(r),randn(r)]),y=rows.map(q=>fn(...q)),my=mean(y),ss=sum(y.map(v=>(v-my)**2));
 const pi=range(3).map(j=>mean(range(20).map(()=>{const col=shuffle(rows.map(q=>q[j]),r);return sum(rows.map((q,i)=>{const z=[...q];z[j]=col[i];return(y[i]-fn(...z))**2}))/ss})));
 const v=m=>fn(m&1?1:0,m&2?1:0,m&4?1:0),V=range(8).map(v),W=[1/3,1/6,1/3],bits=m=>(m&1)+((m>>1)&1)+((m>>2)&1);
 const phi=range(3).map(i=>sum(range(8).filter(m=>!(m&(1<<i))).map(m=>W[bits(m)]*(V[m|(1<<i)]-V[m]))));
 const names=['x0','x1','x2'],lab=['∅','{0}','{1}','{0,1}','{2}','{0,2}','{1,2}','all'],shown=rows.slice(0,5),sc=shuffle(range(5),rng(5)),top=Math.max(...V);
 return[
 st(`**A toy model we can read.** \`f(x) = 3·x0 + 2·x1 + ${c}·x0·x1 + 0·x2\`. We explain the row \`x = (1, 1, 1)\`, whose prediction is **${f(V[7],0)}**, against a baseline row of zeros, whose prediction is **0**. The third feature is a dummy.`,['v[mask] = float(np.mean(predict_fn(X_coal)))'],S=>{
  S.text('t',60,40,'Toy model: terms that make up the prediction for x = (1, 1, 1)',{b:1});
  hbars(S,'m',190,80,[['3·x0',3,'var(--s1)'],['2·x1',2,'var(--s2)'],[`${c}·x0·x1`,c,'var(--s4)'],['0·x2',0,'var(--s3)'],['f(x)',V[7],'var(--ink2)']],{max:13,w:400,t:q=>f(q,0)});
  S.text('n',60,310,c?'Who owns the interaction term? Neither x0 nor x1 earns it alone.':'With no interaction, every term has one clear owner.',{fs:13.5,c:INK2})}),
 st(`**Permutation importance: scramble one column.** Shuffle \`x0\` across rows and keep everything else. The link between \`x0\` and the target is broken, and we measure how far the score falls.`,['X_perm[:, j] = orig_col[rng.permutation(n)]','drops[r] = baseline - score'],S=>{
  S.mat('a',90,95,shown,{cw:58,cl:names,title:'original rows'});
  S.mat('b',430,95,shown.map((q,i)=>[shown[sc[i]][0],q[1],q[2]]),{cw:58,cl:names,title:'x0 shuffled',s:(q,i,j)=>j===0?BAD:undefined});
  S.line('ar',300,170,405,170,{arr:1,w:2});S.text('art',352,152,'shuffle x0',{a:'middle',fs:12.5});
  S.text('n',90,290,'First 5 of 60 toy rows. Same values in the column, wrong rows.',{fs:13,c:INK2})}),
 st(`**The drop is the importance.** Averaged over 20 shuffles, R² falls by **${f(pi[0],2)}** for \`x0\`, **${f(pi[1],2)}** for \`x1\`, and exactly **0** for the dummy. This describes the *whole dataset*, not one prediction.`,['importances[j] = float(np.mean(drops))'],S=>{
  S.bars('p',150,290,pi,{w:90,g:60,h:190,max:2.4,l:names,title:'Permutation importance (drop in R², 60 toy rows)',ty:46,f:(_,i)=>`var(--s${i+1})`});
  S.text('n',150,335,'A drop above 1 means the scrambled model is worse than predicting the mean.',{fs:12.5,c:INK2})}),
 st(`**Shapley: try every coalition.** Reveal only some features and leave the rest at the baseline. With 3 features there are \`2³ = 8\` coalitions. Revealing \`x0\` alone gives **${V[1]}**, \`x1\` alone gives **${V[2]}**, both together give **${V[3]}**.`,['if mask & (1 << j):','X_coal[:, j] = x[j]','v[mask] = float(np.mean(predict_fn(X_coal)))'],S=>{
  S.bars('v',70,290,V,{w:56,g:22,h:200,max:14,l:lab,t:q=>f(q,0),title:'v(S): prediction when only the features in S are revealed',ty:44,f:(_,m)=>m===3||m===7?'var(--s4)':'var(--s1)'})}),
 st(`**Order decides who gets the credit.** If \`x0\` arrives first it adds **3**. If it arrives after \`x1\` it adds **${3+c}**${c?', because the interaction switches on':' again, because nothing interacts'}. Averaging over all orders gives \`φ0 = ${f(phi[0],0)}\` and \`φ1 = ${f(phi[1],0)}\`${c?': the interaction is split in half':''}.`,['phi[i] += weights[s] * (v[mask | bit] - v[mask])'],S=>{
  const seg=(id,y,parts)=>{let x=200;parts.forEach(([t,q,k],i)=>{const w=q/13*470;S.box(id+i,x,y,Math.max(w,2),44,{t:w>40?t:'',f:mix(k,45),fs:13,b:1});x+=w+4})};
  S.text('t',60,44,'Two arrival orders, same total',{b:1});
  S.text('o1',185,102,'x0, then x1',{a:'end'});seg('p',80,[[`x0: +3`,3,1],[`x1: +${2+c}`,2+c,2]]);
  S.text('o2',185,172,'x1, then x0',{a:'end'});seg('q',150,[[`x1: +2`,2,2],[`x0: +${3+c}`,3+c,1]]);
  S.text('o3',185,252,'average',{a:'end',b:1});seg('r',230,[[`φ0 = ${f(phi[0],0)}`,phi[0],1],[`φ1 = ${f(phi[1],0)}`,phi[1],2]]);
  S.text('n',60,320,'The dummy x2 adds 0 in every order, so φ2 = 0.',{fs:13,c:INK2})},false,{q:{prompt:'What do the three Shapley values add up to for this row?',options:['Exactly the prediction minus the baseline prediction','The R² of the model','Always 1, because they are shares'],answer:0,why:'In every order, the contributions climb from the baseline to the full prediction. So each order sums to f(x) minus the baseline, and so does their average.'}}),
 st(`**Partial dependence hides interactions.** The average curve for \`x0\` has slope **3**. Individual rows (ICE curves) have slope \`3 + ${c}·x1\`, from **${f(3-1.5*c,0)}** to **${f(3+1.5*c,0)}**. ${c?'An average can look calm while individual rows go in opposite directions.':'With c = 0 all rows agree, so the average tells the full story.'}`,['X_mod[:, int(feature_idx)] = val','pdp[idx] = float(np.mean(predict_fn(X_mod)))'],S=>{
  const m=S.axes('ax',90,60,520,250,[-2,2],[-34,34],{title:'Prediction as x0 varies (each thin line is one row)',xl:'x0',yt:[[-30,'−30'],[0,'0'],[30,'30']]});
  [-1.5,-0.5,0.5,1.5].forEach((b,i)=>S.curve('i'+i,[-2,2].map(a=>m(a,(3+c*b)*a)),{c:'var(--s2)',w:1.8}));
  S.curve('pd',[-2,2].map(a=>m(a,3*a)),{c:'var(--s1)',w:4});
  S.text('k1',625,150,'average (PDP)',{fs:12.5,b:1,c:'var(--s1)'});S.text('k2',625,172,'single rows (ICE)',{fs:12.5,b:1,c:'var(--s2)'})}),
 st(`**On real white wines.** For a linear quality model, both methods agree that residual sugar, density and alcohol matter most. But sugar and density are correlated at **0.85**, so they share credit. Read correlated features as a group.`,['baseline = float(metric_fn(y, predict_fn(X)))'],S=>{
  const n=['sugar','density','alcohol','volatile acid','pH','sulphates'],a=[36.1,28.9,22.3,10.9,1.4,0.4],b=[30.8,26.9,21.2,11.6,6.3,3.2];
  S.bars('a',70,290,a,{w:42,g:66,h:190,max:40,t:q=>f(q,0),title:'Share of total importance (%), measured in this mission’s experiment',ty:36,l:n});
  S.bars('b',114,290,b,{w:42,g:66,h:190,max:40,t:q=>f(q,0),n:2});
  S.text('k1',430,66,'permutation',{b:1,fs:13,c:'var(--s1)'});S.text('k2',550,66,'mean |Shapley|',{b:1,fs:13,c:'var(--s2)'})})]}});

/* ---------- ml_f2_isolation ---------- */
X('ml_f2_isolation',{idea:'Isolation Forest finds points that random cuts separate quickly. LOF finds points that are lonelier than their own neighbors. They catch different kinds of strange.',
params:[{id:'k',label:'LOF neighbors k',kind:'toggle',options:[4,8,12],default:8}],
build({k}){
 const r=rng(3),P=[];
 for(let i=0;i<40;i++)P.push([2+0.16*randn(r),2+0.16*randn(r)]);
 for(let i=0;i<40;i++)P.push([6+0.95*randn(r),4+0.95*randn(r)]);
 P.push([2.95,2.75]);P.push([1.2,7.2]);const N=P.length,L=N-2,G=N-1;
 const D=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
 const nb=P.map((p,i)=>range(N).filter(j=>j!==i).sort((a,b)=>D(p,P[a])-D(p,P[b])).slice(0,k)),kd=nb.map((n,i)=>D(P[i],P[n[k-1]]));
 const lrd=nb.map((n,i)=>1/mean(n.map(j=>Math.max(kd[j],D(P[i],P[j]))))),lof=nb.map((n,i)=>mean(n.map(j=>lrd[j]))/lrd[i]);
 const mu=[0,1].map(d=>mean(P.map(p=>p[d]))),cv=(a,b)=>mean(P.map(p=>(p[a]-mu[a])*(p[b]-mu[b]))),A=cv(0,0),B=cv(0,1),C=cv(1,1),det=A*C-B*B;
 const mah=P.map(([x,y])=>{const a=x-mu[0],b=y-mu[1];return Math.sqrt((C*a*a-2*B*a*b+A*b*b)/det)});
 const cn=n=>n<=1?0:n===2?1:2*(Math.log(n-1)+0.5772156649)-2*(n-1)/n,ri=rng(7);
 const path=(q,set,d,cuts,bx)=>{if(set.length<=1||d>=7)return d+cn(set.length);const j=ri()<0.5?0:1,v=set.map(i=>P[i][j]),lo=Math.min(...v),hi=Math.max(...v),t=lo+ri()*(hi-lo),left=P[q][j]<t;
  const nx=set.filter(i=>(P[i][j]<t)===left);if(cuts){cuts.push([j,t,[...bx]]);bx[left?2*j+1:2*j]=t}return nx.length===set.length?d+cn(set.length):path(q,nx,d+1,cuts,bx)};
 const avg=q=>mean(range(200).map(()=>path(q,range(N),0))),mid=range(40).sort((a,b)=>D(P[a],[2,2])-D(P[b],[2,2]))[0],hN=avg(mid),hL=avg(L),hG=avg(G);
 const one=q=>{let best=null;for(let t=0;t<40;t++){const c=[];const d=path(q,range(N),0,c,[0,9,0,8.5]);if(!best||Math.abs(c.length-(q===G?2:6))<Math.abs(best.length-(q===G?2:6)))best=c}return best},cG=one(G),cN=one(mid);
 const cN0=cn(N),score=h=>2**(-h/cN0),px=(ox,sc)=>([x,y])=>[ox+x*sc,340-y*sc];
 const plot=(S,id,ox,sc,hi=1)=>{const m=px(ox,sc);S.box(id+'bg',ox,340-8.5*sc,9*sc,8.5*sc,{f:'var(--surface2)'});P.forEach((p,i)=>{const[a,b]=m(p);S.dot(id+i,a,b,i>=L?6:3.6,{f:i===G?BAD:i===L?TODO:i<40?'var(--s1)':'var(--s3)',sw:1})});return m};
 return[
 st(`**Two kinds of strange (toy data).** A tight cluster, a loose cluster, and two anomalies. The red point is far from everything: a **global** outlier. The orange point sits near the tight cluster, close by ordinary standards but far outside its neighbors’ spacing: a **local** outlier.`,['X = np.asarray(X, dtype=np.float64)'],S=>{
  plot(S,'p',60,37);S.text('t',60,14,'82 toy points',{b:1});
  S.dot('k0',450,110,6,{f:'var(--s1)'});S.text('k0t',468,110,'tight cluster (40 points)');S.dot('k1',450,145,6,{f:'var(--s3)'});S.text('k1t',468,145,'loose cluster (40 points)');
  S.dot('k2',450,180,7,{f:TODO});S.text('k2t',468,180,'local outlier');S.dot('k3',450,215,7,{f:BAD});S.text('k3t',468,215,'global outlier')}),
 st(`**Mahalanobis distance: one ellipse for everything.** It measures distance from the overall mean in units of the overall spread. The global outlier scores **${f(mah[G],1)}**. The local one scores only **${f(mah[L],1)}**, less than ordinary points in the tight cluster (**${f(mah[mid],1)}**).`,['sol = np.linalg.solve(cov_reg, diff.T)','dist = np.sqrt(sq)'],S=>{
  const m=plot(S,'p',60,37),l1=Math.sqrt(A),l21=B/l1,l22=Math.sqrt(C-l21*l21);S.text('t',60,14,'Curve of equal Mahalanobis distance (1.5)',{b:1});
  S.curve('el',range(49).map(i=>{const t=i/48*2*Math.PI,a=1.5*Math.cos(t),b=1.5*Math.sin(t);return m([mu[0]+l1*a,mu[1]+l21*a+l22*b])}),{c:'var(--s4)',w:2.5});
  hbars(S,'b',560,120,[['global outlier',mah[G],BAD],['local outlier',mah[L],TODO],['tight cluster',mah[mid],'var(--s1)']],{w:130,max:6.2,t:q=>f(q,1)})}),
 st(`**Isolation Forest: count the cuts.** Pick a random feature and a random threshold, keep the side with your point, repeat. In these example trees the global outlier is alone after **${cG.length}** cuts, while a point inside the tight cluster needs **${cN.length}**.`,['feat = int(valid[int(rng.integers(0, len(valid)))])','thr = float(rng.uniform(mins[feat], maxs[feat]))'],S=>{
  [['a',40,cG,G,'global outlier'],['b',400,cN,mid,'inside the tight cluster']].forEach(([id,ox,cu,q,t])=>{const m=plot(S,id,ox,34);cu.forEach(([j,v,b],i)=>{const[p1,p2]=j?[m([b[0],v]),m([b[1],v])]:[m([v,b[2]]),m([v,b[3]])];S.line(id+'c'+i,...p1,...p2,{c:'var(--ink)',w:1.6})});
   const[a,b]=m(P[q]);S.dot(id+'h',a,b,10,{f:'none',s:'var(--ink)',sw:2});S.text(id+'t',ox,30,`${t}: ${cu.length} cuts`,{b:1,fs:13.5})})}),
 st(`**Average over 200 random trees.** Mean depth is **${f(hG,1)}** for the global outlier, **${f(hL,1)}** for the local one and **${f(hN,1)}** inside the tight cluster. The score \`2^(−h/c)\` turns short paths into high scores: **${f(score(hG),2)}**, **${f(score(hL),2)}**, **${f(score(hN),2)}**.`,['total += _path_lengths_batch(tree, X, 0)','return np.power(2.0, -avg_h / cn)'],S=>{
  const L3=['global','local','inside'],col=(_,i)=>[BAD,TODO,'var(--s1)'][i];
  S.bars('h',70,290,[hG,hL,hN],{w:60,g:36,h:190,max:12,t:q=>f(q,1),l:L3,f:col,title:'mean path length h',ty:46});
  S.bars('s',430,290,[score(hG),score(hL),score(hN)],{w:60,g:36,h:190,max:1,l:L3,f:col,title:'anomaly score',ty:46})}),
 st(`**LOF: compare with your neighbors.** The circle reaches each point’s ${k}th neighbor. The local outlier needs a radius of **${f(kd[L],2)}** while its neighbors need about **${f(mean(nb[L].map(j=>kd[j])),2)}**. In the loose cluster, a radius of **${f(mean(range(40).map(i=>kd[40+i])),2)}** is normal.`,['reach = np.maximum(k_dist[nbrs], nbr_dists)','lrd = 1.0 / np.maximum(np.mean(reach, axis=1), 1e-12)'],S=>{
  const m=plot(S,'p',60,37),q=range(40).map(i=>i+40).sort((a,b)=>D(P[a],[6,4])-D(P[b],[6,4]))[0],[a,b]=m(P[L]),[c,d]=m(P[q]),n0=nb[L][0],[e,g]=m(P[n0]);
  S.text('t',60,14,`Radius to the ${k}th neighbor`,{b:1});S.dot('c1',a,b,kd[L]*37,{f:'none',s:TODO,sw:2});S.dot('c2',c,d,kd[q]*37,{f:'none',s:'var(--s3)',sw:2});S.dot('c3',e,g,kd[n0]*37,{f:'none',s:'var(--s1)',sw:2});
  hbars(S,'b',590,120,[['local outlier',kd[L],TODO],['its nearest neighbor',kd[n0],'var(--s1)'],['loose cluster point',kd[q],'var(--s3)']],{w:110,max:1.6})}),
 st(`**The ratio exposes it.** LOF divides the neighbors’ density by the point’s own. About 1 is normal. The local outlier scores **${f(lof[L],1)}** and the global one **${f(lof[G],1)}**, while points in *both* clusters stay near 1, even though the clusters have very different densities.`,['lof = np.mean(lrd[nbrs], axis=1) / lrd'],S=>{
  S.bars('l',110,290,[mean(lof.slice(0,40)),mean(lof.slice(40,80)),lof[L],lof[G]],{w:80,g:50,h:190,max:Math.max(lof[L],lof[G])*1.05,t:q=>f(q,1),l:['tight cluster','loose cluster','local outlier','global outlier'],f:(_,i)=>['var(--s1)','var(--s3)',TODO,BAD][i],title:`Local Outlier Factor (k = ${k}, cluster values are averages)`,ty:46})},false,{q:{prompt:'Why does one fixed distance threshold fail on this data?',options:['A distance that is normal in the loose cluster is extreme next to the tight one','Distances cannot be computed when clusters have different sizes','Outliers always have smaller distances than normal points'],answer:0,why:'Density varies from place to place. LOF adapts by judging every point against the density around its own neighbors.'}}),
 st(`**On real tumours the ranking changes.** The experiment hides 20 malignant tumours among 357 benign ones, with no labels. Isolation Forest leads, because these anomalies are extreme overall and not locally hidden. Choose the detector for the kind of strange you expect.`,['class IsolationForest:'],S=>{
  S.text('t',60,60,'ROC-AUC for finding malignant tumours (0.5 = guessing)',{b:1});
  hbars(S,'b',200,100,[['Isolation Forest',0.951,'var(--s1)'],['LOF (k = 15)',0.910,'var(--s3)'],['Mahalanobis',0.900,'var(--s4)']],{max:1,w:440,h:34,g:18})})]}});

/* ---------- ml_f3_stacking ---------- */
X('ml_f3_stacking',{idea:'A stack learns how much to trust each model. That only works if it judges them on rows they were not trained on.',
params:[{id:'folds',label:'Folds',kind:'toggle',options:[2,5,10],default:5}],
build({folds}){
 const r=rng(41),N=20,xs=range(N).map(i=>(i+0.5)/N*4),ys=xs.map(x=>1+1.2*x+0.9*randn(r));
 const lin=idx=>{const a=mean(idx.map(i=>xs[i])),b=mean(idx.map(i=>ys[i])),w=sum(idx.map(i=>(xs[i]-a)*(ys[i]-b)))/sum(idx.map(i=>(xs[i]-a)**2));return x=>b+w*(x-a)};
 const nn=idx=>x=>ys[idx.reduce((b,i)=>Math.abs(xs[i]-x)<Math.abs(xs[b]-x)?i:b,idx[0])];
 const all=range(N),perm=shuffle(all,rng(21)),fold=all.map(i=>perm.indexOf(i)%folds),L=lin(all),K=nn(all);
 const zin=all.map(i=>[L(xs[i]),K(xs[i])]),zo=all.map(i=>{const t=all.filter(j=>fold[j]!==fold[i]);return[lin(t)(xs[i]),nn(t)(xs[i])]});
 const meta=Z=>{const m0=mean(Z.map(z=>z[0])),m1=mean(Z.map(z=>z[1])),my=mean(ys),c=(a,b)=>sum(all.map(i=>a(i)*b(i))),A=i=>Z[i][0]-m0,B=i=>Z[i][1]-m1,Y=i=>ys[i]-my;const[w0,w1]=solve2(c(A,A)+0.05,c(A,B),c(B,B)+0.05,c(A,Y),c(B,Y));return[w0,w1,my-w0*m0-w1*m1]};
 const wi=meta(zin),wo=meta(zo),rt=rng(77),tx=range(400).map(()=>rt()*4),ty=tx.map(x=>1+1.2*x+0.9*randn(rt)),rm=g=>Math.sqrt(mean(tx.map((x,i)=>(ty[i]-g(x))**2)));
 const eL=rm(L),eK=rm(K),eI=rm(x=>wi[0]*L(x)+wi[1]*K(x)+wi[2]),eO=rm(x=>wo[0]*L(x)+wo[1]*K(x)+wo[2]);
 const table=(S,Z,t)=>{S.mat('z',120,86,range(8).map(i=>[ys[i],Z[i][0],Z[i][1]]),{cw:88,ch:26,cl:['actual y','linear','1-NN'],title:t,f:(v,i,j)=>j===0?'var(--surface2)':mix(Math.abs(v-ys[i])<1e-9?3:2,Math.abs(v-ys[i])<1e-9?45:Math.min(50,10+22*Math.abs(v-ys[i]))),t:v=>f(v,2)})};
 return[
 st(`**Two very different models (toy data).** Twenty noisy points around a straight line. The linear model captures the trend. The 1-nearest-neighbor model jumps through every point, noise included.`,['model.fit(X, y)','fitted_full_models.append(model)'],S=>{
  const m=S.axes('ax',90,50,560,270,[0,4],[-1,8],{title:'20 toy training points and two fitted models',xl:'x',yt:[[0,'0'],[4,'4'],[8,'8']]});
  S.curve('k',range(161).map(i=>m(i/40,K(i/40))),{c:BAD,w:2});S.curve('l',[0,4].map(x=>m(x,L(x))),{c:'var(--s1)',w:3});all.forEach(i=>S.dot('p'+i,...m(xs[i],ys[i]),5,{f:'var(--ink2)'}));
  S.text('k1',110,72,'1-nearest-neighbor',{b:1,c:BAD,fs:13});S.text('k2',110,94,'linear',{b:1,c:'var(--s1)',fs:13})}),
 st(`**The trap: grading models on their own homework.** Predict the training rows, and 1-NN finds each row itself. Its predictions equal the answers **exactly** (green). The linear model makes honest errors and looks worse.`,['meta_w = np.linalg.solve(A, Zc.T @ yc)'],S=>{
  table(S,zin,'In-sample predictions, first 8 rows');S.text('n1',450,150,'1-NN error: 0.00',{b:1,c:BAD,fs:15});S.text('n2',450,182,`linear RMSE: ${f(Math.sqrt(mean(all.map(i=>(zin[i][0]-ys[i])**2))),2)}`,{fs:15});S.text('n3',450,226,'A meta-learner trained on this',{fs:13,c:INK2});S.text('n4',450,246,'table will trust 1-NN blindly.',{fs:13,c:INK2})}),
 st(`**Out-of-fold predictions.** Deal the rows into **${folds}** folds. To predict one fold, train every model on the other ${folds-1}. Repeat until each row has a prediction from models that never saw it.`,['tr_idx = np.concatenate([folds[j] for j in range(k) if j != f_idx])','Z_oof[val_idx, j] = np.asarray(model.predict(X_val), dtype=np.float64)'],S=>{
  const ch=Math.min(34,200/folds-3);S.text('t',110,40,`${folds} rounds: each column is one of the 20 rows`,{b:1});
  range(folds).forEach(a=>{S.text('r'+a,100,70+a*(ch+3)+ch/2,`round ${a+1}`,{a:'end',fs:12.5,c:INK2});all.forEach(i=>S.box(`c${a}_${i}`,110+i*28,70+a*(ch+3),25,ch,{f:fold[i]===a?mix(2,60):mix(1,22)}))});
  S.box('k1',110,300,20,20,{f:mix(1,22)});S.text('k1t',138,310,'used for training',{fs:13});S.box('k2',290,300,20,20,{f:mix(2,60)});S.text('k2t',318,310,'predicted, never seen',{fs:13})}),
 st(`**Now the table tells the truth.** Out of fold, 1-NN has to use a *different* point as its answer. Its error is **${f(Math.sqrt(mean(all.map(i=>(zo[i][1]-ys[i])**2))),2)}**, against **${f(Math.sqrt(mean(all.map(i=>(zo[i][0]-ys[i])**2))),2)}** for the linear model.`,['X_val = X[val_idx]','model.fit(X_tr, y_tr)'],S=>{
  table(S,zo,'Out-of-fold predictions, first 8 rows');S.text('n1',450,150,`1-NN RMSE: ${f(Math.sqrt(mean(all.map(i=>(zo[i][1]-ys[i])**2))),2)}`,{b:1,fs:15});S.text('n2',450,182,`linear RMSE: ${f(Math.sqrt(mean(all.map(i=>(zo[i][0]-ys[i])**2))),2)}`,{b:1,fs:15,c:GOOD});S.text('n3',450,226,'No more perfect matches.',{fs:13,c:INK2})}),
 st(`**The meta-learner sets the weights.** It is a small ridge regression from the prediction table to \`y\`. In-sample it gives 1-NN a weight of **${f(wi[1],2)}**. Out of fold it gives 1-NN **${f(wo[1],2)}** and the linear model **${f(wo[0],2)}**.`,['A = Zc.T @ Zc + lam * np.eye(m_count, dtype=np.float64)','meta_w = np.linalg.solve(A, Zc.T @ yc)'],S=>{
  const mx=1.25,o={w:80,g:40,h:150,max:mx,l:['linear','1-NN'],f:(_,i)=>i?BAD:'var(--s1)',ty:60};
  S.bars('a',100,260,wi.slice(0,2),{...o,title:'trained in-sample',ly:44});S.bars('b',430,260,wo.slice(0,2),{...o,title:'trained out of fold',ly:44})},false,{q:{prompt:'Why does the in-sample meta-learner prefer 1-NN?',options:['On its own training rows, 1-NN is never wrong, so it looks like a perfect model','1-NN is the more accurate model on new data','Ridge regression always prefers the last column'],answer:0,why:'1-NN looks up the row itself. That perfect score says nothing about new rows, where it copies a neighbor’s noise.'}}),
 st(`**The bill arrives on new data.** On 400 new toy points, the in-sample stack has RMSE **${f(eI,2)}**, no better than 1-NN alone (**${f(eK,2)}**). The out-of-fold stack gets **${f(eO,2)}**, close to the linear model’s **${f(eL,2)}** (the noise floor is 0.90).`,['return Z_test @ np.asarray(meta_w, dtype=np.float64) + float(meta_b)'],S=>{
  S.text('t',60,56,'RMSE on 400 new toy points (lower is better)',{b:1});hbars(S,'b',230,90,[['1-NN alone',eK,BAD],['in-sample stack',eI,BAD],['out-of-fold stack',eO,GOOD],['linear alone',eL,'var(--s1)']],{max:1.6,w:400,h:32,g:16})}),
 st(`**On real bike rentals.** Averaging three models is worse than using the best one, because weak models drag it down. The out-of-fold stack avoids that and matches the best model, but here it gains almost nothing on top. Stacking pays most when strong models make *different* mistakes.`,['meta_b = float(y_mean - np.dot(z_mean, meta_w))'],S=>{
  S.text('t',60,40,'Test RMSE of √rentals, measured in this mission’s experiment',{b:1});hbars(S,'b',230,66,[['ridge',4.40],['deep tree',3.78],['simple average',3.00,TODO],['RBF kernel ridge',2.45],['out-of-fold stack',2.44,GOOD]],{max:4.8,w:420,h:32,g:16})})]}});

/* ---------- ml_f4_ranking ---------- */
X('ml_f4_ranking',{idea:'In a ranked list, position is worth money. NDCG prices every position, and LambdaRank turns that price into a training signal.',
params:[{id:'k',label:'Cutoff k',kind:'toggle',options:[2,3,5],default:3}],
build({k}){
 const rel=[1,3,0,2,0,1],s=[2.0,1.1,1.6,0.7,0.2,-0.4],n=6,ids=['A','B','C','D','E','F'],ord=range(n).sort((a,b)=>s[b]-s[a]),rk=range(n).map(i=>ord.indexOf(i));
 const gain=q=>2**q-1,disc=i=>i<k?1/Math.log2(i+2):0,ideal=[...rel].sort((a,b)=>b-a),dcg=a=>sum(a.map((q,i)=>gain(q)*disc(i))),D=dcg(ord.map(i=>rel[i])),I=dcg(ideal);
 const pair=(i,j)=>rel[i]>rel[j]?1:0,dn=(i,j)=>pair(i,j)*Math.abs((gain(rel[i])-gain(rel[j]))*(disc(rk[i])-disc(rk[j])))/I;
 const push=w=>{const T=sum(range(n).flatMap(i=>range(n).map(j=>w(i,j)))),p=(i,j)=>w(i,j)*sig(-(s[i]-s[j]))/T;return range(n).map(i=>sum(range(n).map(j=>p(i,j)-p(j,i))))},pr=push(pair),pl=push(dn);
 const best=range(n).flatMap(i=>range(n).map(j=>[dn(i,j),i,j])).sort((a,b)=>b[0]-a[0])[0],gc=q=>['var(--surface2)',mix(3,22),mix(3,42),mix(3,65)][q];
 const cards=(S,y,list,id,t)=>{S.text(id+'t',60,y-22,t,{b:1,fs:13.5});list.forEach((i,p)=>{S.box('d'+id+i,60+p*104,y,92,54,{t:`${ids[i]}: grade ${rel[i]}`,f:gc(rel[i]),fs:13,b:1,o:p<k?1:0.55});S.text(id+'r'+p,106+p*104,y+72,`rank ${p+1}`,{a:'middle',fs:12.5,c:INK2})})};
 return[
 st(`**Six toy documents, sorted by score.** Each has a hidden grade from 0 (useless) to 3 (perfect). The model puts **A** first with grade 1, while the best document, **B**, sits at rank ${rk[1]+1}. Only the top **${k}** count.`,['order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")'],S=>{
  cards(S,120,ord,'a','Current ranking (darker = better grade)');S.line('cut',60+k*104-6,100,60+k*104-6,205,{c:BAD,w:2.5,dash:1});S.text('ct',60+k*104-6,226,`cutoff k = ${k}`,{a:'middle',fs:12.5,c:BAD,b:1});
  S.text('n',60,290,`Scores: ${ord.map(i=>`${ids[i]} ${f(s[i],1)}`).join(',  ')}`,{fs:13,c:INK2})}),
 st(`**DCG: gain times discount.** Grades become gains \`2^rel − 1\`: 0, 1, 3, 7. Each rank has a discount \`1/log₂(rank + 1)\`. The top ${k} contribute a total DCG of **${f(D,2)}**.`,['discounts = 1.0 / np.log2(np.arange(len(rel)) + 2.0)','return float(np.sum((2.0**rel - 1.0) * discounts))'],S=>{
  S.bars('g',70,150,ord.map(i=>gain(rel[i])),{w:54,g:20,h:80,max:7,t:v=>f(v,0),l:ord.map(i=>ids[i]),title:'gain',ty:32});S.bars('d',70,320,range(n).map(disc),{w:54,g:20,h:80,max:1,l:range(n).map(i=>`rank ${i+1}`),n:4,title:`discount (0 past rank ${k})`,ty:206});
  S.box('r',545,150,170,80,{t:`DCG@${k} = ${f(D,2)}`,f:mix(3,30),b:1,fs:16})}),
 st(`**NDCG: compare with the best order.** Sorting by grade gives the ideal DCG of **${f(I,2)}**. The ratio is \`${f(D,2)} / ${f(I,2)}\` = **${f(D/I,2)}**. A perfect order scores 1, whatever the list.`,['ideal = dcg_at_k(np.sort(rel)[::-1], k)','return dcg_at_k(rel[order], k) / ideal'],S=>{
  cards(S,74,ord,'a',`Current order: DCG@${k} = ${f(D,2)}`);cards(S,222,range(n).sort((a,b)=>rel[b]-rel[a]),'b',`Ideal order: DCG@${k} = ${f(I,2)}`);S.text('n',60,335,`NDCG@${k} = ${f(D/I,2)}`,{b:1,fs:16})}),
 st(`**Learning needs pairs.** Sorting jumps, so it has no useful gradient. Instead, list every pair where one document should beat another: **${sum(range(n).flatMap(i=>range(n).map(j=>pair(i,j))))}** pairs here. RankNet treats them all as equally important.`,['better = rel[:, None] > rel[None, :]','pair = better.astype(np.float64)'],S=>{
  S.mat('m',150,90,ord.map(i=>ord.map(j=>pair(i,j))),{cw:56,ch:34,rl:ord.map(i=>`${ids[i]} (${rel[i]})`),cl:ord.map(i=>`${ids[i]} (${rel[i]})`),t:v=>v?'1':'',f:v=>v?mix(1,45):'var(--surface2)',title:'1 where the row document should beat the column document'});S.text('n',150,335,'Grades in brackets, both axes in current rank order.',{fs:13,c:INK2})}),
 st(`**LambdaRank prices each pair.** The weight is how much NDCG@${k} would change if the two swapped places. The most valuable pair is **${ids[best[1]]} over ${ids[best[2]]}**, worth **${f(best[0],2)}**. Pairs entirely below the cutoff are worth 0.`,['delta = np.abs((gain[:, None] - gain[None, :]) * (disc[:, None] - disc[None, :]))','pair = pair * delta / dcg_at_k(np.sort(rel)[::-1], k)'],S=>{
  S.mat('m',150,90,ord.map(i=>ord.map(j=>dn(i,j))),{cw:56,ch:34,rl:ord.map(i=>`${ids[i]} (${rel[i]})`),cl:ord.map(i=>`${ids[i]} (${rel[i]})`),t:(v,a,b)=>pair(ord[a],ord[b])?f(v,2):'',f:v=>heat(v,best[0],3),title:`|ΔNDCG@${k}| for each pair`});S.text('n',150,335,'Same pairs as before, very different importance.',{fs:13,c:INK2})},false,{q:{prompt:'Two documents both sit below the cutoff in the wrong order. What weight does LambdaRank give that pair?',options:['Zero, because swapping them leaves NDCG@k unchanged','The largest weight, because they are furthest from the top','The same weight as every other pair'],answer:0,why:'Both ranks have a discount of 0, so the swap changes nothing in the metric. RankNet would still spend effort on it.'}}),
 st(`**Pushes on each document.** Every pair pushes its winner up and its loser down, harder when the current order is wrong. LambdaRank lifts **B** with **${f(pl[1],2)}**, against **${f(pr[1],2)}** for RankNet.`,['push = pair * sigmoid(-(s[:, None] - s[None, :])) / total','lam = np.sum(push, axis=1) - np.sum(push, axis=0)'],S=>{
  const o={w:44,g:12,h:110,max:0.75,l:ord.map(i=>ids[i]),ly:128,f:v=>v<0?BAD:GOOD,ty:48};S.bars('a',50,200,ord.map(i=>pr[i]),{...o,title:'RankNet: all pairs equal'});S.bars('b',410,200,ord.map(i=>pl[i]),{...o,title:`LambdaRank: weighted by |ΔNDCG@${k}|`});S.text('n',50,362,'Up = raise the score, down = lower it. Documents in current rank order.',{fs:13,c:INK2})}),
 st(`**On real wine flights it is a tie.** Ranking flights of 12 white wines, all three trained rankers land within a point of each other. All wines share one quality scale, so plain regression already sorts well. Expect the weighting to matter more on long lists with few relevant items.`,['if use_delta_ndcg:'],S=>{
  S.text('t',60,56,'Held-out NDCG@5 (%), measured in this mission’s experiment',{b:1});hbars(S,'b',230,90,[['random order',45.1,TODO],['regression',74.4,'var(--s1)'],['RankNet',73.8,'var(--s2)'],['LambdaRank',73.8,'var(--s3)']],{max:100,w:460,h:32,g:16,t:v=>f(v,1)})})]}});

/* ---------- ml_f5_drift ---------- */
X('ml_f5_drift',{idea:'Input monitors tell you that the world changed. Only labels tell you whether your model is now wrong.',
params:[{id:'change',label:'What changed (toy data)',kind:'toggle',options:['mean','correlation','nothing'],default:'mean'}],
build({change}){
 const gen=(seed,n,mode)=>{const r=rng(seed);let P=range(n).map(()=>{const z=randn(r);return[z,0.9*z+0.44*randn(r)]});if(mode==='mean')P=P.map(([a,b])=>[a+1,b+0.9]);if(mode==='correlation'){const c=shuffle(P.map(p=>p[1]),r);P=P.map((p,i)=>[p[0],c[i]])}return P};
 const R=gen(4,300,'nothing'),C=gen(31,300,change),a=R.map(p=>p[0]).sort((x,y)=>x-y),b=C.map(p=>p[0]).sort((x,y)=>x-y),nb=5;
 const e=range(nb-1).map(i=>a[Math.floor((i+1)*300/nb)]),pr=v=>{const q=range(nb).map(()=>0);v.forEach(x=>q[e.filter(t=>x>t).length]++);return q.map(x=>Math.max(1e-6,x/v.length))},p=pr(a),q=pr(b),term=p.map((v,i)=>(q[i]-v)*Math.log(q[i]/v)),psi=sum(term);
 const cdf=(v,x)=>v.filter(t=>t<=x).length/v.length,gap=[...a,...b].map(x=>[Math.abs(cdf(a,x)-cdf(b,x)),x]).sort((x,y)=>y[0]-x[0])[0];
 const ker=(u,v)=>Math.exp(-0.5*((u[0]-v[0])**2+(u[1]-v[1])**2)),avg=(U,V,same)=>{let t=0,c=0;U.forEach((u,i)=>V.forEach((v,j)=>{if(!same||i!==j){t+=ker(u,v);c++}}));return t/c},kr=avg(R,R,1),kc=avg(C,C,1),kx=avg(R,C,0),mmd=kr+kc-2*kx;
 const phi=([u,v])=>[1,u,v,u*u/2,u*v,v*v/2],rows=[...R.map(x=>[phi(x),0]),...C.map(x=>[phi(x),1])],fit=t=>{let w=range(6).map(()=>0);for(let s=0;s<250;s++){const g=range(6).map(()=>0);t.forEach(([x,y])=>{const d=sig(sum(x.map((v,i)=>v*w[i])))-y;x.forEach((v,i)=>{g[i]+=d*v/t.length})});w=w.map((v,i)=>v-0.4*(g[i]+0.01*v))}return w};
 const half=[0,1].map(h=>fit(rows.filter((_,i)=>i%2!==h))),sc=rows.map(([x,y],i)=>[sig(sum(x.map((v,j)=>v*half[i%2][j]))),y]),s0=sc.filter(x=>!x[1]).map(x=>x[0]),s1=sc.filter(x=>x[1]).map(x=>x[0]),auc=mean(s1.map(x=>mean(s0.map(z=>x>z?1:x===z?0.5:0))));
 const hist=v=>range(12).map(i=>v.filter(x=>x>=i/12&&(x<(i+1)/12||i===11)).length/v.length),h0=hist(s0),h1=hist(s1),mean1=change==='mean',corr=change==='correlation';
 const rm=[[7,2.06],[8,2.12],[9,2.24],[10,2.35],[11,2.53],[12,3.08],[13,3.16],[14,3.10],[15,3.82],[16,4.23],[17,3.61],[18,3.58],[19,2.97],[20,3.42],[21,4.59],[22,5.08],[23,5.01],[24,4.40]];
 return[
 st(`**PSI, step 1: bins from the reference.** Cut the reference data at its own quantiles, so each of ${nb} bins holds 20%. Then count where the current data lands. ${mean1?'It has moved to the right.':'It lands in almost the same places.'}`,['edges = np.unique(np.quantile(ref, np.arange(1, n_bins) / n_bins))'],S=>{
  const l=range(nb).map(i=>`bin ${i+1}`);S.bars('p',90,290,p,{w:44,g:74,h:190,max:0.65,l:range(nb).map(()=>''),t:v=>f(100*v,0)+'%',title:'Share of rows per bin, first column (300 toy rows each)',ty:36});S.bars('q',136,290,q,{w:44,g:74,h:190,max:0.65,n:2,t:v=>f(100*v,0)+'%'});l.forEach((t,i)=>S.text('b'+i,135+i*118,306,t,{a:'middle',fs:12.5,c:INK2}));
  S.text('k1',500,64,'reference',{b:1,fs:13,c:'var(--s1)'});S.text('k2',600,64,'current',{b:1,fs:13,c:'var(--s2)'})}),
 st(`**PSI, step 2: add up the surprise.** Each bin adds \`(cur − ref) · log(cur / ref)\`, which is never negative. The total is **${f(psi,2)}**. A common rule of thumb raises an alarm above 0.2.`,['return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))'],S=>{
  S.bars('t',90,280,term,{w:70,g:34,h:170,max:Math.max(0.35,...term),t:v=>f(v,3),l:range(nb).map(i=>`bin ${i+1}`),n:4,title:'PSI contribution of each bin',ty:46});S.box('r',615,130,120,70,{t:`PSI ${f(psi,2)}`,f:psi>0.2?mix(2,40):mix(3,30),b:1,fs:16});S.text('rt',675,222,psi>0.2?'alarm':'no alarm',{a:'middle',b:1,c:psi>0.2?BAD:GOOD})}),
 st(`**KS: the widest gap between two CDFs.** No bins needed. At \`x = ${f(gap[1],2)}\`, the two samples differ by **${f(gap[0],2)}**: that is the KS statistic. ${mean1?'A shifted column opens a wide gap.':'The curves nearly overlap, so the gap stays small.'}`,['cdf_a = np.searchsorted(a, grid, side="right") / len(a)','return float(np.max(np.abs(cdf_a - cdf_b)))'],S=>{
  const m=S.axes('ax',90,55,520,255,[-3.5,4.5],[0,1],{title:'Empirical CDFs of the first column',xl:'value',yt:[[0,'0'],[0.5,'0.5'],[1,'1']]}),g=range(81).map(i=>-3.5+i/10);
  S.curve('a',g.map(x=>m(x,cdf(a,x))),{c:'var(--s1)',w:3});S.curve('b',g.map(x=>m(x,cdf(b,x))),{c:'var(--s2)',w:3});S.line('g',...m(gap[1],cdf(a,gap[1])),...m(gap[1],cdf(b,gap[1])),{c:BAD,w:4});
  S.text('k1',628,120,'reference',{b:1,fs:13,c:'var(--s1)'});S.text('k2',628,144,'current',{b:1,fs:13,c:'var(--s2)'});S.text('k3',628,168,`gap ${f(gap[0],2)}`,{b:1,fs:13,c:BAD})}),
 st(`**MMD looks at whole rows.** Average similarity is **${f(kr,3)}** within the reference, **${f(kc,3)}** within the current data and **${f(kx,3)}** across. Combined, MMD² = **${f(mmd,3)}**. ${corr?'The columns match one by one, but the tight line has become a cloud.':mean1?'Rows are more similar to their own group.':'All three agree: same distribution.'}`,['within_x = (np.sum(Kxx) - np.trace(Kxx)) / (n * (n - 1))','return float(within_x + within_y - 2.0 * np.mean(Kxy))'],S=>{
  [['a',R,'reference',60,1],['b',C,'current',310,2]].forEach(([id,V,t,ox,n])=>{S.box(id+'bg',ox,60,225,225,{f:'var(--surface2)'});S.text(id+'t',ox,42,t,{b:1,fs:13.5});V.slice(0,130).forEach(([x,y],i)=>{const u=Math.max(-3.3,Math.min(4.2,x)),v=Math.max(-3.3,Math.min(4.2,y));S.dot(id+i,ox+112+(u-0.45)*28,172-(v-0.45)*28,3.4,{f:`var(--s${n})`,sw:0.5})})});
  S.text('n0',560,90,'mean similarity',{b:1,fs:13.5});S.text('n1',560,120,`within reference ${f(kr,3)}`,{fs:13});S.text('n2',560,144,`within current ${f(kc,3)}`,{fs:13});S.text('n3',560,168,`across ${f(kx,3)}`,{fs:13});S.text('n4',560,206,`MMD² = ${f(mmd,3)}`,{b:1,fs:15,c:mmd>0.01?BAD:GOOD});S.text('n5',60,320,'First 130 of 300 toy rows. Column 1 runs across, column 2 runs up.',{fs:13,c:INK2})}),
 st(`**Adversarial validation: ask a classifier.** Label old rows 0 and new rows 1, then predict the label for held-out rows. AUC is **${f(auc,2)}**. ${change==='nothing'?'Near 0.5, it is guessing: no drift.':corr?'It can tell them apart, but only because it was given the product of the two columns.':'It can tell them apart: something moved.'}`,['Z = expand((Z - mean) / std)','scores[te] = A[te] @ theta'],S=>{
  const mx=Math.max(...h0,...h1);S.bars('a',90,170,h0,{w:36,g:8,h:100,max:mx,val:0,title:'Predicted probability of being new: reference rows',ty:42});S.bars('b',90,320,h1,{w:36,g:8,h:100,max:mx,val:0,n:2,title:'Predicted probability of being new: current rows',ty:200});
  S.text('x0',90,340,'0',{fs:12,c:INK2});S.text('x1',610,340,'1',{a:'end',fs:12,c:INK2});S.box('r',640,140,100,70,{t:`AUC ${f(auc,2)}`,f:auc>0.6?mix(2,40):mix(3,30),b:1,fs:15})}),
 st(`**What each detector saw.** ${corr?`Column checks stay quiet: PSI ${f(psi,2)}, KS ${f(gap[0],2)}. Only the detectors that look at whole rows react.`:mean1?'A shifted mean is the easy case, and every detector reacts.':'Without drift, all scores sit near their floor. PSI and KS are never exactly 0, because of random sampling.'} Switch the control above to compare.`,['def population_stability_index(ref, cur, n_bins=10, eps=1e-6):','def two_sample_ks(a, b):','def rbf_mmd_sq(X, Y, gamma=1.0):','def adversarial_validation_auc(X_ref, X_cur, seed=0):'],S=>{
  S.text('t',60,44,`Toy change: ${change}`,{b:1});[['PSI',psi,psi>0.2,2],['KS',gap[0],gap[0]>0.2,2],['MMD²',mmd,mmd>0.01,3],['adversarial AUC',auc,auc>0.6,2]].forEach(([n,v,hit,d],i)=>{const y=74+i*62;S.text('n'+i,200,y+22,n,{a:'end',fs:14});S.box('v'+i,220,y,130,44,{t:f(v,d),f:'var(--surface2)',b:1,fs:15});S.box('h'+i,370,y,150,44,{t:hit?'drift':'quiet',f:hit?mix(2,45):mix(3,25),b:1});S.text('w'+i,540,y+22,i<2?'one column':'whole rows',{fs:13,c:INK2})})},false,{q:{prompt:'A broken join shuffles one column between rows. Its values are all still correct. Which check catches it?',options:['A check on whole rows, such as MMD or adversarial validation','PSI on each column, because the total changes','KS on each column, because the maximum changes'],answer:0,why:'Shuffling leaves every column’s distribution identical. Only the relationship between columns is broken.'}}),
 st(`**Real data: the failure no input check measures.** A bike rental model trained on April to June 2011 keeps getting worse. In the *same months* of 2012 the weather is similar, but ridership has grown **53%** and the error doubles, from **1.86** to **3.82**. That is concept shift, and you need labels to see it.`,['p = sigmoid(A[tr] @ theta)'],S=>{
  const m=S.axes('ax',90,60,560,240,[6,25],[1,5.5],{title:'Test RMSE of √rentals by month (model never updated)',xl:'month (13 = Jan 2012)',yt:[[1.86,'1.86'],[3,'3'],[5,'5']]}),y0=m(6,1.86)[1],[x1]=m(15.6,0),[x2]=m(18.4,0);
  S.box('sp',x1,60,x2-x1,240,{f:mix(4,18)});S.text('spt',(x1+x2)/2,72,'Apr-Jun 2012',{a:'middle',fs:12,b:1});S.line('b',90,y0,650,y0,{dash:1,c:GOOD,w:2});S.text('bt',100,y0+14,'held-out days, Apr-Jun 2011',{fs:12,c:GOOD,b:1});S.curve('c',rm.map(([x,y])=>m(x,y)),{c:BAD,w:3});rm.forEach(([x,y],i)=>S.dot('d'+i,...m(x,y),4,{f:BAD,sw:1}))})]}});

/* ---------- ml_f6_incident ---------- */
X('ml_f6_incident',{idea:'Whenever a number looks great, ask whether the rows behind it were used to produce it.',
params:[{id:'n',label:'Training hours',kind:'toggle',options:[100,400,800],default:400}],
build({n}){
 const T={100:[4.42,3.47,0.59,0.42],400:[3.54,3.13,0.58,0.42],800:[3.35,2.92,0.45,0.55]}[n],[eb,eg,wr,wk]=T;
 const cat=['A','A','A','A','B','B','C','D'],y=[12,14,13,15,6,8,21,2],g=mean(y),mb=c=>mean(y.filter((_,i)=>cat[i]===c)),fold=[0,1,2,3,0,1,2,3],sm=2;
 const oof=cat.map((c,i)=>{const o=range(8).filter(j=>fold[j]!==fold[i]),p=mean(o.map(j=>y[j])),s=o.filter(j=>cat[j]===c);return(sum(s.map(j=>y[j]))+sm*p)/(s.length+sm)});
 const p=[.123,.083,.133,.086,.076,.104,.101,.128,.067,.099],q=[.281,.062,.058,.036,.022,.022,.031,.069,.092,.328],term=p.map((v,i)=>(q[i]-v)*Math.log(q[i]/v)),psi=sum(term);
 return[
 st(`**Symptom.** A stack of ridge regression and 1-nearest-neighbor forecasts real bike rentals. With ${n} training hours its test RMSE is **${f(eb,2)}**, while a healthy version of the same pipeline gets **${f(eg,2)}**. No errors, no warnings.`,['return _base_predictions(X_tr, y_tr, X_te) @ w + b, w'],S=>{
  S.text('t',60,70,`Test RMSE of √rentals, ${n} training hours`,{b:1});hbars(S,'b',220,110,[['this code',eb,BAD],['healthy pipeline',eg,GOOD]],{max:5,w:440,h:48,g:28})},true),
 st(`**Bug 1: the meta-learner grades memory.** \`Z\` holds predictions for the *same rows* the base models were fitted on. 1-nearest-neighbor finds each row itself and is never wrong, so it receives **all** of the weight.`,['Z = _base_predictions(X_tr, y_tr, X_tr)'],S=>{
  S.box('a',60,120,170,70,{t:'training rows',f:mix(1,30),b:1});S.box('b',300,120,170,70,{t:'fit ridge + 1-NN',f:mix(4,30),b:1});S.box('c',540,120,170,70,{t:'predictions Z',f:mix(2,35),b:1});S.line('l1',230,155,294,155,{arr:1,w:2});S.line('l2',470,155,534,155,{arr:1,w:2});
  S.curve('lp',[[145,190],[145,245],[625,245],[625,196]],{c:BAD,w:3});S.text('lt',385,264,'the same rows are predicted',{a:'middle',b:1,c:BAD});S.text('n',60,320,'Resulting weights:  ridge 0.00,  1-NN 1.00',{b:1,fs:15})},{bug:true,q:{prompt:'How do you give the meta-learner an honest view of 1-NN?',options:['Predict every training row with models fitted without that row’s fold','Train 1-NN on more data so it stops memorizing','Remove the intercept from the meta-learner'],answer:0,why:'More data does not help: 1-NN still finds the row itself. Out-of-fold predictions force it to answer for rows it has not seen.'}}),
 st(`**Fix 1: out-of-fold predictions.** Each fold is predicted by models trained on the others. With ${n} training hours the weights become **${f(wr,2)}** for ridge and **${f(wk,2)}** for 1-NN, and test RMSE falls from ${f(eb,2)} to **${f(eg,2)}**.`,['Z[fold == f] = _base_predictions(X_tr[fold != f], y_tr[fold != f], X_tr[fold == f])'],S=>{
  const o={w:80,g:40,h:160,max:1.1,l:['ridge','1-NN'],ty:60,f:(_,i)=>i?BAD:'var(--s1)'};S.bars('a',100,270,[0,1],{...o,title:'before: in-sample'});S.bars('b',430,270,[wr,wk],{...o,title:'after: out-of-fold'})}),
 st(`**Bug 2: a category encoded as its own answer.** Each category is replaced by its mean target. Category C appears once, so its code is simply that row’s answer (toy rows). On the real calendar column, correlation with the target is **0.97** in training and **0.61** on new rows.`,['table = np.where(counts > 0, sums / np.maximum(counts, 1), np.mean(y_tr))'],S=>{
  S.mat('m',190,96,[cat,y,cat.map(mb)],{cw:58,ch:44,rl:['category','target y','encoded'],t:(v,i)=>i?f(v,1):v,f:(v,i,j)=>i===2&&(j>5)?mix(2,50):'var(--surface2)',title:'Toy training rows'});S.text('n',190,285,'Rows C and D: the encoding equals the target.',{b:1,c:BAD});S.text('n2',190,312,'A model that sees this column believes it has found the answer.',{fs:13,c:INK2})},true),
 st(`**Fix 2: other folds only, pulled to the mean.** Every row is encoded from rows in *other* folds, plus some weight on the global mean. C and D now get about the average, because nothing else is known about them. On real data the training correlation drops to an honest **0.47** (0.58 on new rows).`,['return (sums + smoothing * prior) / (counts + smoothing)','enc_tr[fold == f] = table(cat_tr[fold != f], y_tr[fold != f])[cat_tr[fold == f]]'],S=>{
  S.mat('m',190,96,[cat,y,oof],{cw:58,ch:44,rl:['category','target y','encoded'],t:(v,i)=>i?f(v,1):v,f:(v,i)=>i===2?mix(3,35):'var(--surface2)',title:'Toy training rows, 4 folds, smoothing 2'});S.text('n',190,285,`Global mean of these rows: ${f(g,1)}`,{b:1});S.text('n2',190,312,'The real pipeline uses 5 folds and smoothing 10.',{fs:13,c:INK2})}),
 st(`**Bug 3: comparing only the means.** Reference: spring and autumn. Current: winter and summer. Mean temperature moves by just **0.024**, and columns scaled from 0 to 1 can never differ by more than 1, so this alarm cannot fire.`,['return np.abs(X_cur.mean(axis=0) - X_ref.mean(axis=0)) > 1.0'],S=>{
  const a=[0,.2,4,12,17.8,16.1,23.1,16.9,7,2.2,.6,.1],b=[.8,5.5,12.7,12.3,8.8,5.8,6.2,15.2,17.4,10.4,4.1,.9],m=S.axes('ax',90,60,540,240,[0,1],[0,26],{title:'Real temperatures: share of hours (%)',xl:'temperature (scaled 0 to 1)',yt:[[0,'0'],[10,'10'],[20,'20']]});
  S.curve('a',a.map((v,i)=>m((i+.5)/12,v)),{c:'var(--s1)',w:3});S.curve('b',b.map((v,i)=>m((i+.5)/12,v)),{c:'var(--s2)',w:3});[[.485,'var(--s1)'],[.509,'var(--s2)']].forEach(([v,c],i)=>S.line('m'+i,...m(v,0),...m(v,25),{c,dash:1,w:2}));
  S.text('k1',500,80,'spring + autumn',{b:1,fs:13,c:'var(--s1)'});S.text('k2',500,102,'winter + summer',{b:1,fs:13,c:'var(--s2)'});S.text('k3',500,124,'dashed: means',{fs:12.5,c:INK2})},true),
 st(`**Fix 3: compare the shape.** PSI over quantile bins finds what the mean hides: the outer bins filled up and the middle emptied. Temperature scores **${f(psi,2)}**, far above the 0.2 alarm. Always monitor distributions, not just averages.`,['alarms.append(float(np.sum((q - p) * np.log(q / p))) > psi_threshold)'],S=>{
  S.bars('p',70,290,p,{w:24,g:38,h:180,max:.36,val:0,title:'Share of hours in each reference decile of temperature (real data)',ty:40,l:range(10).map(i=>'')});S.bars('q',96,290,q,{w:24,g:38,h:180,max:.36,val:0,n:2});range(10).forEach(i=>S.text('b'+i,95+i*62,306,String(i+1),{a:'middle',fs:12.5,c:INK2}));
  S.text('k1',300,90,'reference',{b:1,fs:13,c:'var(--s1)'});S.text('k2',400,90,'current',{b:1,fs:13,c:'var(--s2)'});S.text('k3',300,116,`PSI = ${f(psi,2)}`,{b:1,fs:15,c:BAD})})]}});
})();
