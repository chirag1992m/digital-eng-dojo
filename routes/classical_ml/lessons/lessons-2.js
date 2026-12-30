/* Act 2: validation, bias-variance and metrics. Numbers marked "real" were measured once on the datasets in cml_lab.real. */
(()=>{const{X,st,f,rng,sum,range,mix}=Explain;
const INK2='var(--ink2)',GOOD='var(--good)',BAD='var(--bad)',LINE='var(--line)';
const mean=a=>sum(a)/a.length,sig=z=>1/(1+Math.exp(-z)),logit=p=>Math.log(p/(1-p));
const gauss=r=>Math.sqrt(-2*Math.log(1-r()))*Math.cos(2*Math.PI*r());
const num=v=>String(Math.round(v)).replace(/\B(?=(\d{3})+$)/g,',');
/* solve A x = b by elimination with pivoting */
const solve=(A,b)=>{const n=b.length,M=A.map((r,i)=>[...r,b[i]]);for(let i=0;i<n;i++){let p=i;for(let k=i;k<n;k++)if(Math.abs(M[k][i])>Math.abs(M[p][i]))p=k;[M[i],M[p]]=[M[p],M[i]];for(let k=i+1;k<n;k++){const q=M[k][i]/M[i][i];for(let j=i;j<=n;j++)M[k][j]-=q*M[i][j]}}
 const x=Array(n).fill(0);for(let i=n-1;i>=0;i--)x[i]=(M[i][n]-sum(range(n).map(j=>j>i?M[i][j]*x[j]:0)))/M[i][i];return x};
const legend=(S,id,x,y,items)=>items.forEach(([t,c],i)=>{S.box(`${id}b${i}`,x,y+i*22-6,14,12,{f:c,r:2});S.text(`${id}t${i}`,x+22,y+i*22,t,{fs:12.5,c:INK2})});

/* ---------- ml_b1_bias_variance ---------- */
X('ml_b1_bias_variance',{idea:'Refit the same model on many training sets. How far the average fit misses is bias; how much the fits disagree is variance.',
params:[{id:'deg',label:'Polynomial degree',kind:'toggle',options:[1,3,8],default:3}],
build({deg}){
 const T=24,N=12,SD=0.3,tf=x=>Math.sin(3*x),gx=range(41).map(i=>-1+i/20);
 const cheb=(x,d)=>range(d+1).map(k=>Math.cos(k*Math.acos(Math.max(-1,Math.min(1,x)))));
 const r=rng(5),data=range(T).map(()=>range(N).map(i=>{const x=-0.95+1.9*i/(N-1);return[x,tf(x)+SD*gauss(r)]}));
 const run=d=>{const P=data.map(D=>{const B=D.map(p=>cheb(p[0],d)),A=range(d+1).map(i=>range(d+1).map(j=>sum(B.map(b=>b[i]*b[j]))+(i===j?1e-8:0))),w=solve(A,range(d+1).map(i=>sum(B.map((b,k)=>b[i]*D[k][1]))));return gx.map(x=>sum(cheb(x,d).map((c,i)=>c*w[i])))});
  const m=gx.map((_,i)=>mean(P.map(p=>p[i])));return{P,m,b2:mean(m.map((v,i)=>(v-tf(gx[i]))**2)),va:mean(gx.map((_,i)=>mean(P.map(p=>(p[i]-m[i])**2))))}};
 const all=range(8).map(i=>run(i+1)),R=all[deg-1],tot=all.map(a=>a.b2+a.va+SD*SD),best=tot.indexOf(Math.min(...tot))+1;
 const cl=v=>Math.max(-1.9,Math.min(1.9,v));
 const ax=(S,t)=>S.axes('ax',60,50,440,280,[-1,1],[-2,2],{title:t,xl:'x',yt:[[-1,'−1'],[0,'0'],[1,'1']]});
 const truth=(S,m)=>S.curve('tr',gx.map(x=>m(x,tf(x))),{c:'var(--ink)',w:2.5,dash:1});
 const P=[10,25,50,75,90,100,110,130,200,400,800],E0=[.8487,.5637,.4563,.5761,.8366,1.3155,2.1322,4.3237,.9191,.342,.2839],E1=[.8444,.4808,.3475,.2937,.2942,.2788,.2525,.254,.2374,.218,.2304];
 return[
 st(`**One training set, one fit.** Twelve noisy points come from a hidden curve (dashed). We fit a degree-${deg} polynomial. From this picture alone you cannot tell whether its misses come from the model or from luck.`,['w = Vt.T @ (factors * (U.T @ y_tr))'],S=>{
  const m=ax(S,'Simulated data: we know the true curve');truth(S,m);S.curve('p0',gx.map((x,i)=>m(x,cl(R.P[0][i]))),{c:'var(--s1)',w:3});
  data[0].forEach((p,i)=>{const e=m(p[0],cl(p[1]));S.dot('d'+i,e[0],e[1],5,{f:'var(--s2)'})});
  legend(S,'lg',530,90,[['true curve','var(--ink)'],[`degree-${deg} fit`,'var(--s1)'],['training points','var(--s2)']])}),
 st(`**Now repeat it ${T} times.** Each blue curve is the same degree-${deg} model fitted to a fresh set of 12 points. ${deg===1?'The lines barely move, but none of them can bend.':deg===3?'The curves form a narrow bundle around the truth.':'The curves disagree strongly, most of all near the edges.'}`,['preds_matrix: array of shape (n_trials, n_test)'],S=>{
  const m=ax(S,`${T} refits on fresh data`);R.P.forEach((p,t)=>S.curve('p'+t,gx.map((x,i)=>m(x,cl(p[i]))),{c:'var(--s1)',w:1.2,o:.55}));truth(S,m);
  S.text('n1',530,110,'one curve per',{fs:13,c:INK2});S.text('n2',530,130,'training set',{fs:13,c:INK2})}),
 st(`**Bias: average the fits, then compare with the truth.** The orange curve is the mean of all ${T} fits, so luck has mostly cancelled out. What is left is the model's own limitation: \`Bias² = ${f(R.b2,3)}\`.`,['mean_pred = np.mean(preds, axis=0)','bias2 = float(np.mean((mean_pred - y_true) ** 2))'],S=>{
  const m=ax(S,'Average fit vs truth');truth(S,m);S.curve('mean',gx.map((x,i)=>m(x,cl(R.m[i]))),{c:'var(--s2)',w:3.5});
  range(10).forEach(k=>{const i=k*4+2,a=m(gx[i],tf(gx[i])),b=m(gx[i],cl(R.m[i]));S.line('g'+k,a[0],a[1],b[0],b[1],{c:BAD,w:2})});
  S.text('b1',530,130,'Bias²',{b:1,fs:14});S.text('b2',530,160,f(R.b2,3),{b:1,fs:24,c:BAD})}),
 st(`**Variance: how much do the fits disagree with each other?** Measure the spread around the average curve at every x. The band shows ±1 standard deviation. For degree ${deg}: \`Variance = ${f(R.va,3)}\`.`,['variance = float(np.mean(np.var(preds, axis=0, ddof=0)))'],S=>{
  const m=ax(S,'Spread around the average fit'),sd=gx.map((_,i)=>Math.sqrt(mean(R.P.map(p=>(p[i]-R.m[i])**2))));
  S.curve('band',[...gx.map((x,i)=>m(x,cl(R.m[i]+sd[i]))),...gx.map((x,i)=>m(x,cl(R.m[i]-sd[i]))).reverse()],{c:'none',w:0,fill:mix(1,40)});S.curve('mean',gx.map((x,i)=>m(x,cl(R.m[i]))),{c:'var(--s2)',w:3.5});
  S.text('v1',530,130,'Variance',{b:1,fs:14});S.text('v2',530,160,f(R.va,3),{b:1,fs:24,c:'var(--s1)'})}),
 st(`**Add them up.** Expected error = Bias² + Variance + noise, and noise (${f(SD*SD,2)} here) is a floor no model can beat. Simple models lose to bias, flexible ones to variance. The total is lowest at degree **${best}**.`,['total_mse = float(bias2 + variance + float(noise_var))'],S=>{
  const top=Math.max(...tot),H=230;S.text('t',60,40,'Expected test error by polynomial degree',{b:1,fs:13.5});
  all.forEach((a,i)=>{const x=80+i*56;let y=310;[[SD*SD,LINE,'n'],[a.b2,'var(--s2)','b'],[a.va,'var(--s1)','v']].forEach(([v,c,k])=>{const h=v/top*H;y-=h;S.box(k+i,x,y,40,h,{f:c,r:0})});
   S.text('v_'+i,x+20,y-10,f(tot[i],2),{a:'middle',fs:12,b:i===best-1});S.text('l_'+i,x+20,326,String(i+1),{a:'middle',fs:13,b:i+1===deg,c:i+1===deg?'var(--act)':INK2})});
  S.line('z',70,310,524,310,{c:LINE});S.text('xl',524,348,'degree',{a:'end',fs:12,c:INK2});legend(S,'lg',580,130,[['variance','var(--s1)'],['bias²','var(--s2)'],['noise',LINE]])},false,
  {q:{prompt:'A model has high bias and low variance. Which change is most likely to help?',options:['Use a more flexible model','Collect more training data','Average many copies of the same model'],answer:0,why:'More data and averaging both reduce variance, which is already low. Only a model that can bend differently reduces bias.'}}),
 st('**Keep adding parameters and the error can fall again.** Real data: 100 handwritten digits, random ReLU features. Test error first dips, then spikes just past p = n where the model barely threads every training point, then drops *below* its earlier minimum. A ridge penalty of 1 removes the spike.',['return np.maximum(0.0, X @ W + b)','factors = s / (s * s + lam_val)'],S=>{
  const L=Math.log10,m=S.axes('dd',70,50,480,275,[1,3],[-.75,.75],{title:'Real digits {3, 5} vs {8, 9}: test MSE (median of 15 draws)',xl:'number of random features p (log scale)',yt:[[L(.2),'0.2'],[L(.5),'0.5'],[0,'1'],[L(2),'2'],[L(4),'4']]});
  const a=m(2,-.75),b=m(2,.75);S.line('n',a[0],a[1],b[0],b[1],{c:INK2,dash:1});S.text('nl',a[0]-8,62,'p = n = 100',{a:'end',fs:12,c:INK2});
  S.curve('e0',P.map((p,i)=>m(L(p),L(E0[i]))),{c:BAD,w:3});S.curve('e1',P.map((p,i)=>m(L(p),L(E1[i]))),{c:GOOD,w:3});
  P.forEach((p,i)=>{const e=m(L(p),L(E0[i]));S.dot('d'+i,e[0],e[1],3.5,{f:BAD})});
  const k=m(L(130),L(4.32));S.text('pk',k[0]+12,k[1],'4.3',{b:1,fs:13,c:BAD});legend(S,'lg',580,150,[['λ = 0.000001',BAD],['λ = 1',GOOD]])})]}});

/* ---------- ml_b2_cv_nested ---------- */
X('ml_b2_cv_nested',{idea:'Cross-validation is only honest when each validation fold looks like the data you will meet in production.',
params:[{id:'split',label:'Split folds by',kind:'toggle',options:['recording','speaker'],default:'recording'}],
build({split}){
 const by=split==='speaker',G=5,Q=6,lab=[1,1,1,1,1,0,1,0].slice(3,8),r=rng(3);
 const perm=range(G*Q).map(i=>[r(),i]).sort((a,b)=>a[0]-b[0]).map(p=>p[1]),fold=Array(G*Q).fill(0);perm.forEach((i,k)=>fold[i]=by?Math.floor(i/Q):k%5);
 const pos=(g,q)=>[190+q*62,78+g*48],same=by?0:76,acc=by?74.4:93.6;
 const r2=rng(11),C=40,n=100,sc=range(C).map(()=>sum(range(n).map(()=>r2()<.5?1:0))),run=sc.map((_,i)=>Math.max(...sc.slice(0,i+1)));
 const wf=range(5).map(i=>[20+i*16,36+i*16]);
 const grid=(S,fn,o={})=>range(G).forEach(g=>{S.text('s'+g,172,pos(g,0)[1]+17,`speaker ${g+1}`,{a:'end',fs:13});range(Q).forEach(q=>{const i=g*Q+q,p=pos(g,q);S.box(`c${i}`,p[0],p[1],54,34,{r:4,fs:12.5,...fn(i,g,q)})});if(o.lab)S.text('y'+g,580,pos(g,0)[1]+17,lab[g]?"Parkinson's":'healthy',{fs:13,c:lab[g]?BAD:GOOD,b:1})});
 return[
 st("**The data has hidden structure.** This real dataset has 195 voice recordings from 32 people, about 6 each. Five speakers are shown. Recordings of one person sound alike, and each person has a single diagnosis.",['g = np.asarray(groups)'],S=>{
  S.text('t',190,46,'recordings per speaker',{b:1,fs:13.5});grid(S,(i,g)=>({t:'rec '+(i%Q+1),f:mix(g+1,45)}),{lab:1})}),
 st(by?'**Split by speaker.** Whole people are dealt into folds, largest first, always into the emptiest fold. When fold 1 is held out, its speaker is completely absent from training.':'**Split by recording.** Rows are shuffled into folds. Class balance is kept, but every speaker is now spread across several folds. When fold 1 is held out, its speakers are still in the training set.',by?['target = int(np.argmin(fold_counts))','folds[target].extend(idxs.tolist())']:['cls_idx = rng.permutation(np.where(y == cls)[0])','folds[(offset + i) % k].append(int(idx))'],S=>{
  S.text('t',190,46,`fold number of each recording (split by ${split})`,{b:1,fs:13.5});grid(S,i=>({t:'fold '+(fold[i]+1),f:fold[i]===0?mix(2,75):mix(1,18),b:fold[i]===0}));
  legend(S,'lg',580,130,[['held out','var(--s2)'],['training',mix(1,35)]])}),
 st(`**Who is the nearest neighbor?** A 1-NN classifier copies the label of the most similar training recording. Split by ${split}, that recording comes from the *same person* **${same}%** of the time${by?'. It has to compare different people, as it will in a clinic.':', so the model can score well by recognizing voices instead of the disease.'}`,by?['folds[target].extend(idxs.tolist())']:['folds[(offset + i) % k].append(int(idx))'],S=>{
  S.text('t',60,46,'Held-out recording and its nearest training recording',{b:1,fs:13.5});
  S.box('a',90,120,170,70,{t:'speaker 1, held out',f:mix(1,45),fs:13.5});S.box('b',480,120,190,70,{t:by?'a different speaker':'speaker 1, other take',f:by?mix(3,45):mix(1,45),fs:13.5});
  S.line('l',268,155,472,155,{arr:1,w:2.5});S.text('lt',370,138,'nearest',{a:'middle',fs:13,c:INK2});
  S.text('m1',90,240,'nearest neighbor is the same person (real data)',{fs:13});S.box('mb',90,258,580,26,{f:'var(--surface2)'});S.box('mv',90,258,Math.max(2,580*same/100),26,{f:by?GOOD:BAD});S.text('mt',90,306,`${same}%`,{b:1,fs:20,c:by?GOOD:BAD})}),
 st(`**The score follows the split.** Same model, same data. Split by ${split}, accuracy is **${acc}%**. Always answering "Parkinson's" would get 75.4%, so on new speakers this model has learned nothing useful.`,by?['def group_kfold_indices(groups, k=5):']:['def stratified_kfold_indices(y, k=5, seed=0):'],S=>{
  S.bars('b',130,310,[93.6,74.4],{w:120,g:70,h:220,max:100,l:['by recording','by speaker'],f:(_,i)=>(i===1)===by?(by?GOOD:BAD):LINE,val:0,title:'Reported accuracy, real voice data (1-NN)',ty:46});[93.6,74.4].forEach((v,i)=>S.text('bv'+i,190+i*190,290,v+'%',{a:'middle',b:1,fs:20,c:(i===1)===by?'var(--surface)':'var(--ink)'}));
  const y=310-220*.754;S.line('bl',110,y,470,y,{c:INK2,dash:1,w:2});S.text('blt',482,y,"always \"Parkinson's\": 75.4%",{fs:13,c:INK2})},false,
  {q:{prompt:'You predict next-month churn and have 12 rows per customer. New customers sign up every day. How should you split?',options:['By customer, so no customer is in both sets','By row, with stratification on the churn label','By row, repeated many times and averaged'],answer:0,why:'Stratifying or averaging row splits still leaks each customer into training. The model must face customers it has never seen.'}}),
 st('**Time needs its own rule: never train on the future.** Each validation block is preceded by all of its training data. The training window grows and the validation block moves forward.',['val_blocks = np.array_split(np.arange(min_train, n, dtype=np.int64), n_splits)','tr = np.arange(0, int(va[0]), dtype=np.int64)'],S=>{
  S.text('t',120,46,'Walk-forward splits: n = 100, min_train = 20',{b:1,fs:13.5});const x=v=>120+v*5.6;
  wf.forEach(([a,b],i)=>{const y=76+i*46;S.text('w'+i,108,y+15,'split '+(i+1),{a:'end',fs:13});S.box('tr'+i,x(0),y,x(a)-x(0),30,{f:mix(1,45),t:`train 0–${a-1}`});S.box('va'+i,x(a),y,x(b)-x(a),30,{f:mix(2,70),t:`${a}–${b-1}`});if(b<100)S.box('un'+i,x(b),y,x(100)-x(b),30,{f:'var(--surface2)',s:LINE,dash:1})});
  S.line('ar',120,326,680,326,{arr:1});S.text('tm',680,346,'time',{a:'end',fs:12.5,c:INK2})}),
 st(`**Picking the best of many is also a leak.** Here ${C} models guess labels at random on 100 rows. The best score so far climbs to **${run[C-1]}%**, though every model is worth 50%. Reporting the maximum is what flat CV does.`,['optimistic_flat_score = float(max(flat_scores))'],S=>{
  const m=S.axes('ax',70,50,500,270,[0,C],[30,75],{title:'Simulated: accuracy of random guessers',xl:'models tried',yt:[[40,'40%'],[50,'50%'],[60,'60%'],[70,'70%']]});
  const a=m(0,50),b=m(C,50);S.line('h',a[0],a[1],b[0],b[1],{c:INK2,dash:1});sc.forEach((v,i)=>{const e=m(i+1,v);S.dot('d'+i,e[0],e[1],4,{f:'var(--s1)'})});
  S.curve('mx',run.map((v,i)=>m(i+1,v)),{c:BAD,w:3});legend(S,'lg',595,120,[['one model','var(--s1)'],['best so far',BAD]])}),
 st('**Nested CV separates choosing from grading.** Inside each outer training set, an inner CV picks the hyperparameter. The outer fold is used once, to grade that choice. The average outer grade is the honest number.',['if inner_acc > best_inner:','preds_out = fit_predict_fn(X_tr_out, y_tr_out, X[va_out], best_param)','nested_score = float(np.mean(outer_scores))'],S=>{
  S.text('t',70,46,'One outer fold of nested CV',{b:1,fs:13.5});range(5).forEach(i=>S.box('o'+i,70+i*124,66,116,40,{f:i===4?mix(2,70):mix(1,40),t:i===4?'outer validation':'outer train'}));
  S.line('dn',314,114,314,146,{arr:1});S.text('it',70,166,'inner 4-fold CV scores every candidate',{fs:13,c:INK2});
  range(4).forEach(k=>range(4).forEach(j=>S.box(`i${k}${j}`,70+j*124,182+k*28,116,22,{f:j===k?mix(4,65):mix(1,22),t:j===k?'inner validation':'',fs:12})));
  S.line('u',560,240,624,240,{arr:1});S.text('u1',632,232,'best',{fs:13,b:1});S.text('u2',632,250,'candidate',{fs:13,b:1});S.line('up',660,220,624,114,{arr:1,c:GOOD,w:2.5});
  S.text('b',70,326,'The outer fold never influences which candidate is chosen.',{fs:13,b:1,c:GOOD})})]}});

/* ---------- ml_b3_roc_pr ---------- */
X('ml_b3_roc_pr',{idea:'When positives are rare, a small false-positive rate still means a flood of false alarms. ROC hides that; precision shows it.',
params:[{id:'cost',label:'Cost of a miss (false alarm = 1)',kind:'toggle',options:[5,10,20],default:10}],
build({cost}){
 const NP=92,NN=2727,K=[0,10,20,30,50,75,100,150,200,300,500,800,1500,2819],TP=[0,6,9,16,27,33,39,54,61,72,81,87,89,92];
 const tpr=TP.map(v=>v/NP),fpr=K.map((k,i)=>(k-TP[i])/NN),pr=K.map((k,i)=>k?TP[i]/k:1);
 const OP={5:{fn:48,fp:79},10:{fn:23,fp:178},20:{fn:12,fp:412}}[cost],tst=1/(1+cost),c5=cost*76+17,co=cost*OP.fn+OP.fp;
 const mcc=(tp,fp,fn)=>{const tn=NN-fp;return(tp*tn-fp*fn)/Math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))};
 const conf=(S,x,y,tp,fp,fn,id)=>{const cell=(k,i,j,v,t,c)=>{S.box(id+k,x+j*140,y+i*86,132,78,{f:c,r:4});S.text(id+k+'v',x+j*140+66,y+i*86+30,num(v),{a:'middle',b:1,fs:20});S.text(id+k+'t',x+j*140+66,y+i*86+56,t,{a:'middle',fs:12.5,c:INK2})};
  cell('tp',0,0,tp,'caught',mix(3,45));cell('fn',0,1,fn,'missed',mix(2,45));cell('fp',1,0,fp,'false alarm',mix(4,40));cell('tn',1,1,NN-fp,'left alone',mix(1,15));
  S.text(id+'h0',x+66,y-14,'flagged',{a:'middle',fs:13,c:INK2});S.text(id+'h1',x+206,y-14,'not flagged',{a:'middle',fs:13,c:INK2});S.text(id+'r0',x-10,y+39,'failed',{a:'end',fs:13,c:INK2});S.text(id+'r1',x-10,y+125,'survived',{a:'end',fs:13,c:INK2})};
 return[
 st('**A 96.7% accurate model that misses most failures.** Real data: 2,819 Taiwanese companies, of which 92 went bankrupt. With the usual 0.5 cutoff, logistic regression catches 16 of them. Flagging nobody would score 96.7% as well.',['tp = float(np.sum((yt == 1) & (yp == 1)))','fn = float(np.sum((yt == 1) & (yp == 0)))'],S=>{
  S.text('t',130,46,'Confusion matrix at threshold 0.5',{b:1,fs:13.5});conf(S,130,96,16,17,76,'c');
  S.text('a1',480,120,'accuracy',{fs:13,c:INK2});S.text('a2',480,146,'96.7%',{b:1,fs:22});S.text('r1',480,190,'recall (failures caught)',{fs:13,c:INK2});S.text('r2',480,216,'17%',{b:1,fs:22,c:BAD})}),
 st('**ROC curve: lower the cutoff step by step.** Sort companies by score. Each one flagged moves the curve up if it failed, right if it survived. The area under the curve is **0.93**: a random failure outranks a random survivor 93% of the time.',['tps = np.cumsum(y_s)','auc = float(np.sum((fpr[1:] - fpr[:-1]) * 0.5 * (tpr[1:] + tpr[:-1])))'],S=>{
  const m=S.axes('ax',90,50,400,280,[0,1],[0,1],{title:'ROC curve (real bankruptcy data)',xl:'false-positive rate',yt:[[0,'0'],[.5,'0.5'],[1,'1']]});
  S.curve('fill',[...fpr.map((v,i)=>m(v,tpr[i])),m(1,0),m(0,0)],{c:'none',w:0,fill:mix(1,22)});S.curve('dg',[m(0,0),m(1,1)],{c:INK2,w:1.5,dash:1});S.curve('roc',fpr.map((v,i)=>m(v,tpr[i])),{c:'var(--s1)',w:3});
  S.text('auc',530,150,'AUC = 0.93',{b:1,fs:20});S.text('auc2',530,178,'looks excellent',{fs:13,c:INK2})}),
 st('**Precision-recall curve: same ranking, different question.** Of the companies flagged so far, how many really failed? Precision falls quickly as recall grows. Average precision is only **0.39**.',['prec_pts = tp / np.maximum(tp + fp, 1)','ap = float(np.sum((rec_pts - rec_prev) * prec_pts))'],S=>{
  const m=S.axes('ax',90,50,400,280,[0,1],[0,1],{title:'Precision vs recall (same model, same companies)',xl:'recall',yt:[[0,'0'],[.5,'0.5'],[1,'1']]});
  const p=K.map((_,i)=>i).slice(1);S.curve('fill',[...p.map(i=>m(tpr[i],pr[i])),m(1,0),m(tpr[1],0)],{c:'none',w:0,fill:mix(2,22)});S.curve('roc',p.map(i=>m(tpr[i],pr[i])),{c:'var(--s2)',w:3});
  const a=m(0,.033),b=m(1,.033);S.line('bs',a[0],a[1],b[0],b[1],{c:INK2,dash:1});S.text('auc',530,150,'AP = 0.39',{b:1,fs:20});S.text('auc2',530,178,'random ranking: 0.03',{fs:13,c:INK2})}),
 st('**Why the two disagree.** Flag the top 300 companies. That is a false-positive rate of just 8.4%, which looks tiny on the ROC axis. But 8.4% of 2,727 survivors is **228 false alarms**, against 72 real failures.',['tpr = np.r_[0.0, tp / max(n_pos, 1)]','fpr = np.r_[0.0, fp / max(n_neg, 1)]','prec_pts = tp / np.maximum(tp + fp, 1)'],S=>{
  S.text('t',90,46,'The 300 highest-scored companies (one square = 3 companies)',{b:1,fs:13.5});range(100).forEach(i=>S.box('q'+i,90+(i%20)*24,70+Math.floor(i/20)*24,20,20,{f:i<24?'var(--s2)':LINE,r:2}));
  legend(S,'lg',600,90,[['72 failed','var(--s2)'],['228 survived',LINE]]);
  [['recall','72 / 92','78%'],['false-positive rate','228 / 2,727','8.4%'],['precision','72 / 300','24%']].forEach((v,i)=>{const x=90+i*200;S.text('k'+i,x,232,v[0],{fs:13,c:INK2});S.text('v'+i,x,262,v[2],{b:1,fs:22,c:i===2?BAD:undefined});S.text('w'+i,x,290,v[1],{fs:12.5,mono:1,c:INK2})})},false,
  {q:{prompt:'You move this model to a market where failures are ten times rarer. Its ranking quality is unchanged. What happens?',options:['ROC-AUC stays about the same, precision falls','ROC-AUC falls, precision stays about the same','Both stay the same, since the model did not change'],answer:0,why:'Both ROC axes are rates within one class, so class balance cancels out. Precision mixes the classes, so more survivors per failure means more false alarms per catch.'}}),
 st(`**Choose the cutoff from the costs.** If a missed failure costs ${cost} and a false alarm costs 1, flag whenever \`p ≥ 1 / (1 + ${cost}) = ${f(tst,3)}\`. On the real test set that costs **${num(co)}**, against **${num(c5)}** at 0.5.`,['return float(cost_fp / (cost_fp + cost_fn))'],S=>{
  S.bars('b',100,300,[c5,co],{w:110,g:60,h:200,l:['cutoff 0.5',`cutoff ${f(tst,3)}`],f:(_,i)=>i?GOOD:BAD,t:v=>num(v),title:'Total cost on 2,819 companies',ty:46});
  [['cutoff 0.5',76,17],[`cutoff ${f(tst,3)}`,OP.fn,OP.fp]].forEach(([n,a,b],i)=>{const y=110+i*110;S.text('n'+i,430,y,n,{b:1,fs:14});S.text('m'+i,430,y+26,`${a} missed × ${cost} = ${num(a*cost)}`,{mono:1,fs:13});S.text('p'+i,430,y+48,`${b} false alarms × 1 = ${b}`,{mono:1,fs:13})})}),
 st(`**One number for the whole table.** MCC uses all four cells: 1 is perfect, 0 is guessing. Moving the cutoff from 0.5 to ${f(tst,3)} takes it from **${f(mcc(16,17,76),2)}** to **${f(mcc(92-OP.fn,OP.fp,OP.fn),2)}**, while accuracy drops from 96.7% to ${f(100*(2819-OP.fn-OP.fp)/2819,1)}%. ${cost===20?'With misses this expensive, the cheapest cutoff accepts many false alarms, so MCC is not at its peak there.':'Accuracy points the wrong way.'}`,['denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))','return float((tp * tn - fp * fn) / denom)'],S=>{
  S.text('t',130,46,`Confusion matrix at threshold ${f(tst,3)}`,{b:1,fs:13.5});conf(S,130,96,92-OP.fn,OP.fp,OP.fn,'c');
  S.text('a1',480,120,'MCC',{fs:13,c:INK2});S.text('a2',480,146,f(mcc(92-OP.fn,OP.fp,OP.fn),2),{b:1,fs:22,c:GOOD});S.text('r1',480,190,'recall (failures caught)',{fs:13,c:INK2});S.text('r2',480,216,`${Math.round(100*(92-OP.fn)/92)}%`,{b:1,fs:22,c:GOOD})})]}});

/* ---------- ml_b4_calibration ---------- */
X('ml_b4_calibration',{idea:'A model can rank perfectly and still lie about its confidence. Calibration checks the numbers against what happened, then bends them back.',
params:[{id:'k',label:'Overconfidence (log-odds multiplied by)',kind:'toggle',options:[1.5,3,5],default:3}],
build({k}){
 const r=rng(8),n=2000,z=range(n).map(()=>1.3*gauss(r)-.3),y=z.map(v=>r()<sig(v)?1:0),s=z.map(v=>k*v),p=s.map(sig),base=mean(y);
 const bins=q=>range(10).map(b=>{const i=range(n).filter(j=>Math.min(9,Math.floor(q[j]*10))===b);return i.length?{c:i.length,conf:mean(i.map(j=>q[j])),acc:mean(i.map(j=>y[j]))}:{c:0,conf:0,acc:0}});
 const ece=B=>sum(B.map(b=>b.c/n*Math.abs(b.acc-b.conf))),brier=q=>mean(q.map((v,i)=>(v-y[i])**2)),rel=B=>sum(B.map(b=>b.c/n*(b.acc-b.conf)**2)),res=B=>sum(B.map(b=>b.c?b.c/n*(b.acc-base)**2:0));
 let a=0,b=0;for(let t=0;t<40;t++){let ga=0,gb=0,aa=1e-9,ab=0,bb=1e-9;s.forEach((v,i)=>{const q=sig(a*v+b),w=q*(1-q);ga+=(q-y[i])*v;gb+=q-y[i];aa+=w*v*v;ab+=w*v;bb+=w});const d=aa*bb-ab*ab;a-=(bb*ga-ab*gb)/d;b-=(aa*gb-ab*ga)/d}
 const pc=s.map(v=>sig(a*v+b)),B=bins(p),C=bins(pc),E0=ece(B),E1=ece(C),b9=B[9];
 const rd=(S,Q,t,col)=>{const m=S.axes('ax',70,50,280,280,[0,1],[0,1],{title:t,xl:'predicted probability',yt:[[0,'0'],[.5,'0.5'],[1,'1']]});S.curve('dg',[m(0,0),m(1,1)],{c:INK2,w:1.5,dash:1});
  Q.forEach((q,i)=>{if(q.c){const u=m(q.conf,q.acc),v=m(q.conf,q.conf);S.line('g'+i,u[0],u[1],v[0],v[1],{c:col,w:2});S.dot('d'+i,u[0],u[1],4+8*Math.sqrt(q.c/n),{f:col})}});return m};
 const U=base*(1-base),parts=[rel(B),res(B),U];
 const V=[[.1,0],[.2,1],[.3,0],[.4,0],[.5,1],[.6,0],[.7,1],[.8,1]],stk=[];V.forEach(v=>{stk.push([v[1],1]);while(stk.length>1&&stk[stk.length-2][0]/stk[stk.length-2][1]>stk[stk.length-1][0]/stk[stk.length-1][1]){const q=stk.pop();stk[stk.length-1][0]+=q[0];stk[stk.length-1][1]+=q[1]}});
 const iso=stk.flatMap(q=>Array(q[1]).fill(q[0]/q[1]));
 return[
 st(`**Take the model at its word.** In this simulation the model stretches the true log-odds by ${k}. Collect every case where it said 90% or more: it claimed **${Math.round(100*b9.conf)}%** on average, but only **${Math.round(100*b9.acc)}%** were positive.`,['bin_ids = np.minimum(n_bins - 1, np.floor(p * n_bins).astype(np.int64))','acc = float(np.mean(y[mask]))','conf = float(np.mean(p[mask]))'],S=>{
  S.bars('b',150,310,[100*b9.conf,100*b9.acc],{w:120,g:80,h:220,max:100,l:['model said','what happened'],f:(_,i)=>i?GOOD:BAD,t:v=>Math.round(v)+'%',title:`The ${num(b9.c)} predictions of 90% or more`,ty:46})}),
 st('**Reliability diagram: do that for all ten bins.** Honest probabilities sit on the diagonal. Overconfident ones form a flatter line: too low on the left, too high on the right. Bigger dots hold more predictions.',['bin_acc[m] = acc','bin_conf[m] = conf'],S=>{
  rd(S,B,'Observed frequency vs predicted probability',BAD);S.text('n1',420,120,'above the line: it said too little',{fs:13.5});S.text('n2',420,150,'below the line: it said too much',{fs:13.5});S.text('n3',420,196,k>=3?'Most predictions pile up near 0 and 1.':'A mild stretch gives a mild bend.',{fs:13,c:INK2})}),
 st(`**ECE: the average gap.** Weight each bin's vertical gap by its share of predictions and add them up. Here \`ECE = ${f(E0,3)}\`: a typical probability is off by about ${Math.round(100*E0)} points.`,['ece += (cnt / n) * abs(acc - conf)'],S=>{
  const g=B.map(q=>q.c/n*Math.abs(q.acc-q.conf));S.bars('b',70,300,g.map(v=>100*v),{w:46,g:16,h:200,l:range(10).map(i=>`.${i}–${i===9?'1':'.'+(i+1)}`),f:()=>BAD,t:v=>f(v,1),title:'Contribution of each bin to ECE (points)',ty:46});S.text('s',70,350,`total = ${f(100*E0,1)} points`,{b:1,fs:15})}),
 st(`**Split the Brier score.** Squared error of the probabilities is \`${f(brier(p),3)}\`. It is, up to binning error, reliability (dishonesty, bad) minus resolution (separating easy from hard cases, good) plus uncertainty (fixed by the data). Recalibration attacks only the first.`,['reliability += w * (conf - acc) ** 2','resolution += w * (acc - o_bar) ** 2','uncertainty = float(o_bar * (1.0 - o_bar))'],S=>{
  S.bars('b',110,300,parts,{w:110,g:70,h:200,max:.25,l:['reliability','resolution','uncertainty'],f:(_,i)=>[BAD,GOOD,LINE][i],t:v=>f(v,3),title:'Brier score, taken apart',ty:46});S.text('e',110,350,`${f(parts[0],3)} − ${f(parts[1],3)} + ${f(parts[2],3)} ≈ ${f(brier(p),3)}`,{mono:1,fs:15,b:1})}),
 st(`**Platt scaling: refit two numbers.** Learn \`sigmoid(a·score + b)\` on labeled data. It finds **a = ${f(a,2)}**, which undoes the stretch of ${k} (1/${k} = ${f(1/k,2)}). ECE drops from ${f(E0,3)} to **${f(E1,3)}**, and the ranking does not change.`,['grad = (X.T @ (p - y)) / n + reg @ theta','theta -= step','a = float(theta[0] / s_std)'],S=>{
  rd(S,C,'After Platt scaling',GOOD);S.text('n1',420,130,`a = ${f(a,2)}`,{mono:1,b:1,fs:18});S.text('n2',420,160,`b = ${f(b,2)}`,{mono:1,b:1,fs:18});S.text('n3',420,205,`ECE ${f(E0,3)} → ${f(E1,3)}`,{fs:15,b:1,c:GOOD})},false,
  {q:{prompt:'Platt scaling finds a positive a. What happens to ROC-AUC?',options:['Nothing: the order of the scores is unchanged','It improves, because the probabilities are more accurate','It drops slightly, because the scores are squeezed together'],answer:0,why:'sigmoid(a·s + b) with a > 0 is increasing, so every pair keeps its order. ROC-AUC depends only on order.'}}),
 st('**Isotonic regression: only assume the order is right.** Walk through labels sorted by score. Whenever an average is higher than the next one, merge the two blocks. The result is a staircase that never goes down. It needs more data than Platt but can fix any increasing distortion.',['stack.append([block_sum, block_cnt])','s2, c2 = stack.pop()','stack[-1][0] += s2'],S=>{
  const m=S.axes('ax',80,60,440,250,[0,9],[-.1,1.1],{title:'Toy example: 8 sorted labels, pooled',xl:'cases sorted by score',yt:[[0,'0'],[.5,'0.5'],[1,'1']]});
  let q=0;stk.forEach((c,i)=>{const u=m(q+.6,c[0]/c[1]),v=m(q+c[1]+.4,c[0]/c[1]);S.line('s'+i,u[0],u[1],v[0],v[1],{c:GOOD,w:5});q+=c[1]});V.forEach((v,i)=>{const e=m(i+1,v[1]);S.dot('d'+i,e[0],e[1],7,{f:'var(--s1)'})});
  legend(S,'lg',560,130,[['label (0 or 1)','var(--s1)'],['pooled average',GOOD]]);S.text('o',80,352,`output: ${iso.map(v=>f(v,2)).join('  ')}`,{mono:1,fs:12.5})}),
 st('**The same thing on real data.** Naive Bayes on 70 overlapping financial ratios counts the same evidence many times. Among companies it rated about 99.7% certain to go bankrupt, **25%** did. Platt scaling on 1,500 held-out companies brings ECE from 0.076 to **0.005**.',['return a, b'],S=>{
  S.bars('b',100,310,[99.7,24.7],{w:100,g:50,h:210,max:100,l:['model said','what happened'],f:(_,i)=>i?GOOD:BAD,t:v=>f(v,1)+'%',title:'Most confident bin (real)',ty:46});
  S.bars('e',450,310,[.0759,.005],{w:90,g:50,h:210,l:['raw','after Platt'],f:(_,i)=>i?GOOD:BAD,t:v=>f(v,3),title:'ECE, 2,819 test companies',ty:46})})]}});

/* ---------- ml_b5_imbalance ---------- */
X('ml_b5_imbalance',{idea:'Class weights and oversampling mostly slide the decision boundary. Moving the threshold does the same job and keeps the probabilities honest.',
params:[{id:'pw',label:'Weight on positives',kind:'toggle',options:[1,10,30],default:30}],
build({pw}){
 const pi=.03,M=1.8,g=range(121).map(i=>-3+i*.0667);/* exact logistic model for N(0,1) vs N(M,1) */
 const W=M,b0=logit(pi)-M*M/2,b=w=>b0+Math.log(w),pt=x=>sig(W*x+b(1)),pp=x=>sig(W*x+b(pw)),cut=w=>-b(w)/W,Phi=x=>{const t=1/(1+.2316419*Math.abs(x)),d=.39894228*Math.exp(-x*x/2),q=d*t*(.31938153+t*(-.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))));return x>0?1-q:q};
 const rec=w=>1-Phi(cut(w)-M),fa=w=>1-Phi(cut(w)),piT=pw*pi/(pw*pi+1-pi),nx=1.8,pRaw=pp(nx),pCal=sig(logit(pRaw)-logit(piT)+logit(pi));
 const mp=w=>{let s=0;for(let x=-6;x<9;x+=.02)s+=sig(W*x+b(w))*.02*.39894228*((1-pi)*Math.exp(-x*x/2)+pi*Math.exp(-((x-M)**2)/2));return s};
 const den=(x,m,c)=>c*.39894*Math.exp(-((x-m)**2)/2);
 const mn=[[.18,.62],[.3,.8],[.42,.55],[.6,.78],[.72,.5],[.55,.3]],e=[[0,1,.4],[0,2,.7],[1,3,.55],[2,4,.35],[2,5,.6],[3,4,.5],[5,4,.3]];
 const word=pw===1?'no extra weight':`weight ${pw}`;
 return[
 st('**97 to 3.** In this toy problem 3% of cases are positive. A model that always says "no" is 97% accurate, so plain training has little reason to look for the rare class.',['pi_eff = float(np.clip(np.sum(sw * y) / max(w_sum, 1e-12), 1e-6, 1.0 - 1e-6))'],S=>{
  S.text('t',120,40,'100 cases',{b:1,fs:13.5});range(100).forEach(i=>S.dot('d'+i,130+(i%20)*25,70+Math.floor(i/20)*30,9,{f:[37,58,84].includes(i)?'var(--s2)':mix(1,40)}));
  const m=S.axes('ax',120,250,480,90,[-3,5],[0,.42],{xl:'feature x'});S.curve('n',g.map(x=>m(x,den(x,0,.97))),{c:'var(--s1)',w:2.5});S.curve('p',g.map(x=>m(x,den(x,M,.03))),{c:'var(--s2)',w:2.5,fill:mix(2,60)});legend(S,'lg',620,90,[['negative',mix(1,40)],['positive','var(--s2)']])}),
 st(`**Weight the positives.** Multiply each positive's error by ${pw}. ${pw===1?'With weight 1 nothing changes: the 50% line is crossed far to the right.':`The whole curve slides left by ${f(Math.log(pw)/W,1)}, as if positives were ${pw} times more common.`} At the usual 0.5 cutoff the model now catches **${Math.round(100*rec(pw))}%** of positives and flags ${f(100*fa(pw),1)}% of negatives.`,['sw = np.where(y == 1.0, float(pos_weight), 1.0)','err = sw * (p - y)'],S=>{
  const m=S.axes('ax',80,50,440,270,[-3,5],[0,1],{title:'Predicted probability of the positive class',xl:'feature x',yt:[[0,'0'],[.5,'0.5'],[1,'1']]});const h=m(-3,.5),h2=m(5,.5);S.line('h',h[0],h[1],h2[0],h2[1],{c:INK2,dash:1});
  S.curve('p1',g.map(x=>m(x,pt(x))),{c:LINE,w:3});S.curve('pw',g.map(x=>m(x,pp(x))),{c:'var(--s2)',w:3});const c=m(cut(pw),.5);S.dot('c',c[0],c[1],7,{f:'var(--s2)'});
  legend(S,'lg',550,110,[['weight 1 (honest)',LINE],[`weight ${pw}`,'var(--s2)']]);S.text('r1',550,190,'recall at 0.5',{fs:13,c:INK2});S.text('r2',550,216,Math.round(100*rec(pw))+'%',{b:1,fs:22})}),
 st(`**The price: the probabilities.** The true rate is 3%. With ${word}, the average prediction is **${f(100*mp(pw),1)}%**. ${pw===1?'Nothing is distorted yet. Raise the weight to see it change.':'Read as a probability, that number is wrong for every single case.'}`,['w_sum = float(np.sum(sw))','grad_b = float(np.sum(err)) / w_sum'],S=>{
  S.bars('b',150,310,[3,100*mp(pw)],{w:120,g:80,h:210,max:Math.max(30,100*mp(pw)),l:['true rate','mean prediction'],f:(_,i)=>i?(pw===1?GOOD:BAD):LINE,t:v=>f(v,1)+'%',title:'Average predicted probability',ty:46})}),
 st(`**You can undo it exactly.** ${pw===1?'With weight 1 the training rate already equals the true 3%, so the correction does nothing.':`Training behaved as if ${f(100*piT,0)}% were positive instead of 3%. Shift the log-odds back by that difference.`} For a case at x = 1.8, ${f(100*pRaw,0)}% ${pw===1?'stays':'becomes'} **${f(100*pCal,0)}%**.`,['out = sigmoid(logit_p - logit_tr + logit_true)'],S=>{
  S.text('t',80,46,'Correcting one prediction in log-odds',{b:1,fs:13.5});[['model output',`p = ${f(pRaw,2)}`,`logit = ${f(logit(pRaw),2)}`],['remove training rate',`π = ${f(piT,2)}`,`− (${f(logit(piT),2)})`],['add true rate','π = 0.03',`+ (${f(logit(.03),2)})`],['corrected',`p = ${f(pCal,2)}`,`logit = ${f(logit(pCal),2)}`]].forEach((v,i)=>{const x=60+i*170;S.box('b'+i,x,110,146,120,{f:i===3?mix(3,45):i?mix(1,20):mix(2,45),r:6});S.text('a'+i,x+73,134,v[0],{a:'middle',fs:12.5,c:INK2});S.text('c'+i,x+73,166,v[1],{a:'middle',b:1,fs:17});S.text('d'+i,x+73,202,v[2],{a:'middle',mono:1,fs:13});if(i)S.line('l'+i,x-22,170,x-3,170,{arr:1})});
  S.text('e',60,280,'Every prediction shifts by the same amount, so the ranking never changes.',{fs:13.5,b:1})}),
 st('**SMOTE invents positives instead.** Pick a real positive, pick one of its nearest positive neighbors, and place a new point at a random spot on the line between them. The class balance changes, so the probabilities are inflated in the same way as with weights.',['other = nbrs[base, pick]','X_synth = X_min[base] + alpha * (X_min[other] - X_min[base])'],S=>{
  S.text('t',120,40,'Toy example: 6 real positives, 7 synthetic ones',{b:1,fs:13.5});const q=([x,y])=>[80+x*520,350-y*330];e.forEach(([i,j,a],k)=>{const u=q(mn[i]),v=q(mn[j]);S.line('l'+k,u[0],u[1],v[0],v[1],{c:LINE,dash:1});S.dot('s'+k,u[0]+a*(v[0]-u[0]),u[1]+a*(v[1]-u[1]),7,{f:mix(2,45),s:'var(--s2)'})});mn.forEach((p,i)=>{const u=q(p);S.dot('r'+i,u[0],u[1],10,{f:'var(--s2)'})});
  legend(S,'lg',580,120,[['real positive','var(--s2)'],['synthetic',mix(2,45)]])}),
 st('**On real data, moving the threshold is enough.** Bankruptcy, 2,819 test companies, a miss costs 10 and a false alarm 1. The plain model at 0.5 costs 777. Weighting 30× lowers that to 522. Keeping the plain model and moving the cutoff to 0.09 gives **408**.',['return w, float(b)'],S=>{
  S.bars('b',70,300,[777,522,441,408],{w:110,g:46,h:200,l:['plain, 0.5','weighted, 0.5','recalibrated, 0.09','plain, 0.09'],f:(_,i)=>[BAD,'var(--s4)','var(--s1)',GOOD][i],t:v=>num(v),title:'Total cost (lower is better)',ty:46})},false,
  {q:{prompt:'You need trustworthy probabilities and a low misclassification cost. What should you try first?',options:['Train normally, then move the decision threshold','Oversample to 50/50 and keep the 0.5 threshold','Raise the positive weight until recall looks good'],answer:0,why:'Weighting and oversampling distort the probabilities and still need a correction. A normally trained model stays calibrated, and the cost ratio gives the threshold directly.'}})]}});

/* ---------- ml_b6_incident ---------- */
X('ml_b6_incident',{idea:'Every bug here is in how the model was evaluated. The scores were wrong before the model ever reached production.',
params:[{id:'d',label:'Noise features',kind:'toggle',options:[300,1200,2500],default:1200}],
build({d}){
 const A={300:[.82,.52],1200:[.84,.52],2500:[.90,.54]}[d],n=120,r=rng(17),y=range(n).map(i=>i%2?1:-1);
 const cor=range(d).map(()=>{let a=0,s=0,q=0;for(let i=0;i<n;i++){const v=gauss(r);a+=v*y[i];s+=v;q+=v*v}return a/n/Math.sqrt(q/n-(s/n)**2)});
 const top=cor.map(Math.abs).sort((a,b)=>b-a).slice(0,10),fresh=range(10).map(()=>{let a=0,s=0,q=0;for(let i=0;i<n;i++){const v=gauss(r);a+=v*y[i];s+=v;q+=v*v}return Math.abs(a/n/Math.sqrt(q/n-(s/n)**2))});
 const flow=(S,rows,c)=>rows.forEach((t,i)=>{S.box('f'+i,60,70+i*66,300,46,{t,f:i===c.at?c.f:'var(--surface2)',fs:13.5,b:i===c.at});if(i)S.line('fl'+i,210,48+i*66+4,210,48+i*66+19,{arr:1})});
 return[
 st(`**A great score on pure noise.** We fed the pipeline ${num(d)} columns of random numbers and random labels. Honest AUC is 0.50. It reported **${f(A[0],2)}**. The healthy version says ${f(A[1],2)}. (Average over 5 random datasets, 120 rows each.)`,['def cv_feature_selected_auc(X, y, top_k=10, k_folds=5, seed=0):'],S=>{
  S.bars('b',150,310,A,{w:120,g:80,h:220,max:1,l:['this code','healthy'],f:(_,i)=>i?GOOD:BAD,t:v=>f(v,2),title:`Reported AUC on ${num(d)} random features`,ty:46});S.line('c',130,200,490,200,{c:INK2,dash:1});S.text('cl',500,200,'coin flip: 0.50',{fs:13,c:INK2})},true),
 st('**Bug 1: features chosen before the split.** Correlations are computed with *all* the labels, including those of the validation rows. By the time the folds are made, the answer key has already been used.',['corrs = np.abs(Xc.T @ yc) / denom','top_idx = np.argsort(-corrs)[:top_k]','for tr, va in _stratified_splits(y, k_folds, seed):'],S=>{
  S.text('t',60,46,'Order of operations in this code',{b:1,fs:13.5});flow(S,['all 120 rows, all labels','keep the 10 best-correlated columns','split into 5 folds','train and score each fold'],{at:1,f:mix(2,60)});S.text('w1',400,150,'validation labels',{fs:14,b:1,c:BAD});S.text('w2',400,172,'helped pick these columns',{fs:14,b:1,c:BAD});S.line('wl',394,160,366,160,{arr:1,c:BAD,w:2.5})},true),
 st(`**Why noise looks useful.** Among ${num(d)} random columns, some match the labels by luck. The ten best reach a correlation near **${f(mean(top),2)}** in these 120 rows. On fresh rows the same kind of column averages only ${f(mean(fresh),2)}. More columns means luckier winners.`,['corrs = np.abs(Xc.T @ yc) / denom'],S=>{
  S.bars('a',60,300,top,{w:22,g:8,h:200,max:.45,val:0,f:()=>BAD,title:'Ten winners, same rows',ty:46});S.bars('b',430,300,fresh,{w:22,g:8,h:200,max:.45,val:0,f:()=>GOOD,title:'Random columns, fresh rows',ty:46});S.text('am',60,330,`mean |r| = ${f(mean(top),2)}`,{b:1,fs:14});S.text('bm',430,330,`mean |r| = ${f(mean(fresh),2)}`,{b:1,fs:14})},true),
 st(`**Fix 1: choose inside the fold.** Move the correlation step into the loop and give it only the training rows. AUC on noise falls to **${f(A[1],2)}**, which is the truth.`,['X_tr_all = X[tr]','y_tr = y[tr]','corrs = np.abs(Xc.T @ yc) / denom'],S=>{
  S.text('t',60,46,'Order of operations after the fix',{b:1,fs:13.5});flow(S,['all 120 rows, all labels','split into 5 folds','keep 10 columns using training rows only','train and score each fold'],{at:2,f:mix(3,55)});S.text('w1',400,214,'validation labels',{fs:14,b:1,c:GOOD});S.text('w2',400,236,'stay unseen',{fs:14,b:1,c:GOOD});S.line('wl',394,225,366,225,{arr:1,c:GOOD,w:2.5})},false,
  {q:{prompt:'Which other step must also happen inside each training fold?',options:['Filling missing values with column means','Converting a column from text to numbers','Dropping rows with an invalid timestamp'],answer:0,why:'A column mean is learned from data, so computing it on all rows leaks validation rows. Type conversion and fixed validity rules learn nothing.'}}),
 st("**Bug 2: rows shuffled, patients ignored.** The function receives `groups` and never uses it, so each person lands on both sides of the split. On real Parkinson's voice recordings it reports **0.82** AUC. Tested on people it has never heard, the model gets **0.56**.",['perm = rng.permutation(n)','blocks = np.array_split(perm, k_folds)'],S=>{
  S.bars('b',150,310,[.82,.56],{w:120,g:80,h:220,max:1,l:['this code','split by person'],f:(_,i)=>i?GOOD:BAD,t:v=>f(v,2),title:'Real data: 195 recordings of 32 people',ty:46});S.line('c',130,200,490,200,{c:INK2,dash:1});S.text('cl',500,200,'coin flip: 0.50',{fs:13,c:INK2})},true),
 st('**Bug 3: the threshold chases accuracy.** Only 2% of these simulated payments are fraud and a miss costs $20. Maximizing accuracy picks 0.22 and looks better at 98.95%, yet it misses 40% of fraud and costs $325.',['acc = float(np.mean(pred == y))','if acc > best_acc:'],S=>{
  S.text('t',60,46,'Same model, two ways to pick the threshold',{b:1,fs:13.5});['','accuracy','fraud caught','total cost'].forEach((t,j)=>j&&S.text('h'+j,270+(j-1)*160,92,t,{a:'middle',fs:13,c:INK2}));
  [['best accuracy (0.22)','98.95%','60%','$325'],['lowest cost (0.08)','97.35%','80%','$205']].forEach((v,i)=>{const yy=112+i*92;S.text('n'+i,60,yy+34,v[0],{fs:13.5,b:1});v.slice(1).forEach((t,j)=>S.box(`c${i}${j}`,205+j*160,yy,130,68,{t,fs:19,b:1,f:j===0?(i?'var(--surface2)':mix(4,35)):i?mix(3,50):mix(2,50)}))})},true),
 st('**Fix 3, and the habit to keep.** Minimize the cost you actually pay. Then run every evaluation pipeline once on shuffled labels: if it reports anything clearly above 0.50, the pipeline is leaking.',['cost = float(cost_fp) * fp + float(cost_fn) * fn','if cost < best_cost:'],S=>{
  S.text('t',60,46,'Three questions for any reported score',{b:1,fs:13.5});[['Did any step see validation labels?','fit everything inside the fold'],['Can one person be on both sides?','split by person, not by row'],['Is this the number we care about?','optimize cost, not accuracy']].forEach((v,i)=>{const yy=74+i*90;S.box('b'+i,60,yy,340,64,{t:v[0],f:mix(i+1,30),fs:14,b:1,r:6});S.line('l'+i,408,yy+32,440,yy+32,{arr:1});S.text('a'+i,452,yy+32,v[1],{fs:14,c:GOOD,b:1})})})]}});
})();
