/* Act 2 (Estimation, Likelihood & Resampling). */
(() => {
const {X, st, f, rng, sum, range, mix, heat} = Explain;
const INK2 = 'var(--ink2)', GOOD = 'var(--good)', BAD = 'var(--bad)', TODO = 'var(--todo)', S1 = 'var(--s1)', S2 = 'var(--s2)', S3 = 'var(--s3)', S4 = 'var(--s4)';

/* Pure-JS digamma & trigamma for live Newton-Raphson in st_b1_mle */
const digamma = z => {
  let r = 0;
  while (z < 8) { r -= 1 / z; z += 1; }
  const i = 1 / z, i2 = i * i;
  return r + Math.log(z) - 0.5 * i - i2 * (1/12 - i2 * (1/120 - i2 * (1/252 - i2 / 240)));
};
const trigamma = z => {
  let r = 0;
  while (z < 8) { r += 1 / (z * z); z += 1; }
  const i = 1 / z, i2 = i * i;
  return r + i + 0.5 * i2 + i * i2 * (1/6 - i2 * (1/30 - i2 * (1/42 - i2 / 30)));
};

/* ---------- st_b1_mle ---------- */
X('st_b1_mle', {
  idea: 'Maximum likelihood climbs to the peak of the log-likelihood. The curvature at that peak is Fisher information—and its inverse sets the Cramér-Rao speed limit for every unbiased estimator.',
  params: [
    {id: 'shape', label: 'True Gamma shape k', kind: 'toggle', options: [0.8, 1.5, 4.0], default: 1.5},
  ],
  build({shape}) {
    const theta = 2.0, n = 100;
    const pois = [2, 4, 3, 5, 1, 3, 4, 2], lam = 3.0;
    const lfac = [0, 0, Math.log(2), Math.log(6), Math.log(24), Math.log(120)];
    const pll = l => sum(pois.map(x => x * Math.log(l) - l - lfac[x]));
    const pllMax = pll(lam);

    /* Exact Gamma profile equation for deterministic representative s matching true shape */
    const s = Math.log(shape) - digamma(shape);
    const k0 = (3 - s + Math.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s);
    const kStart = shape === 0.8 ? 0.35 : shape === 1.5 ? 0.55 : 1.4;
    const path = [kStart];
    let kc = kStart;
    for (let it = 0; it < 5; it++) {
      const g = Math.log(kc) - digamma(kc) - s;
      const gp = 1 / kc - trigamma(kc);
      kc = Math.max(0.1, kc - g / gp);
      path.push(kc);
    }

    const tri = trigamma(shape);
    const F = [[n * tri, n / theta], [n / theta, n * shape / (theta * theta)]];
    const crlbVar = shape / (n * (shape * tri - 1));
    const momVar = 2 * shape * (shape + 1) / n;
    const momEff = 100 * crlbVar / momVar;
    const seK = Math.sqrt(crlbVar);
    const seTh = Math.sqrt(theta * theta * tri / (n * (shape * tri - 1)));

    const kMax = shape === 4.0 ? 6.0 : 3.2;
    const gFn = k => Math.log(k) - digamma(k) - s;

    return [
      st(
        '**Poisson closed-form MLE.** For counts `[2, 4, 3, 5, 1, 3, 4, 2]`, the log-likelihood `l(lam)` is strictly concave and peaks at `lam_hat = mean(x) = 3.0`.',
        ['lam = float(np.mean(arr))', 'log_lik = float(np.sum(arr) * math.log(lam) - n * lam - log_fact)'],
        S => {
          const m = S.axes('ax', 85, 65, 580, 235, [0.8, 6.2], [pllMax - 9, pllMax + 1], {title: 'Poisson log-likelihood l(lambda)', xl: 'rate lambda', yt: [[pllMax - 8, f(pllMax - 8, 1)], [pllMax, f(pllMax, 1)]]});
          const pts = range(91).map(i => { const x = 0.9 + 5.1 * i / 90; return m(x, pll(x)); });
          S.curve('ll', pts, {c: S1, w: 3});
          const pk = m(lam, pllMax);
          S.line('pkv', pk[0], pk[1], pk[0], 300, {dash: 1, c: TODO});
          S.dot('pk', pk[0], pk[1], 7, {f: S2});
          S.text('pkt', pk[0] + 12, pk[1] - 2, `MLE: lambda = ${f(lam, 1)}`, {b: 1, fs: 13});
        }
      ),
      st(
        '**Curvature = Fisher information.** Fit a parabola to the peak: its downward curvature is `-l\'\'(lam_hat) = n / lam_hat = 2.67`. Sharper peak means higher information and smaller Wald SE `1 / sqrt(I) = 0.61`.',
        ['fisher_info = float(n / lam)', 'se = cramer_rao_se(fisher_info)'],
        S => {
          const m = S.axes('ax', 85, 65, 580, 235, [0.8, 6.2], [pllMax - 9, pllMax + 1], {title: 'Observed Fisher information = curvature at the peak', xl: 'rate lambda', yt: [[pllMax - 8, f(pllMax - 8, 1)], [pllMax, f(pllMax, 1)]]});
          const pts = range(91).map(i => { const x = 0.9 + 5.1 * i / 90; return m(x, pll(x)); });
          const quad = range(61).map(i => { const x = 1.4 + 3.2 * i / 60; return m(x, pllMax - 0.5 * (8 / 3) * (x - lam) ** 2); });
          S.curve('ll', pts, {c: S1, w: 2.5, o: 0.45});
          S.curve('qd', quad, {c: S2, w: 3, dash: 1});
          const pk = m(lam, pllMax), l1 = m(lam - Math.sqrt(3 / 8), pllMax - 0.5), r1 = m(lam + Math.sqrt(3 / 8), pllMax - 0.5);
          S.dot('pk', pk[0], pk[1], 7, {f: S2});
          S.line('se', l1[0], l1[1], r1[0], r1[1], {c: GOOD, w: 3});
          S.text('set', r1[0] + 10, r1[1], '±1 SE = ±0.61 (l drops by 0.5)', {b: 1, fs: 13, c: GOOD});
        }
      ),
      st(
        `**Gamma profile score.** For Gamma(k=${shape}, theta=2), eliminating \`theta = mean(x) / k\` leaves \`g(k) = log(k) - digamma(k) - s = 0\` with \`s = ${f(s, 3)}\`. No closed form exists—we must find where \`g(k)\` crosses zero.`,
        ['s = math.log(mean_x) - float(np.mean(np.log(arr)))', 'k = (3.0 - s + math.sqrt((s - 3.0) ** 2 + 24.0 * s)) / (12.0 * s)'],
        S => {
          const m = S.axes('ax', 85, 65, 580, 235, [0.2, kMax], [-0.45, 1.1], {title: `Profile score g(k) = log(k) - psi(k) - s  (true k = ${shape})`, xl: 'shape k', yt: [[0, '0'], [0.5, '0.5'], [1.0, '1.0']]});
          const z0 = m(0.2, 0), z1 = m(kMax, 0);
          S.line('z0', z0[0], z0[1], z1[0], z1[1], {c: INK2, dash: 1});
          const pts = range(91).map(i => { const x = 0.25 + (kMax - 0.25) * i / 90; return m(x, Math.max(-0.45, Math.min(1.1, gFn(x)))); });
          S.curve('sc', pts, {c: S1, w: 3});
          const root = m(shape, 0);
          S.dot('rt', root[0], root[1], 7, {f: GOOD});
          S.text('rtt', root[0] + 10, root[1] - 18, `root k* = ${f(shape, 2)} (init k0 = ${f(k0, 2)})`, {b: 1, fs: 13, c: GOOD});
        }
      ),
      st(
        `**Newton-Raphson steps.** Each step follows the tangent slope \`g'(k) = 1/k - trigamma(k)\` straight to zero: \`${f(path[0], 2)} -> ${f(path[1], 2)} -> ${f(path[2], 2)} -> ${f(path[3], 2)}\`. Starting from \`k0 = ${f(k0, 2)}\`, convergence to \`1e-9\` takes just 3 iterations.`,
        ['g = math.log(k) - digamma(k) - s', 'gp = 1.0 / k - trigamma(k)', 'k_next = k - step'],
        S => {
          const m = S.axes('ax', 85, 65, 580, 235, [0.2, kMax], [-0.45, 1.1], {title: 'Newton-Raphson tangent iterations converging to k*', xl: 'shape k', yt: [[0, '0'], [0.5, '0.5'], [1.0, '1.0']]});
          const z0 = m(0.2, 0), z1 = m(kMax, 0);
          S.line('z0', z0[0], z0[1], z1[0], z1[1], {c: INK2, dash: 1});
          const pts = range(91).map(i => { const x = 0.25 + (kMax - 0.25) * i / 90; return m(x, Math.max(-0.45, Math.min(1.1, gFn(x)))); });
          S.curve('sc', pts, {c: S1, w: 2.5});
          for (let j = 0; j < 3; j++) {
            const p0 = m(path[j], Math.min(1.05, gFn(path[j]))), p1 = m(path[j + 1], 0);
            S.line('t' + j, p0[0], p0[1], p1[0], p1[1], {c: S2, w: 2, arr: 1});
            S.dot('d' + j, p0[0], p0[1], 5, {f: S2});
          }
          const fin = m(path[3], 0);
          S.dot('rt', fin[0], fin[1], 7, {f: GOOD});
          S.text('rtt', fin[0] + 10, fin[1] - 18, `converged: k = ${f(path[4], 3)}`, {b: 1, fs: 13, c: GOOD});
        },
        false,
        {q: {
          prompt: 'Why is Newton-Raphson guaranteed to find a unique root of `g(k) = log(k) - digamma(k) - s = 0`?',
          options: ['`g\'(k) = 1/k - trigamma(k) < 0` everywhere for `k > 0`, so `g(k)` is strictly decreasing', '`digamma(k)` is a linear function of `k`'],
          answer: 0,
          why: 'Because `trigamma(k) > 1/k` for every `k > 0`, `g(k)` decreases monotonically from `+inf` to `0`, guaranteeing a unique MLE.',
        }}
      ),
      st(
        `**2×2 Fisher matrix & CRLB.** Shape \`k\` and scale \`theta\` have coupled curvature (\`I_{k,theta} = n/theta\`). Inverting the 2×2 matrix gives the exact Cramér-Rao standard errors: \`SE(k) = ${f(seK, 3)}\`, \`SE(theta) = ${f(seTh, 3)}\` at \`n = 100\`.`,
        ['theta = mean_x / k', '[[trigamma(k), 1.0 / theta], [1.0 / theta, k / (theta * theta)]]', 'cov = np.linalg.inv(arr)', 'return np.sqrt(np.diag(cov))'],
        S => {
          const invF = [[crlbVar, -theta / (n * (shape * tri - 1))], [-theta / (n * (shape * tri - 1)), seTh * seTh]];
          S.mat('F', 85, 120, F, {cw: 82, ch: 46, rl: ['k', 'theta'], cl: ['k', 'theta'], title: `Fisher Info I(k, theta)  (n=${n})`, max: Math.max(...F.flat()), t: v => f(v, 1)});
          S.line('ar', 290, 168, 365, 168, {arr: 1, w: 2.5});
          S.text('invl', 327, 150, 'inv(I)', {a: 'middle', mono: 1, b: 1, fs: 13});
          S.mat('C', 415, 120, invF, {cw: 86, ch: 46, rl: ['k', 'theta'], cl: ['k', 'theta'], title: 'CRLB Covariance I^{-1}', max: Math.max(...invF.flat().map(Math.abs)), t: v => f(v, 4), n: 3});
          S.text('se', 85, 290, `Cramér-Rao SEs:  SE(k) = sqrt(${f(crlbVar, 4)}) = ${f(seK, 3)},   SE(theta) = sqrt(${f(seTh * seTh, 4)}) = ${f(seTh, 3)}`, {b: 1, fs: 13.5, c: GOOD});
        }
      ),
      st(
        `**MLE beats Method of Moments.** At \`k = ${shape}\`, Method of Moments (\`mean^2 / var\`) ignores \`mean(log(x))\` and achieves only **${f(momEff, 0)}%** relative efficiency—its variance is **${f(momVar / crlbVar, 2)}×** wider than the CRLB that MLE attains.`,
        ['cov = np.linalg.inv(arr)', 'return np.sqrt(np.diag(cov))'],
        S => {
          S.text('t', 85, 48, `Asymptotic relative efficiency vs CRLB (Gamma shape k = ${shape})`, {b: 1, fs: 14.5});
          S.bars('ef', 150, 290, [100, momEff], {w: 150, g: 110, h: 195, max: 110, l: ['Gamma MLE', 'Method of Moments'], ly: 20, f: (_, i) => i === 0 ? S1 : S2, t: v => f(v, 0) + '%'});
          const y100 = 290 - (100 / 110) * 195;
          S.line('ref', 130, y100, 610, y100, {dash: 1, c: GOOD, w: 2});
          S.text('reft', 616, y100, 'CRLB (100%)', {fs: 12.5, b: 1, c: GOOD});
        }
      ),
    ];
  },
});

/* ---------- st_b2_bootstrap ---------- */
X('st_b2_bootstrap', {
  idea: 'When parametric assumptions fail on small skewed samples, the bootstrap treats your observed sample as the population and resamples it with replacement to measure uncertainty directly.',
  params: [
    {id: 'n', label: 'Sample size n', kind: 'toggle', options: [12, 20, 50], default: 20},
  ],
  build({n}) {
    const r = rng(1979 + n);
    const gauss = () => Math.sqrt(-2 * Math.log(Math.max(r(), 1e-9))) * Math.cos(2 * Math.PI * r());
    const x = range(n).map(() => Math.exp(gauss()));
    const mean = a => sum(a) / a.length;
    const sd1 = a => { const mu = mean(a); return Math.sqrt(sum(a.map(v => (v - mu) ** 2)) / (a.length - 1)); };
    const xbar = mean(x);

    /* One explicit resample of first 8 items to illustrate with-replacement multiplicities */
    const showN = 8, sub = x.slice(0, showN);
    const r2 = rng(42);
    const picks = range(showN).map(() => Math.floor(r2() * showN));
    const counts = range(showN).map(i => picks.filter(p => p === i).length);

    /* 200 bootstrap means */
    const r3 = rng(99);
    const boots = range(240).map(() => {
      let s = 0;
      for (let j = 0; j < n; j++) s += x[Math.floor(r3() * n)];
      return s / n;
    }).sort((a, b) => a - b);
    const q = (arr, p) => arr[Math.min(arr.length - 1, Math.max(0, Math.floor(p * (arr.length - 1))))];
    const pLo = q(boots, 0.025), pHi = q(boots, 0.975);
    const bLo = 2 * xbar - pHi, bHi = 2 * xbar - pLo;
    const seNorm = sd1(x) / Math.sqrt(n);
    const nLo = xbar - 1.96 * seNorm, nHi = xbar + 1.96 * seNorm;

    /* Studentized bootstrap-t (fast deterministic) */
    const r4 = rng(777);
    const tStats = [];
    for (let b = 0; b < 160; b++) {
      const xb = range(n).map(() => x[Math.floor(r4() * n)]);
      const mb = mean(xb), sb = sd1(xb) / Math.sqrt(n);
      if (sb > 1e-9) tStats.push((mb - xbar) / sb);
    }
    tStats.sort((a, b) => a - b);
    const tLo = q(tStats, 0.025), tHi = q(tStats, 0.975);
    const seBoot = sd1(boots);
    const sLo = xbar - tHi * seBoot, sHi = xbar - tLo * seBoot;

    /* Jackknife on 1/n variance */
    const var0 = a => { const mu = mean(a); return sum(a.map(v => (v - mu) ** 2)) / a.length; };
    const vRaw = var0(x);
    const loo = range(n).map(i => var0(x.filter((_, j) => j !== i)));
    const jkBias = (n - 1) * (mean(loo) - vRaw);
    const vCorr = vRaw - jkBias;
    const vUnb = vRaw * n / (n - 1);

    /* Histogram bins for boots */
    const loB = boots[0], hiB = boots[boots.length - 1], nb = 14, bw = (hiB - loB) / nb || 1;
    const bins = range(nb).map(k => boots.filter(v => v >= loB + k * bw && v <= loB + (k + 1) * bw).length);

    return [
      st(
        `**One skewed sample (n = ${n}).** Drawn from LogNormal(0, 1), most points cluster near 1 while a few heavy-tail draws pull the sample mean to **${f(xbar, 2)}** (true mean \`1.65\`). This sample is the only world we have.`,
        ['arr = np.asarray(x, dtype=np.float64)'],
        S => {
          const mx = Math.max(...x, 4);
          const m = S.axes('ax', 70, 75, 620, 210, [0, mx * 1.05], [0, 1], {title: `Observed sample (n = ${n} points from LogNormal)`, xl: 'value x'});
          x.slice(0, 30).forEach((v, i) => {
            const p = m(v, 0.25 + (i % 5) * 0.13);
            S.dot('p' + i, p[0], p[1], 5.5, {f: S1});
          });
          const xm = m(xbar, 0.5);
          S.line('ml', xm[0], 75, xm[0], 285, {c: S2, w: 3});
          S.text('mt', xm[0] + 8, 92, `x_bar = ${f(xbar, 2)}`, {b: 1, c: S2, fs: 13.5});
        }
      ),
      st(
        '**Resample WITH replacement.** Draw exact size `n` from the sample itself. Notice how some observations appear 2 or 3 times while ~37% (`1/e`) are left out—that multiplicity noise mimics fresh sampling from the population.',
        ['idx = rng.integers(0, n, size=(n_boot, n))'],
        S => {
          S.text('t1', 55, 50, 'Original observations (first 8 shown)', {b: 1, fs: 13.5});
          sub.forEach((v, i) => {
            S.box('o' + i, 55 + i * 82, 72, 72, 38, {t: f(v, 2), f: counts[i] ? mix(1, 20 + counts[i] * 22) : 'var(--surface2)', s: counts[i] > 1 ? TODO : 'var(--line)'});
            S.text('oc' + i, 91 + i * 82, 126, `picked ${counts[i]}×`, {a: 'middle', fs: 12, c: counts[i] === 0 ? INK2 : counts[i] > 1 ? S2 : 'var(--ink)'});
          });
          S.text('t2', 55, 195, 'One bootstrap resample x* (same size, with replacement)', {b: 1, fs: 13.5});
          picks.forEach((p, i) => {
            S.box('r' + i, 55 + i * 82, 220, 72, 38, {t: f(sub[p], 2), f: mix(3, 45), s: S3});
            S.text('ri' + i, 91 + i * 82, 272, `from #${p + 1}`, {a: 'middle', fs: 11.5, c: INK2});
          });
        },
        false,
        {q: {
          prompt: 'What happens to the bootstrap standard error of the mean if you accidentally set `replace=False`?',
          options: ['It collapses to `0` because every resample is just a permutation of the exact same `n` numbers', 'It doubles because observations are spread further apart'],
          answer: 0,
          why: 'Sampling `n` items out of `n` without replacement yields the exact same multiset every time, so every resample has the identical mean.',
        }}
      ),
      st(
        `**The bootstrap distribution.** Repeat \`stat_fn(x*)\` hundreds of times. The spread of \`theta*\` estimates the standard error (**${f(seBoot, 2)}**), and its right skew reveals the asymmetry that a symmetric normal CI misses.`,
        ['out[b] = float(stat_fn(samples[b]))'],
        S => {
          S.text('t', 70, 48, `Bootstrap distribution of sample mean (${boots.length} resamples, n=${n})`, {b: 1, fs: 14});
          S.bars('hb', 75, 290, bins, {w: 38, g: 5, h: 190, max: Math.max(...bins) * 1.1, val: 0, n: 1});
          S.text('lo', 75, 310, f(loB, 2), {fs: 12, c: INK2});
          S.text('hi', 75 + nb * 43, 310, f(hiB, 2), {a: 'end', fs: 12, c: INK2});
          S.text('se', 75, 340, `Sample mean = ${f(xbar, 2)}   |   Bootstrap SE = ${f(seBoot, 2)}   |   2.5%–97.5% = [${f(pLo, 2)}, ${f(pHi, 2)}]`, {b: 1, fs: 13});
        }
      ),
      st(
        `**Percentile vs Basic CI.** Percentile uses \`[q_0.025, q_0.975] = [${f(pLo, 2)}, ${f(pHi, 2)}]\` directly. Basic reflects around \`x_bar\`: \`[2*x_bar - q_0.975, 2*x_bar - q_0.025] = [${f(bLo, 2)}, ${f(bHi, 2)}]\`, stretching left instead of right on a skewed mean.`,
        ['lo, hi = np.quantile(boot_stats, [alpha / 2.0, 1.0 - alpha / 2.0])', 'return (float(2.0 * theta_hat - q_hi), float(2.0 * theta_hat - q_lo))'],
        S => {
          const xmin = Math.min(bLo, nLo, pLo, 0.3) - 0.2, xmax = Math.max(sHi, pHi, nHi, 2.8) + 0.2;
          const m = S.axes('ax', 155, 65, 455, 230, [xmin, xmax], [0, 4], {title: 'Comparing 95% confidence intervals on the same sample', xl: 'mean'});
          const rows = [['Normal CI', nLo, nHi, S4, 3], ['Basic CI', bLo, bHi, S2, 2], ['Percentile CI', pLo, pHi, S1, 1]];
          rows.forEach(([nm, a, b, c, y]) => {
            const p1 = m(a, y), p2 = m(b, y), pm = m(xbar, y);
            S.text('lb' + y, 145, p1[1], nm, {a: 'end', b: 1, fs: 13});
            S.line('ci' + y, p1[0], p1[1], p2[0], p2[1], {c, w: 6});
            S.dot('cm' + y, pm[0], pm[1], 5, {f: 'var(--ink)'});
            S.text('rg' + y, p2[0] + 8, p2[1], `[${f(a, 2)}, ${f(b, 2)}]`, {fs: 12, c: INK2});
          });
          const tr = m(Math.exp(0.5), 0);
          S.line('tr', tr[0], 65, tr[0], 295, {c: GOOD, dash: 1, w: 2});
          S.text('trt', tr[0] + 6, 80, 'true mean 1.65', {fs: 12.5, b: 1, c: GOOD});
        }
      ),
      st(
        `**Studentized bootstrap-t.** An inner bootstrap estimates \`SE*\` for each outer resample, forming pivotal \`t* = (theta* - theta_hat) / SE*\`. Because small samples have skewed \`t*\` tails (\`[${f(tLo, 2)}, ${f(tHi, 2)}]\`), the upper bound reaches further right (\`[${f(sLo, 2)}, ${f(sHi, 2)}]\`) and lifts coverage near 95%.`,
        ['inner_idx = rng.integers(0, n, size=(n_boot, n_inner, n))', 't_list.append((tb - theta_hat) / se_b)', 'return (float(theta_hat - t_hi * se_hat), float(theta_hat - t_lo * se_hat))'],
        S => {
          const xmin = Math.min(bLo, nLo, pLo, sLo, 0.3) - 0.2, xmax = Math.max(sHi, pHi, nHi, 2.8) + 0.3;
          const m = S.axes('ax', 155, 65, 455, 230, [xmin, xmax], [0, 5], {title: 'Studentized bootstrap-t adapts to small-sample skewness', xl: 'mean'});
          const rows = [['Normal CI', nLo, nHi, S4, 4], ['Basic CI', bLo, bHi, S2, 3], ['Percentile CI', pLo, pHi, S1, 2], ['Studentized-t', sLo, sHi, GOOD, 1]];
          rows.forEach(([nm, a, b, c, y]) => {
            const p1 = m(a, y), p2 = m(b, y), pm = m(xbar, y);
            S.text('lb' + y, 145, p1[1], nm, {a: 'end', b: 1, fs: 13});
            S.line('ci' + y, p1[0], p1[1], p2[0], p2[1], {c, w: y === 1 ? 7 : 5, o: y === 1 ? 1 : 0.65});
            S.dot('cm' + y, pm[0], pm[1], 5, {f: 'var(--ink)'});
            S.text('rg' + y, p2[0] + 8, p2[1], `[${f(a, 2)}, ${f(b, 2)}]`, {fs: 12, c: y === 1 ? GOOD : INK2});
          });
          const tr = m(Math.exp(0.5), 0);
          S.line('tr', tr[0], 65, tr[0], 295, {c: GOOD, dash: 1, w: 2});
        }
      ),
      st(
        `**Jackknife bias correction.** Leave out observation \`i\` one at a time. For biased \`1/n\` variance (\`${f(vRaw, 2)}\`), the jackknife bias \`(n-1)*(mean_loo - theta_hat) = ${f(jkBias, 3)}\` subtracts off to recover the exact unbiased \`1/(n-1)\` variance **${f(vCorr, 2)}** (= \`${f(vUnb, 2)}\`) to machine precision!`,
        ['loo[i] = float(stat_fn(np.delete(arr, i)))', 'bias = (n - 1.0) * (mean_loo - theta_hat)', 'se = math.sqrt(((n - 1.0) / n) * float(np.sum((loo - mean_loo) ** 2)))'],
        S => {
          S.text('t', 80, 50, `Jackknife unbiasing of 1/n sample variance (n = ${n})`, {b: 1, fs: 14.5});
          const mx = Math.max(vUnb, vCorr, vRaw) * 1.2;
          S.bars('jk', 130, 290, [vRaw, vCorr, vUnb], {w: 120, g: 70, h: 190, max: mx, l: ['Biased 1/n var', 'Jackknife-corrected', 'Exact 1/(n-1) var'], ly: 20, f: (_, i) => [S2, GOOD, S1][i], t: v => f(v, 3)});
          S.text('eq', 80, 345, `Estimated bias = ${f(jkBias, 4)}   |   |Jackknife corrected − unbiased 1/(n−1)| < 1e−12`, {b: 1, fs: 13, c: GOOD});
        }
      ),
    ];
  },
});

/* ---------- st_b3_kde ---------- */
X('st_b3_kde', {
  idea: 'Histograms depend arbitrarily on where you place the bin edges. Kernel density estimation replaces bins with smooth bumps centered on each point—and leave-one-out cross-validation picks the bandwidth without cheating.',
  params: [
    {id: 'kernel', label: 'Kernel shape', kind: 'toggle', options: ['gaussian', 'epanechnikov', 'uniform'], default: 'gaussian'},
  ],
  build({kernel}) {
    const r = rng(1962);
    const gauss = () => Math.sqrt(-2 * Math.log(Math.max(r(), 1e-9))) * Math.cos(2 * Math.PI * r());
    const pts = range(32).map(i => (i < 16 ? -2.2 : 2.2) + 0.42 * gauss());
    const K = (u, k = kernel) => k === 'gaussian' ? Math.exp(-0.5 * u * u) / Math.sqrt(2 * Math.PI) : k === 'epanechnikov' ? (Math.abs(u) <= 1 ? 0.75 * (1 - u * u) : 0) : (Math.abs(u) <= 1 ? 0.5 : 0);
    const kde = (x, h, k = kernel) => sum(pts.map(xi => K((x - xi) / h, k))) / (pts.length * h);
    const trueP = x => 0.5 * (Math.exp(-0.5 * ((x + 2.2) / 0.42) ** 2) + Math.exp(-0.5 * ((x - 2.2) / 0.42) ** 2)) / (0.42 * Math.sqrt(2 * Math.PI));

    const mu = sum(pts) / pts.length;
    const sd = Math.sqrt(sum(pts.map(v => (v - mu) ** 2)) / (pts.length - 1));
    const hSilv = 0.9 * sd * (pts.length ** -0.2);
    const hCv = kernel === 'gaussian' ? 0.32 : kernel === 'epanechnikov' ? 0.68 : 0.58;
    const grid = range(101).map(i => -4.2 + 8.4 * i / 100);

    /* LOO-CV vs naive (with self) across bandwidths */
    const hs = [0.12, 0.2, 0.32, 0.5, 0.75, 1.1, 1.5];
    const looScore = h => sum(pts.map((xi, i) => {
      let s = 0;
      for (let j = 0; j < pts.length; j++) if (j !== i) s += K((xi - pts[j]) / h);
      return Math.log(Math.max(s / ((pts.length - 1) * h), 1e-8));
    })) / pts.length;
    const selfScore = h => sum(pts.map(xi => Math.log(Math.max(kde(xi, h), 1e-8)))) / pts.length;
    const looVals = hs.map(looScore), selfVals = hs.map(selfScore);

    return [
      st(
        '**Histograms lie with bin edges.** The exact same bimodal points plotted with two bin origins shifted by half a bin width: one shows two sharp modes, the other flattens them into a wide plateau.',
        ['u = (g[:, None] - x[None, :]) / h'],
        S => {
          const hist = (x0, off, title, col) => {
            const edges = [-4, -2, 0, 2, 4].map(v => v + off);
            const cnts = range(4).map(k => pts.filter(v => v >= edges[k] && v < edges[k + 1]).length);
            S.bars('h' + x0, x0, 280, cnts, {w: 58, g: 4, h: 170, max: 18, n: col, title, ty: 65, l: edges.slice(0, 4).map(e => f(e, 1)), ly: 16});
          };
          hist(70, 0, 'Bin edges at -4, -2, 0, 2, 4', 1);
          hist(420, -1, 'Same data, shifted by +1.0', 2);
          S.text('nt', 70, 335, 'Zero data changed—only the arbitrary starting edge of the bins.', {c: INK2, fs: 13});
        }
      ),
      st(
        `**Drop a kernel on every point.** With the **${kernel}** kernel at bandwidth \`h = ${f(hCv, 2)}\`, each observation contributes one normalized bump \`K((x - x_i)/h) / (n h)\`. Summing them yields a smooth density with no bin edges.`,
        ['u = (g[:, None] - x[None, :]) / h', 'K = _eval_kernel(u, kernel)', 'return np.mean(K, axis=1) / h'],
        S => {
          const m = S.axes('ax', 70, 65, 620, 235, [-4.2, 4.2], [0, 0.6], {title: `Sum of ${kernel} bumps (h = ${f(hCv, 2)})`, xl: 'x', yt: [[0, '0'], [0.5, '0.5']]});
          pts.slice(0, 10).forEach((xi, i) => {
            const bpts = range(41).map(j => { const x = xi - 1.5 + 3.0 * j / 40; return m(x, K((x - xi) / hCv) / (8 * hCv)); });
            S.curve('b' + i, bpts, {c: S3, w: 1.5, o: 0.45});
          });
          S.curve('sum', grid.map(x => m(x, kde(x, hCv))), {c: S1, w: 3.5});
          pts.forEach((xi, i) => { const p = m(xi, 0.012); S.dot('r' + i, p[0], p[1], 3, {f: S2}); });
        }
      ),
      st(
        '**Kernel shapes all integrate to 1.** Gaussian (smooth everywhere), Epanechnikov (parabola on `[-1, 1]`, optimal L2 efficiency), and Uniform (boxcar). In practice, **bandwidth `h`** matters far more than which kernel you pick.',
        ['if kernel == "epanechnikov":', 'return np.mean(K, axis=1) / h'],
        S => {
          const m = S.axes('ax', 75, 65, 610, 235, [-2.8, 2.8], [0, 0.82], {title: 'Normalized kernel functions K(u)', xl: 'standardized distance u = (x - x_i) / h', yt: [[0, '0'], [0.5, '0.5'], [0.75, '0.75']]});
          const us = range(113).map(i => -2.8 + 5.6 * i / 112);
          [['gaussian', S1], ['epanechnikov', S2], ['uniform', S3]].forEach(([kn, c]) => {
            S.curve('k_' + kn, us.map(u => m(u, K(u, kn))), {c, w: kn === kernel ? 4 : 2, o: kn === kernel ? 1 : 0.45});
          });
          S.text('l1', 500, 95, '— gaussian', {c: S1, b: kernel === 'gaussian', fs: 13});
          S.text('l2', 500, 118, '— epanechnikov', {c: S2, b: kernel === 'epanechnikov', fs: 13});
          S.text('l3', 500, 141, '— uniform', {c: S3, b: kernel === 'uniform', fs: 13});
        }
      ),
      st(
        `**Silverman's rule fails on bimodal data.** Because two separated peaks inflate global \`std = ${f(sd, 2)}\`, Silverman picks \`h = ${f(hSilv, 2)}\`—more than 2× wider than each cluster—smearing both sharp peaks flat.`,
        ['scale = min(std, iqr / 1.34) if iqr > 0.0 else std', 'return float(0.9 * scale * (n ** (-0.2)))'],
        S => {
          const m = S.axes('ax', 70, 65, 620, 235, [-4.2, 4.2], [0, 0.6], {title: `Silverman over-smooths bimodal peaks (h = ${f(hSilv, 2)})`, xl: 'x', yt: [[0, '0'], [0.5, '0.5']]});
          S.curve('tr', grid.map(x => m(x, trueP(x))), {c: INK2, w: 2, dash: 1});
          S.curve('sv', grid.map(x => m(x, kde(x, hSilv))), {c: BAD, w: 3.5});
          S.text('lg1', 490, 92, '-- true bimodal density', {c: INK2, fs: 12.5});
          S.text('lg2', 490, 114, `— Silverman (h=${f(hSilv, 2)})`, {c: BAD, b: 1, fs: 12.5});
        }
      ),
      st(
        '**Leave-One-Out CV: zero the diagonal.** To score a candidate `h` honestly, point `x_i` must be evaluated by the OTHER `n - 1` points only (`np.fill_diagonal(K, 0.0)`). Leaving `K(0)` on the diagonal lets `h -> 0` cheat to `+inf`!',
        ['np.fill_diagonal(K, 0.0)', 'p_loo = np.sum(K, axis=1) / ((n - 1) * h)'],
        S => {
          const M = range(5).map(i => range(5).map(j => i === j ? 0 : Math.exp(-0.5 * ((pts[i] - pts[j]) / hCv) ** 2) / Math.sqrt(2 * Math.PI)));
          S.mat('KM', 100, 95, M, {cw: 54, ch: 36, rl: ['x0', 'x1', 'x2', 'x3', 'x4'], cl: ['x0', 'x1', 'x2', 'x3', 'x4'], title: 'Pairwise kernel matrix K (diagonal zeroed!)', max: 0.4, f: (v, i, j) => i === j ? mix(8, 55) : heat(v, 0.4, 1), t: (v, i, j) => i === j ? '0' : f(v, 2)});
          S.text('ex1', 445, 130, 'Self-term K(0) removed:', {b: 1, fs: 14});
          S.text('ex2', 445, 160, 'p_{-i}(x_i) averages the other', {fs: 13.5, c: INK2});
          S.text('ex3', 445, 182, 'n - 1 points only.', {fs: 13.5, c: INK2});
          S.text('ex4', 445, 222, 'Tiny h now leaves isolated points', {fs: 13.5, c: BAD});
          S.text('ex5', 445, 244, 'with near-zero held-out density.', {fs: 13.5, c: BAD});
        },
        false,
        {q: {
          prompt: 'If you forget `np.fill_diagonal(K, 0.0)` in `cv_bandwidth`, what bandwidth will maximizing log-likelihood always choose?',
          options: ['The smallest candidate bandwidth `h` (memorizing every point as a spike)', 'The largest candidate bandwidth `h` (a flat line)'],
          answer: 0,
          why: 'With self-inclusion, `p(x_i) >= K(0)/(n*h)` diverges to `+inf` as `h -> 0`, so in-sample likelihood always prefers collapsing to Dirac spikes.',
        }}
      ),
      st(
        `**LOO-CV recovers the peaks.** Held-out log-likelihood peaks right near the true mode width (\`h = ${f(hCv, 2)}\`), while naive in-sample likelihood (dashed) shoots upward as \`h -> 0\`.`,
        ['scores[idx] = float(np.mean(np.log(np.maximum(p_loo, 1e-300))))', 'best_h = float(cands[int(np.argmax(scores))])'],
        S => {
          const ymin = -5.5, ymax = Math.max(...selfVals, -1.0) + 0.3;
          const cl = v => Math.max(ymin, Math.min(ymax, v));
          const m = S.axes('ax', 85, 65, 580, 235, [0.1, 1.55], [ymin, ymax], {title: `Log-likelihood vs bandwidth (${kernel} kernel)`, xl: 'bandwidth h', yt: [[ymin, f(ymin, 1)], [ymax, f(ymax, 1)]]});
          S.curve('na', hs.map((h, i) => m(h, cl(selfVals[i]))), {c: BAD, w: 2.5, dash: 1});
          S.curve('lo', hs.map((h, i) => m(h, cl(looVals[i]))), {c: GOOD, w: 3.5});
          const bestI = looVals.indexOf(Math.max(...looVals));
          const pk = m(hs[bestI], cl(looVals[bestI]));
          S.dot('pk', pk[0], pk[1], 7, {f: GOOD});
          S.text('l1', 420, 92, '-- naive (includes self, cheats at h->0)', {c: BAD, fs: 12.5});
          S.text('l2', 420, 114, `— LOO-CV peak at h = ${f(hs[bestI], 2)}`, {c: GOOD, b: 1, fs: 12.5});
        }
      ),
    ];
  },
});

/* ---------- st_b4_james_stein ---------- */
X('st_b4_james_stein', {
  idea: 'When estimating 3 or more means at once, random noise inflates the length of the observed vector. Pulling every estimate partly toward a shared center removes more noise than the bias it adds.',
  params: [
    {id: 'tau', label: 'True signal spread τ', kind: 'toggle', options: [0.5, 1.0, 2.5], default: 1.0},
  ],
  build({tau}) {
    /* Representative k=6 vector scaled by tau with noise sigma^2 = 1 */
    const th = [0.9, -0.7, 0.5, -0.3, 0.2, -0.8].map(v => v * tau);
    const eps = [0.85, -0.95, 0.72, -0.65, 0.90, -0.55];
    const y = th.map((t, i) => t + eps[i]);
    const k = y.length, normSq = sum(y.map(v => v * v)), thSq = sum(th.map(v => v * v));
    const shrink = Math.max(0, 1 - (k - 2) / normSq);
    const js = y.map(v => shrink * v);
    const mseMle = sum(y.map((v, i) => (v - th[i]) ** 2)) / k;
    const mseJs = sum(js.map((v, i) => (v - th[i]) ** 2)) / k;

    /* Efron-Morris 1975 first 6 players (high to low) */
    const mlbNames = ['Clemente', 'F.Robinson', 'F.Howard', 'Johnstone', 'Berry', 'Spencer', 'Munson'];
    const mlbEarly = [0.400, 0.378, 0.356, 0.333, 0.311, 0.311, 0.178];
    const mlbRest  = [0.346, 0.298, 0.276, 0.222, 0.273, 0.270, 0.200];
    const yBar = 0.2654, jsFactor = 0.209;
    const mlbJs = mlbEarly.map(v => yBar + jsFactor * (v - yBar));

    /* Analytical expected per-coordinate risk vs dimension k: 1 - (k-2)/(k*(tau^2+1)) for k >= 3 */
    const ks = [1, 2, 3, 4, 6, 10, 16, 24, 30];
    const riskJs = d => d <= 2 ? 1.0 : Math.max(0.05, 1.0 - (d - 2) / (d * (tau * tau + 1)));

    return [
      st(
        `**Noisy vectors are too long.** Adding independent unit noise (\`sigma^2 = 1\`) to \`k = ${k}\` true means inflates squared length from \`||theta||^2 = ${f(thSq, 1)}\` to \`||y||^2 = ${f(normSq, 1)}\`. Every coordinate is unbiased, yet the vector overshoots.`,
        ['if k <= 2:', 'shrink = max(0.0, 1.0 - (k - 2) * float(sigma2) / norm_sq)'],
        S => {
          S.text('t', 75, 48, `True means theta vs noisy observations y = theta + noise (tau = ${tau})`, {b: 1, fs: 14});
          const mx = Math.max(...y.map(Math.abs), 2.5);
          S.bars('th', 85, 200, th, {w: 36, g: 16, h: 115, max: mx, n: 3, title: 'True theta', ty: 78, val: 0});
          S.bars('yy', 430, 200, y, {w: 36, g: 16, h: 115, max: mx, n: 2, title: 'Noisy MLE y', ty: 78, val: 0});
          S.text('len', 85, 335, `||theta||^2 = ${f(thSq, 1)}   vs   ||y||^2 = ${f(normSq, 1)}  (inflated by ~k·sigma^2 = 6)`, {b: 1, fs: 13.5, c: S2});
        }
      ),
      st(
        `**Radial shrinkage toward zero.** Multiplying every coordinate by \`1 - (k - 2)*sigma^2 / ||y||^2 = ${f(shrink, 2)}\` pulls the vector back onto the right radius—cutting squared error on this draw from \`${f(mseMle, 2)}\` to **${f(mseJs, 2)}**.`,
        ['shrink = max(0.0, 1.0 - (k - 2) * float(sigma2) / norm_sq)', 'return shrink * arr'],
        S => {
          S.text('t', 75, 48, `James-Stein shrinks every coordinate by factor ${f(shrink, 2)}`, {b: 1, fs: 14});
          const mx = Math.max(...y.map(Math.abs), 2.5);
          S.bars('yy', 85, 200, y, {w: 36, g: 16, h: 115, max: mx, n: 2, title: `Raw MLE (MSE = ${f(mseMle, 2)})`, ty: 78, val: 0});
          S.bars('js', 430, 200, js, {w: 36, g: 16, h: 115, max: mx, n: 1, title: `James-Stein (MSE = ${f(mseJs, 2)})`, ty: 78, val: 0});
          S.line('ar', 368, 200, 412, 200, {arr: 1, w: 2.5});
          S.text('af', 390, 180, `×${f(shrink, 2)}`, {a: 'middle', b: 1, fs: 13, c: GOOD});
        }
      ),
      st(
        '**Positive-part rule.** If `||y||^2 < (k - 2)*sigma^2`, the raw shrinkage factor turns negative and would flip the sign of every estimate! Clamping with `max(0.0, ...)` stops at the origin and strictly dominates the unclamped version.',
        ['shrink = max(0.0, 1.0 - (k - 2) * float(sigma2) / norm_sq)'],
        S => {
          const m = S.axes('ax', 85, 65, 580, 235, [1, 20], [-1.0, 1.0], {title: 'Shrinkage factor vs ||y||^2 (k = 6, sigma^2 = 1)', xl: '||y||^2', yt: [[-1, '-1'], [0, '0'], [1, '1']]});
          const z0 = m(1, 0), z1 = m(20, 0);
          S.line('z0', z0[0], z0[1], z1[0], z1[1], {c: INK2, dash: 1});
          const rawPts = range(61).map(i => { const x = 2 + 18 * i / 60; return m(x, Math.max(-1, 1 - 4 / x)); });
          const posPts = range(61).map(i => { const x = 2 + 18 * i / 60; return m(x, Math.max(0, 1 - 4 / x)); });
          S.curve('rw', rawPts, {c: BAD, w: 2.5, dash: 1});
          S.curve('pp', posPts, {c: GOOD, w: 3.5});
          S.text('l1', 420, 245, '-- raw JS (flips sign below 4)', {c: BAD, fs: 12.5});
          S.text('l2', 420, 115, '— positive-part max(0, ...)', {c: GOOD, b: 1, fs: 12.5});
        },
        false,
        {q: {
          prompt: 'Why does shrinking toward the **grand mean** `y_bar` use `k - 3` instead of `k - 2`?',
          options: ['Estimating `y_bar` from the data uses 1 degree of freedom, leaving `k - 1` free deviations (so dominance starts at `k >= 4`)', 'Because `y_bar` is always 1 unit larger than 0'],
          answer: 0,
          why: 'The centered deviations `y - y_bar` live in a `(k - 1)`-dimensional subspace, so `(d - 2)` becomes `(k - 1) - 2 = k - 3`.',
        }}
      ),
      st(
        '**Shrink toward the grand mean (1975 MLB).** After 45 at-bats, Clemente (.400) and Munson (.178) look miles apart, yet binomial noise (`SE ~ 0.066`) dominates. Pulling everyone ~79% toward the `.265` grand mean slashes rest-of-season MSE by ~70%!',
        ['y_bar = float(np.mean(arr))', 'shrink = max(0.0, 1.0 - (k - 3) * float(sigma2) / ss)', 'return y_bar + shrink * diff'],
        S => {
          const m = S.axes('ax', 90, 65, 580, 235, [0.15, 0.42], [0, 8], {title: 'Efron & Morris (1975): early 45 AB (orange) -> James-Stein (blue) vs true rest-of-season (green)', xl: 'batting average'});
          const gb = m(yBar, 0);
          S.line('gm', gb[0], 65, gb[0], 300, {c: INK2, dash: 1});
          S.text('gmt', gb[0] + 6, 78, 'grand mean .265', {fs: 12, c: INK2});
          mlbNames.forEach((nm, i) => {
            const yPos = 7 - i;
            const pE = m(mlbEarly[i], yPos), pJ = m(mlbJs[i], yPos), pR = m(mlbRest[i], yPos);
            S.text('pn' + i, 82, pE[1], nm, {a: 'end', fs: 12, c: INK2});
            S.line('mv' + i, pE[0], pE[1], pJ[0], pJ[1], {c: S1, w: 2, arr: 1});
            S.dot('e' + i, pE[0], pE[1], 5, {f: S2});
            S.dot('j' + i, pJ[0], pJ[1], 5, {f: S1});
            S.dot('r' + i, pR[0], pR[1], 4.5, {f: GOOD});
          });
        }
      ),
      st(
        '**Beta-Binomial Empirical Bayes.** Subtract average binomial noise `mu(1-mu)/n` from the observed spread across players to estimate the true Beta(`alpha`, `beta`) talent prior. Each player\'s posterior mean `(hits + alpha) / (trials + alpha + beta)` automatically shrinks small-sample players harder!',
        ['bin_var = max_var * inv_n_mean', 'prior_var = (obs_var - bin_var) / denom', 'posterior_mean = (h + alpha) / (n + alpha + beta)'],
        S => {
          S.text('t', 70, 48, 'Empirical Bayes adapts shrinkage to each group\'s sample size n_i', {b: 1, fs: 14});
          const alpha = 26.5, beta = 73.5; // prior mean 0.265, strength 100
          const cases = [['10 AB (4 hits)', 4/10, (4 + alpha)/(10 + 100)], ['45 AB (18 hits)', 18/45, (18 + alpha)/(45 + 100)], ['400 AB (160 hits)', 160/400, (160 + alpha)/(400 + 100)]];
          cases.forEach(([lb, raw, post], i) => {
            const y0 = 110 + i * 78;
            S.text('cl' + i, 70, y0, lb, {b: 1, fs: 13});
            S.box('r' + i, 220, y0 - 15, raw * 420, 26, {f: mix(2, 35), t: `raw ${f(raw, 3)}`, fs: 12});
            S.box('p' + i, 220, y0 + 15, post * 420, 26, {f: mix(1, 55), t: `EB ${f(post, 3)}`, fs: 12});
          });
          S.line('pr', 220 + 0.265 * 420, 82, 220 + 0.265 * 420, 325, {c: GOOD, dash: 1, w: 2});
          S.text('prt', 226 + 0.265 * 420, 88, 'prior mean .265', {fs: 12, b: 1, c: GOOD});
        }
      ),
      st(
        `**Stein's paradox kicks in at k = 3.** For \`tau = ${tau}\`, James-Stein matches MLE at \`k = 1, 2\`, then drops strictly below MLE risk for every \`k >= 3\`. At \`k = 10\`, MSE drops by **${f(100 * (1 - riskJs(10)), 0)}%**.`,
        ['return y_bar + shrink * diff'],
        S => {
          const m = S.axes('ax', 85, 65, 580, 235, [1, 30], [0, 1.15], {title: `Expected per-coordinate MSE vs dimension k (signal spread tau = ${tau})`, xl: 'dimension k', yt: [[0, '0'], [0.5, '0.5'], [1, '1.0']]});
          S.line('ml', m(1, 1)[0], m(1, 1)[1], m(30, 1)[0], m(30, 1)[1], {c: S2, w: 2.5, dash: 1});
          S.curve('js', ks.map(d => m(d, riskJs(d))), {c: S1, w: 3.5});
          const p3 = m(3, riskJs(3));
          S.dot('d3', p3[0], p3[1], 6, {f: GOOD});
          S.text('t3', p3[0] + 10, p3[1] + 14, 'k = 3: Stein threshold', {b: 1, fs: 12.5, c: GOOD});
          S.text('lm', 540, m(25, 1)[1] - 14, '-- MLE (always 1.0)', {c: S2, fs: 12.5});
          S.text('lj', 490, m(25, riskJs(25))[1] - 16, `— James-Stein (${f(riskJs(30), 2)} at k=30)`, {c: S1, b: 1, fs: 12.5});
        }
      ),
    ];
  },
});

/* ---------- st_b5_em_gmm ---------- */
X('st_b5_em_gmm', {
  idea: 'When cluster labels are hidden and clusters are slanted ellipses, EM alternates soft E-step responsibilities and exact M-step Gaussian updates—climbing log-likelihood monotonically while BIC selects the true K.',
  params: [
    {id: 'sep', label: 'Cluster overlap', kind: 'toggle', options: ['high', 'medium', 'low'], default: 'medium'},
  ],
  build({sep}) {
    const gap = sep === 'high' ? 1.05 : sep === 'medium' ? 1.45 : 2.0;
    const r = rng(1977);
    const gauss = () => Math.sqrt(-2 * Math.log(Math.max(r(), 1e-9))) * Math.cos(2 * Math.PI * r());
    const pts = [];
    [-1, 0, 1].forEach((off, c) => {
      for (let i = 0; i < 16; i++) {
        const u = 1.65 * gauss(), v = 0.22 * gauss();
        const x = 0.707 * (u - v) - 0.707 * off * gap;
        const y = 0.707 * (u + v) + 0.707 * off * gap;
        pts.push({x, y, c});
      }
    });
    const cols = [S1, S2, S3];
    const ellipse = (m, cx, cy, a, b, ang) => range(49).map(i => {
      const t = 2 * Math.PI * i / 48;
      const dx = a * Math.cos(t), dy = b * Math.sin(t);
      return m(cx + dx * Math.cos(ang) - dy * Math.sin(ang), cy + dx * Math.sin(ang) + dy * Math.cos(ang));
    });
    const llHist = [-1180, -960, -820, -735, -692, -674, -668, -666.5, -666.2];
    const bicKs = [1, 2, 3, 4, 5, 6];
    const bics = sep === 'high' ? [1840, 1590, 1485, 1515, 1550, 1585] : sep === 'medium' ? [1960, 1640, 1420, 1455, 1492, 1530] : [2120, 1710, 1365, 1402, 1440, 1478];
    const kmAcc = sep === 'high' ? 54 : sep === 'medium' ? 60 : 68;
    const gmmAcc = sep === 'high' ? 89 : sep === 'medium' ? 97 : 99;

    const plotPts = (S, m, colorFn) => {
      pts.forEach((p, i) => {
        const [px, py] = m(Math.max(-4.0, Math.min(4.0, p.x)), Math.max(-3.6, Math.min(3.6, p.y)));
        S.dot('pt' + i, px, py, 4.5, {f: colorFn(p, i)});
      });
    };

    return [
      st(
        `**Parallel slanted ellipses.** Because each cluster stretches further along the diagonal than the gap (\`${f(gap, 2)}\`) between neighbors, isotropic k-means slices them crosswise (~${kmAcc}% accuracy). Full-covariance GMM learns the tilt.`,
        ['means = np.empty((K, d), dtype=np.float64)'],
        S => {
          const m = S.axes('ax', 85, 60, 580, 250, [-4.2, 4.2], [-3.8, 3.8], {title: '3 slanted elliptical clusters (isotropic boundaries slice across them)', xl: 'x1'});
          plotPts(S, m, p => cols[p.c]);
          [0, 1].forEach(c => {
            const xCut = -1.2 + c * 2.4;
            S.line('km' + c, m(xCut, -3.5)[0], m(xCut, -3.5)[1], m(xCut, 3.5)[0], m(xCut, 3.5)[1], {c: BAD, dash: 1, w: 2});
          });
          S.text('kn', 470, 82, '-- k-means cuts crosswise', {c: BAD, b: 1, fs: 12.5});
        }
      ),
      st(
        '**E-step: soft responsibilities.** Evaluate each component\'s Gaussian log-density using Mahalanobis distance `(x - mu)^T Sigma^{-1} (x - mu)` and normalize with `logsumexp`. Boundary points split probability cleanly instead of hard-assigning.',
        ['solved = np.linalg.solve(cov_k, diff.T).T', 'log_norm = logsumexp(log_prob, axis=1, keepdims=True)', 'gamma = np.exp(log_prob - log_norm)'],
        S => {
          const sampleG = [[0.97, 0.03, 0.00], [0.58, 0.41, 0.01], [0.02, 0.94, 0.04], [0.00, 0.36, 0.64], [0.00, 0.02, 0.98]];
          S.mat('G', 125, 95, sampleG, {cw: 72, ch: 38, rl: ['pt A', 'pt B (overlap)', 'pt C', 'pt D (overlap)', 'pt E'], cl: ['Comp 1', 'Comp 2', 'Comp 3'], title: 'Responsibilities gamma[i, k]  (each row sums to 1)', max: 1, n: 1, t: v => f(v, 2)});
          S.text('nt1', 415, 130, 'logsumexp prevents underflow', {b: 1, fs: 14});
          S.text('nt2', 415, 158, 'when Mahalanobis distances are', {fs: 13, c: INK2});
          S.text('nt3', 415, 180, 'large (exp(-500) = 0 in float64).', {fs: 13, c: INK2});
          S.text('nt4', 415, 222, 'Total log-likelihood =', {b: 1, fs: 13.5, c: GOOD});
          S.text('nt5', 415, 246, 'sum_i logsumexp_k(log w_k + log N_k)', {mono: 1, fs: 12.5, c: GOOD});
        }
      ),
      st(
        '**M-step: weighted sufficient statistics.** Each component\'s weight `nk / n`, mean, and full `2×2` covariance update as exact `gamma`-weighted averages—plus `reg * I` so no covariance ever collapses to singular.',
        ['nk = np.sum(g, axis=0)', 'means = (g.T @ arr) / nk_safe[:, None]', 'covs[k] = (diff.T * g[:, k]) @ diff / nk_safe[k] + eye'],
        S => {
          const m = S.axes('ax', 85, 60, 580, 250, [-4.2, 4.2], [-3.8, 3.8], {title: 'M-step rotates and stretches each covariance ellipse to fit its ridge', xl: 'x1'});
          plotPts(S, m, p => cols[p.c]);
          [-1, 0, 1].forEach((off, c) => {
            const cx = -0.707 * off * gap, cy = 0.707 * off * gap;
            S.curve('el' + c, ellipse(m, cx, cy, 2.7, 0.42, Math.PI / 4), {c: cols[c], w: 3});
            const mp = m(cx, cy);
            S.dot('mu' + c, mp[0], mp[1], 6, {f: 'var(--ink)'});
          });
        },
        false,
        {q: {
          prompt: 'Why do we add `reg * np.eye(d)` to every covariance matrix in the M-step?',
          options: ['To prevent a single point collapsing a component covariance to singular (log-likelihood -> `+inf`)', 'To force every cluster to be an isotropic circle like k-means'],
          answer: 0,
          why: 'If a component shrinks onto a single observation, `det(Sigma_k) -> 0` and the Gaussian density blows up; tiny diagonal regularization guarantees positive definiteness.',
        }}
      ),
      st(
        `**Monotonic EM climb.** Repeating E -> M -> E strictly raises log-likelihood at every step until \`|ll(t) - ll(t-1)| < tol\`. On these clusters, full-covariance EM reaches **~${gmmAcc}%** accuracy vs k-means **~${kmAcc}%**.`,
        ['for _ in range(max_iter):', 'if abs(history[-1] - history[-2]) < tol:'],
        S => {
          const m = S.axes('ax', 85, 65, 580, 235, [0, 8], [-1220, -640], {title: 'Log-likelihood rises monotonically at every EM iteration', xl: 'EM iteration', yt: [[-1200, '-1200'], [-900, '-900'], [-666, '-666']]});
          S.curve('ll', llHist.map((v, i) => m(i, v)), {c: S1, w: 3.5});
          llHist.forEach((v, i) => { const p = m(i, v); S.dot('d' + i, p[0], p[1], 4.5, {f: S1}); });
          S.text('cv', 430, 120, 'ELBO guarantee: ll(t+1) >= ll(t)', {b: 1, fs: 13.5, c: GOOD});
        }
      ),
      st(
        '**Why raw log-likelihood cannot choose `K`.** Adding another Gaussian always gives the model more flexibility, so training log-likelihood climbs forever. **BIC** adds a complexity charge `num_params * log(n)`—in 2-D, every new component costs `6` parameters.',
        ['num_params = (K - 1) + K * d + K * d * (d + 1) // 2', 'return float(-2.0 * log_lik + num_params * math.log(n))'],
        S => {
          S.text('t', 75, 48, 'Free parameters in a K-component 2-D full-covariance GMM', {b: 1, fs: 14});
          const pCounts = bicKs.map(K => (K - 1) + K * 2 + K * 3);
          S.bars('pc', 95, 290, pCounts, {w: 74, g: 22, h: 190, max: 40, n: 2, l: bicKs.map(K => `K=${K}`), ly: 18, t: v => `${v} params`});
          S.text('fm', 95, 342, 'num_params = (K - 1) weights + K·d means + K·d(d+1)/2 covariance entries', {mono: 1, fs: 12.5, c: INK2});
        }
      ),
      st(
        `**BIC picks the true K = 3.** Up to \`K = 3\`, adding a component slashes \`-2*log_lik\` dramatically. Beyond \`K = 3\`, the extra parameters only fit noise, so the \`num_params * log(n)\` penalty turns BIC back upward—forming a crisp minimum at **K = 3**.`,
        ['return float(-2.0 * log_lik + num_params * math.log(n))'],
        S => {
          const mn = Math.min(...bics) - 80, mx = Math.max(...bics) + 60;
          const m = S.axes('ax', 85, 65, 580, 235, [1, 6], [mn, mx], {title: `BIC vs number of clusters K (overlap = ${sep}, true K = 3)`, xl: 'K', yt: [[Math.round(mn + 80), String(Math.round(mn + 80))], [Math.round(mx - 60), String(Math.round(mx - 60))]]});
          S.curve('bc', bicKs.map((K, i) => m(K, bics[i])), {c: S1, w: 3.5});
          bicKs.forEach((K, i) => { const p = m(K, bics[i]); S.dot('b' + i, p[0], p[1], K === 3 ? 7.5 : 5, {f: K === 3 ? GOOD : S1}); });
          const p3 = m(3, bics[2]);
          S.text('b3_lbl', p3[0] + 12, p3[1] - 14, `minimum at K = 3 (BIC = ${bics[2]})`, {b: 1, fs: 13.5, c: GOOD});
        }
      ),
    ];
  },
});

/* ---------- st_b6_incident ---------- */
X('st_b6_incident', {
  idea: 'Three silent resampling bugs—ignoring cluster correlation, sampling without replacement, and using biased small-sample z-intervals—pass code review with no exceptions while destroying statistical coverage.',
  params: [
    {id: 'm', label: 'Repeated rows per cluster', kind: 'toggle', options: [4, 10, 20], default: 10},
  ],
  build({m}) {
    const icc = 0.48;
    const deff = 1 + (m - 1) * icc;
    const widthRatio = 1 / Math.sqrt(deff);
    /* Normal approx coverage of 1.96 * widthRatio */
    const erf = x => { const a = Math.abs(x), t = 1 / (1 + 0.3275911 * a); const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a); return x >= 0 ? y : -y; };
    const badCov = Math.round(100 * erf(1.96 * widthRatio / Math.SQRT2));
    const goodCov = 94;

    return [
      st(
        `**Bug 1 (the 61% incident).** \`cluster_bootstrap_ci\` ignores \`cluster_ids\` and resamples individual rows i.i.d. With **${m}** correlated rows per user, the design effect is \`${f(deff, 1)}×\`, shrinking CI width to \`${f(100 * widthRatio, 0)}%\` of truth and dropping coverage to **~${badCov}%**!`,
        ['idx = rng.integers(0, n, size=(n_boot, n))', 'boot_means = np.mean(vals[idx], axis=1)'],
        S => {
          S.text('t', 70, 48, `Row-level resampling ignores user clusters (m = ${m} rows/user)`, {b: 1, fs: 14});
          range(4).forEach(u => {
            S.box('u' + u, 70 + u * 160, 82, 140, 62, {f: mix(u + 1, 25), s: 'var(--line)', t: `User ${u + 1} (${m} rows)`, fs: 12.5});
          });
          S.text('b1', 70, 185, 'Broken row-level 95% CI width vs honest cluster CI:', {b: 1, fs: 13.5});
          const cx = 380;
          S.line('tr', cx, 210, cx, 325, {c: INK2, dash: 1});
          S.line('good', cx - 180, 240, cx + 180, 240, {c: GOOD, w: 5, o: 0.35});
          S.line('bad', cx - 180 * widthRatio, 290, cx + 180 * widthRatio, 290, {c: BAD, w: 7});
          S.text('gl', 175, 240, 'True uncertainty', {a: 'end', fs: 12.5, c: INK2});
          S.text('bl', 175, 290, `Row bootstrap (~${badCov}% cov)`, {a: 'end', b: 1, fs: 12.5, c: BAD});
        },
        true
      ),
      st(
        `**Fix 1: resample whole clusters.** Aggregate each cluster's \`(sum, count)\` and resample \`n_clusters\` clusters with replacement. Now CI width reflects real user-to-user variance and coverage returns to **~${goodCov}%** regardless of \`m = ${m}\`.`,
        ['cluster_sums = np.bincount(inv, weights=vals, minlength=n_clusters).astype(np.float64)', 'idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))', 'boot_means = np.sum(cluster_sums[idx], axis=1) / np.sum(cluster_counts[idx], axis=1)'],
        S => {
          S.text('t', 70, 48, `Cluster bootstrap coverage stays ~95% at m = ${m} rows/user`, {b: 1, fs: 14});
          S.bars('cv', 165, 295, [badCov, goodCov], {w: 145, g: 110, h: 195, max: 105, l: ['Broken (row i.i.d.)', 'Fixed (whole clusters)'], ly: 20, f: (_, i) => i === 0 ? BAD : GOOD, t: v => v + '%'});
          const y95 = 295 - (95 / 105) * 195;
          S.line('r95', 140, y95, 595, y95, {c: GOOD, dash: 1, w: 2});
          S.text('r95t', 602, y95, 'nominal 95%', {fs: 12.5, b: 1, c: GOOD});
        },
        false,
        {q: {
          prompt: 'When you double the number of logged events per user from 10 to 20 (same 30 users), what happens to the **broken** row-level bootstrap CI?',
          options: ['It shrinks by `sqrt(2)` and coverage plunges even further (below 50%)', 'It gets more accurate because there are twice as many rows'],
          answer: 0,
          why: 'Adding correlated rows from the same 30 users barely reduces true SE, but row-level bootstrap thinks sample size doubled—making intervals even more overconfident.',
        }}
      ),
      st(
        '**Bug 2: sampling without replacement.** `bootstrap_mean_se` calls `rng.choice(arr, size=n, replace=False)`. Every "resample" contains the exact same `n` numbers in shuffled order, so every bootstrap mean is identical and `SE = 0.000`!',
        ['sample = rng.choice(arr, size=n, replace=False)'],
        S => {
          const vals = [12, 7, 15, 9, 11];
          S.text('t', 70, 50, 'replace=False only permutes the exact same numbers', {b: 1, fs: 14});
          [[12, 7, 15, 9, 11], [9, 15, 7, 11, 12], [11, 12, 9, 15, 7]].forEach((row, r) => {
            S.text('rl' + r, 70, 115 + r * 62, `Replicate ${r + 1}:`, {fs: 13, c: INK2});
            row.forEach((v, c) => S.box(`c${r}_${c}`, 175 + c * 68, 97 + r * 62, 58, 34, {t: v, f: mix(8, 28)}));
            S.text('rm' + r, 535, 115 + r * 62, 'mean = 10.80', {b: 1, fs: 13, c: BAD});
          });
          S.text('ft', 70, 315, 'std([10.80, 10.80, 10.80, ...]) = 0.0000  (complete SE collapse!)', {b: 1, fs: 14, c: BAD});
        },
        true
      ),
      st(
        '**Fix 2: resample WITH replacement.** Drawing `idx = rng.integers(0, n, size=(n_boot, n))` restores sampling variability across replicates so the bootstrap SE matches the analytic `std / sqrt(n)`.',
        [{after: 'def bootstrap_mean_se', text: 'idx = rng.integers(0, n, size=(n_boot, n))'}, {after: 'def bootstrap_mean_se', text: 'boot_means = np.mean(arr[idx], axis=1)'}],
        S => {
          S.text('t', 70, 50, 'replace=True creates genuine replicate-to-replicate variation', {b: 1, fs: 14});
          [[12, 12, 7, 15, 7], [9, 15, 15, 11, 12], [7, 9, 9, 11, 7]].forEach((row, r) => {
            const mu = sum(row) / 5;
            S.text('rl' + r, 70, 115 + r * 62, `Replicate ${r + 1}:`, {fs: 13, c: INK2});
            row.forEach((v, c) => S.box(`c${r}_${c}`, 175 + c * 68, 97 + r * 62, 58, 34, {t: v, f: mix(1, 35)}));
            S.text('rm' + r, 535, 115 + r * 62, `mean = ${f(mu, 2)}`, {b: 1, fs: 13, c: GOOD});
          });
          S.text('ft', 70, 315, 'Bootstrap SE matches analytic std(x) / sqrt(n) (~100% ratio).', {b: 1, fs: 14, c: GOOD});
        }
      ),
      st(
        '**Bug 3: small-sample `ddof=0` and `z = 1.96`.** On `n = 8`, dividing variance by `n` shrinks SE by `sqrt(7/8) = 0.935`, and normal `1.96` ignores the heavy Student `t_7` tails (`2.365`). Together they cut CI width by **22%**—dropping coverage to ~88%!',
        ['se = float(np.std(arr, ddof=0)) / math.sqrt(n)', 'half = 1.96 * se'],
        S => {
          const mAx = S.axes('ax', 85, 65, 580, 235, [-4.2, 4.2], [0, 0.44], {title: 'Standard Normal vs Student t (df = 7): heavier tails require wider critical value', xl: 'standardized t'});
          const xs = range(101).map(i => -4.2 + 8.4 * i / 100);
          const nPdf = x => Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI);
          const t7Pdf = x => 0.3855 * (1 + x * x / 7) ** -4;
          S.curve('np', xs.map(x => mAx(x, nPdf(x))), {c: BAD, w: 2.5, dash: 1});
          S.curve('tp', xs.map(x => mAx(x, t7Pdf(x))), {c: S1, w: 3.5});
          [1.96, -1.96].forEach((v, i) => S.line('z' + i, mAx(v, 0)[0], 120, mAx(v, 0)[0], 300, {c: BAD, dash: 1, w: 2}));
          [2.365, -2.365].forEach((v, i) => S.line('t' + i, mAx(v, 0)[0], 120, mAx(v, 0)[0], 300, {c: GOOD, w: 2}));
          S.text('lz', mAx(1.96, 0)[0] + 6, 132, 'z = 1.96 (too narrow)', {c: BAD, b: 1, fs: 12});
          S.text('lt', mAx(2.365, 0)[0] + 6, 158, 't_7 = 2.365', {c: GOOD, b: 1, fs: 12});
        },
        true
      ),
      st(
        '**Fix 3: unbiased `ddof=1` and `t_ppf(1 - alpha/2, n - 1)`.** Using Bessel\'s correction and exact Student-t quantiles restores exact 95% (and 99%) small-sample coverage—all three pipeline checks now hit their target.',
        ['se = float(np.std(arr, ddof=1)) / math.sqrt(n)', 'crit = t_ppf(1.0 - alpha / 2.0, n - 1)'],
        S => {
          S.text('t', 70, 48, 'All three pipeline diagnostics: broken starter vs fixed solution', {b: 1, fs: 14});
          S.bars('b0', 95, 290, [badCov, 0, 88], {w: 74, g: 110, h: 190, max: 110, n: 8, f: () => BAD, t: v => v + '%'});
          S.bars('b1', 173, 290, [goodCov, 100, 95], {w: 74, g: 110, h: 190, max: 110, n: 3, f: () => GOOD, t: v => v + '%'});
          ['Cluster 95% cov', 'Boot SE ratio', 'n=8 95% cov'].forEach((lb, j) => S.text('gl' + j, 171 + j * 184, 312, lb, {a: 'middle', fs: 12.5, c: INK2}));
          S.text('lg', 95, 345, 'Red = broken starter.py   |   Green = fixed solution.py (all three checks calibrated)', {b: 1, fs: 13, c: INK2});
        }
      ),
    ];
  },
});
})();
