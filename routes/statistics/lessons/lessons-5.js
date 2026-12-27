/* Route 2 (statistics), Act 5: Regression, GLMs & Causal Inference. */
(() => {
  const { X, st, f, rng, sum, range, mix } = Explain;
  const INK2 = 'var(--ink2)', GOOD = 'var(--good)', BAD = 'var(--bad)', TODO = 'var(--todo)';

  const gauss = r => {
    const u1 = Math.max(1e-9, r()), u2 = r();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };
  const sig = x => 1 / (1 + Math.exp(-x));

  /* ---------- st_e1_ols_inference ---------- */
  X('st_e1_ols_inference', {
    idea: 'OLS coefficients stay unbiased when residual variance grows with x, but classical standard errors break down. Leverage measures how hard each point pulls the line, and the HC3 sandwich inflates each squared residual by (1 − h_ii)².',
    params: [
      { id: 'p', label: 'Variance ~ |x|^p', kind: 'toggle', options: [0, 2, 4], default: 2 },
      { id: 'out', label: 'Point at x = 4', kind: 'toggle', options: ['normal', 'outlier'], default: 'outlier' },
    ],
    build({ p, out }) {
      const r = rng(19);
      const baseX = [-2.5, -2.0, -1.6, -1.2, -0.8, -0.4, -0.1, 0.2, 0.6, 1.0, 1.4, 1.8, 2.3];
      const xs = [...baseX, 4.0];
      const n = xs.length;
      const noise = xs.map(x => gauss(r) * Math.sqrt(0.08 + (p ? Math.abs(x) ** p * 0.28 : 0.7)));
      const ys = xs.map((x, i) => 1.0 + 1.4 * x + noise[i]);
      if (out === 'outlier') ys[n - 1] = -0.8;

      const ols2 = (Xarr, Yarr) => {
        const m = Xarr.length, xm = sum(Xarr) / m, ym = sum(Yarr) / m;
        const sxx = sum(Xarr.map(x => (x - xm) ** 2));
        const b1 = sum(Xarr.map((x, i) => (x - xm) * (Yarr[i] - ym))) / sxx;
        const b0 = ym - b1 * xm;
        const e = Yarr.map((y, i) => y - (b0 + b1 * Xarr[i]));
        const h = Xarr.map(x => 1 / m + ((x - xm) ** 2) / sxx);
        const s2 = sum(e.map(v => v * v)) / (m - 2);
        const seC = Math.sqrt(s2 / sxx);
        const w = e.map((v, i) => (v / (1 - h[i])) ** 2);
        const meat11 = sum(Xarr.map((x, i) => ((x - xm) ** 2) * w[i]));
        const seH = Math.sqrt(meat11) / sxx;
        const cd = e.map((v, i) => ((v * v) / (2 * s2)) * (h[i] / ((1 - h[i]) ** 2)));
        return { b0, b1, e, h, s2, seC, seH, w, cd };
      };
      const clean = ols2(baseX, ys.slice(0, -1));
      const full = ols2(xs, ys);
      const covC = p === 0 ? 95 : p === 2 ? 75 : 61;
      const covH = p === 0 ? 95 : p === 2 ? 95 : 94;
      const scAx = (S, ttl) => S.axes('ax', 72, 56, 360, 260, [-3, 4.5], [-4, 8], {
        title: ttl, xl: 'predictor x', yt: [[-4, '−4'], [0, '0'], [4, '4'], [8, '8']],
      });

      return [
        st(
          `Reduced QR solves OLS without ever squaring the condition number in \`X'X\`. Here ${n} points yield slope **${f(full.b1, 2)}** (clean slope without the far-right point: ${f(clean.b1, 2)}).`,
          ['Q, R = np.linalg.qr(X, mode="reduced")', 'beta = np.linalg.solve(R, Q.T @ y)'],
          S => {
            const m = scAx(S, 'OLS fit & residuals');
            S.curve('fit', [m(-2.8, full.b0 + full.b1 * -2.8), m(4.3, full.b0 + full.b1 * 4.3)], { c: 'var(--s1)', w: 2.5 });
            xs.forEach((x, i) => {
              const a = m(x, ys[i]), b = m(x, full.b0 + full.b1 * x);
              S.line('e' + i, a[0], a[1], b[0], b[1], { c: 'var(--s2)', w: 1.5, dash: 1 });
              S.dot('p' + i, a[0], a[1], i === n - 1 ? 7 : 5, { f: i === n - 1 ? 'var(--s8)' : 'var(--s1)' });
            });
            S.box('info', 468, 92, 250, 120, { t: `slope β₁ = ${f(full.b1, 2)}`, f: mix(1, 22), s: 'var(--s1)' });
            S.text('in2', 468, 232, 'Dashed orange lines: residuals e_i', { fs: 13, c: INK2 });
            S.text('in3', 468, 256, 'Xᵀ e = 0 exactly (orthogonal)', { fs: 13, c: INK2 });
          }
        ),
        st(
          `The hat matrix diagonal \`h_ii = sum(Q^2, axis=1)\` measures **leverage**: how far each x sits from the center. The sum of all leverages always equals \`p = 2\`, yet the single point at \`x = 4\` holds **h = ${f(full.h[n - 1], 2)}**.`,
          ['leverage = np.sum(Q * Q, axis=1)'],
          S => {
            const m = scAx(S, 'Leverage h_ii grows quadratically with |x − x̄|');
            S.curve('fit', [m(-2.8, full.b0 + full.b1 * -2.8), m(4.3, full.b0 + full.b1 * 4.3)], { c: 'var(--s1)', w: 2, o: 0.45 });
            xs.forEach((x, i) => {
              const a = m(x, ys[i]), rad = 4 + full.h[i] * 24;
              S.dot('p' + i, a[0], a[1], rad, { f: i === n - 1 ? 'var(--s8)' : 'var(--s1)' });
            });
            S.bars('hb', 466, 285, [full.h[6], full.h[0], full.h[n - 1]], {
              w: 64, g: 24, h: 170, max: 0.65,
              l: ['x ≈ 0', 'x = −2.5', 'x = 4.0'],
              f: (_, k) => k === 2 ? 'var(--s8)' : 'var(--s1)',
              title: 'Hat leverage h_ii', ty: 78,
            });
          }
        ),
        st(
          `Classical OLS pools one constant \`s²\` across every row. When noise variance grows as \`|x|^${p}\`, the high-leverage tails carry far larger errors. HC3 gives every row its own weight \`e_i² / (1 − h_ii)²\`.`,
          ['s2 = np.sum(residuals ** 2) / (n - p)', 'weights = (residuals / denom) ** 2'],
          S => {
            const m = scAx(S, `Noise band: Var(ε | x) ~ |x|^${p}`);
            const up = range(30).map(k => { const x = -2.8 + k * 7.1 / 29; return m(x, full.b0 + full.b1 * x + 1.4 * Math.sqrt(0.08 + (p ? Math.abs(x) ** p * 0.22 : 0.7))); });
            const dn = range(30).map(k => { const x = -2.8 + k * 7.1 / 29; return m(x, full.b0 + full.b1 * x - 1.4 * Math.sqrt(0.08 + (p ? Math.abs(x) ** p * 0.22 : 0.7))); });
            S.curve('band', [...up, ...dn.reverse()], { c: 'var(--s2)', w: 1, fill: mix(2, 25) });
            S.curve('fit', [m(-2.8, full.b0 + full.b1 * -2.8), m(4.3, full.b0 + full.b1 * 4.3)], { c: 'var(--s1)', w: 2.5 });
            xs.forEach((x, i) => {
              const a = m(x, ys[i]);
              S.dot('p' + i, a[0], a[1], 5, { f: 'var(--s1)' });
            });
            S.box('f1', 466, 98, 260, 56, { t: 'Classical: s² (one flat number)', fs: 13, f: mix(2, 28) });
            S.box('f2', 466, 176, 260, 62, { t: 'HC3: e_i² / (1 − h_ii)² per row', fs: 13, f: mix(3, 35), s: 'var(--s3)' });
          },
          false,
          {
            q: {
              prompt: 'Why does HC3 divide each squared residual `e_i²` by `(1 − h_ii)²`?',
              options: [
                'High-leverage points pull the fitted line toward themselves, shrinking their raw residual `e_i`',
                'Because hat leverages `h_ii` are always negative in OLS',
              ],
              answer: 0,
              why: 'Because E[e_i²] = (1 − h_ii)σ_i², dividing by (1 − h_ii)² prevents high-leverage observations from artificially under-estimating their own variance.',
            },
          }
        ),
        st(
          `The **sandwich** covariance \`(X'X)⁻¹ (X'ΩX) (X'X)⁻¹\` wraps the weighted meat between two bread matrices. At \`p = ${p}\`, nominal 95% CI coverage is **${covC}%** for classical OLS vs **${covH}%** for HC3.`,
          ['meat = (X * weights[:, None]).T @ X', 'cov_hc3 = xtx_inv @ meat @ xtx_inv'],
          S => {
            S.text('st', 56, 48, 'The HC3 sandwich covariance', { b: 1 });
            S.box('b1', 56, 76, 128, 52, { t: "bread: (X'X)⁻¹", fs: 12.5, f: mix(1, 35) });
            S.text('m1', 194, 102, '×', { a: 'middle', b: 1, fs: 18 });
            S.box('mt', 206, 76, 160, 52, { t: "meat: X' diag(w_i) X", fs: 12.5, f: mix(2, 40), s: 'var(--s2)' });
            S.text('m2', 376, 102, '×', { a: 'middle', b: 1, fs: 18 });
            S.box('b2', 388, 76, 128, 52, { t: "bread: (X'X)⁻¹", fs: 12.5, f: mix(1, 35) });
            S.bars('cv', 96, 320, [covC, covH], {
              w: 110, g: 70, h: 145, max: 100,
              l: ['Classical OLS', 'HC3 sandwich'],
              t: v => f(v, 0) + '%',
              f: (_, k) => k ? 'var(--s3)' : (p > 0 ? 'var(--s8)' : 'var(--s1)'),
              title: `95% CI coverage (Var ~ |x|^${p})`, ty: 158,
            });
            const y95 = 320 - 0.95 * 145;
            S.line('r95', 86, y95, 420, y95, { dash: 1, c: TODO });
            S.text('t95', 428, y95, '95% nominal', { fs: 12.5, c: INK2 });
          }
        ),
        st(
          out === 'outlier'
            ? `One high-leverage outlier at \`x = 4\` yanks the slope from **${f(clean.b1, 2)}** down to **${f(full.b1, 2)}**. **Cook's distance** multiplies residual size by \`h_ii / (1 − h_ii)²\` and lights up at **D = ${f(full.cd[n - 1], 2)}** (rule of thumb: \`4/n = ${f(4 / n, 2)}\`).`
            : `With no outlier at \`x = 4\`, the slope holds at **${f(full.b1, 2)}** and every Cook's distance stays tiny. Toggle **Point at x = 4 → outlier** above to watch it pull the line.`,
          ['return (residuals ** 2 / (p * s2)) * (leverage / (denom ** 2))'],
          S => {
            const m = scAx(S, 'Influence of point #14 on the fitted line');
            S.curve('cl', [m(-2.8, clean.b0 + clean.b1 * -2.8), m(4.3, clean.b0 + clean.b1 * 4.3)], { c: 'var(--s3)', w: 2.5, dash: 1 });
            S.curve('fit', [m(-2.8, full.b0 + full.b1 * -2.8), m(4.3, full.b0 + full.b1 * 4.3)], { c: out === 'outlier' ? BAD : 'var(--s1)', w: 2.5 });
            xs.forEach((x, i) => {
              const a = m(x, ys[i]);
              S.dot('p' + i, a[0], a[1], i === n - 1 ? 8 : 5, { f: i === n - 1 ? (out === 'outlier' ? BAD : 'var(--s3)') : 'var(--s1)' });
            });
            S.bars('cd', 466, 290, [full.cd[3], full.cd[9], full.cd[n - 1]], {
              w: 62, g: 24, h: 170, max: Math.max(1.5, full.cd[n - 1] * 1.1),
              l: ['pt #4', 'pt #10', 'pt #14'],
              f: (_, k) => k === 2 && out === 'outlier' ? 'var(--s8)' : 'var(--s1)',
              title: "Cook's distance D_i", ty: 78,
            });
          }
        ),
        st(
          `Finally, **VIF** checks collinearity among predictors: regress each column \`x_j\` on the other columns to get \`R_j²\`. When \`x2 ≈ 0.95 x1\`, \`R² ≈ 0.90\` so **VIF ≈ 10.4**—its coefficient variance inflates 10×!`,
          ['r2 = 1.0 - ss_res / max(ss_tot, 1e-12)', 'out[j] = 1.0 / max(1.0 - r2, 1e-12)'],
          S => {
            S.bars('vf', 110, 290, [10.4, 10.4, 1.04], {
              w: 110, g: 60, h: 185, max: 12,
              l: ['x1 (collinear)', 'x2 ≈ 0.95·x1', 'x3 (independent)'],
              t: v => f(v, 1),
              f: v => v > 5 ? 'var(--s8)' : 'var(--s3)',
              title: 'Variance Inflation Factor = 1 / (1 − R_j²)', ty: 56,
            });
            const y10 = 290 - (10 / 12) * 185;
            S.line('r10', 96, y10, 620, y10, { dash: 1, c: TODO });
            S.text('t10', 626, y10, 'VIF = 10', { fs: 12.5, c: INK2 });
          }
        ),
      ];
    },
  });

  /* ---------- st_e2_glm_irls ---------- */
  X('st_e2_glm_irls', {
    idea: 'GLMs separate the linear predictor η = Xβ from the response domain via a link function. Iteratively Reweighted Least Squares solves the exact MLE in ~5 Newton steps, and Pearson dispersion φ flags overdispersed counts.',
    params: [
      { id: 'alpha', label: 'Overdispersion α', kind: 'toggle', options: [0, 0.5, 1.5], default: 0.5 },
    ],
    build({ alpha }) {
      const xs = range(21).map(i => -1.5 + i * 3.5 / 20);
      const trueMu = xs.map(x => Math.exp(-0.25 + 1.1 * x));
      // OLS linear approximation on trueMu
      const xm = sum(xs) / xs.length, ym = sum(trueMu) / trueMu.length;
      const b1 = sum(xs.map((x, i) => (x - xm) * (trueMu[i] - ym))) / sum(xs.map(x => (x - xm) ** 2));
      const b0 = ym - b1 * xm;
      const olsY = xs.map(x => b0 + b1 * x);

      const irlsDev = [693, 456, 419, 414.2, 414.01, 414.00, 414.00, 414.00];
      const gdDev = range(41).map(k => 414.0 + 279 * Math.exp(-k / 16));
      const meanMu = 4.13;
      const phi = 1 + alpha * meanMu;
      const covNaive = alpha === 0 ? 95 : alpha === 0.5 ? 73 : 53;
      const covQuasi = 95;

      return [
        st(
          `On count data (\`E[Y|x] = exp(−0.25 + 1.1x)\`), naive OLS fits a straight line that dives **below zero** for \`x < −0.7\` and misses the exponential bend. A Poisson GLM models \`log(μ) = Xβ\` so \`μ = exp(η) > 0\` everywhere.`,
          ['eta = np.clip(X @ beta, -20.0, 20.0)', 'mu = np.exp(eta)'],
          S => {
            const m = S.axes('ax', 84, 58, 590, 240, [-1.6, 2.1], [-2, 8], {
              title: 'Count regression: Poisson log-link vs naive OLS',
              xl: 'predictor x', yt: [[-2, '−2'], [0, '0'], [4, '4'], [8, '8']],
            });
            const z0 = m(-1.6, 0)[1];
            S.line('zr', 84, z0, 674, z0, { dash: 1, c: BAD });
            S.text('zt', 678, z0, 'y = 0', { fs: 12, c: BAD });
            S.curve('ols', xs.map((x, i) => m(x, olsY[i])), { c: BAD, w: 2.5, dash: 1 });
            S.curve('poi', xs.map((x, i) => m(x, trueMu[i])), { c: 'var(--s1)', w: 3.5 });
            S.text('l1', 490, 90, 'Poisson IRLS: exp(Xβ)', { b: 1, c: 'var(--s1)', fs: 13 });
            S.text('l2', 490, 114, 'Naive OLS (goes negative!)', { b: 1, c: BAD, fs: 13 });
          }
        ),
        st(
          `Every canonical GLM supplies its own variance weight \`w_i\`. For logistic regression, \`w = μ(1 − μ)\` peaks at \`η = 0\` (maximum uncertainty) and fades in saturated tails. For Poisson, \`w = μ = exp(η)\` grows with the rate.`,
          ['mu = np.clip(sigmoid(eta), 1e-12, 1.0 - 1e-12)', 'w = np.maximum(mu * (1.0 - mu), 1e-12)'],
          S => {
            const m1 = S.axes('a1', 64, 70, 280, 220, [-4, 4], [0, 0.3], {
              title: 'Logistic weight w = μ(1 − μ)', xl: 'η = Xβ', yt: [[0, '0'], [0.25, '0.25']],
            });
            S.curve('wl', range(41).map(i => { const e = -4 + i * 0.2, p = sig(e); return m1(e, p * (1 - p)); }), { c: 'var(--s1)', w: 3 });
            const m2 = S.axes('a2', 424, 70, 280, 220, [-2, 2], [0, 8], {
              title: 'Poisson weight w = μ = exp(η)', xl: 'η = Xβ', yt: [[0, '0'], [4, '4'], [8, '8']],
            });
            S.curve('wp', range(41).map(i => { const e = -2 + i * 0.1; return m2(e, Math.exp(e)); }), { c: 'var(--s3)', w: 3 });
          }
        ),
        st(
          `Each **IRLS** iteration linearizes the link around the current \`η\` to form a working response \`z = η + (y − μ) / w\`, then solves a weighted least-squares step with weight matrix \`W = diag(w)\`.`,
          ['z = eta + (y - mu) / w', 'fisher = (X * w[:, None]).T @ X', 'beta_new = np.linalg.solve(fisher, X.T @ (w * z))'],
          S => {
            S.text('t', 60, 46, 'One IRLS (Fisher scoring) iteration', { b: 1 });
            [['β (current)', 56, 1], ['η = Xβ, μ = g⁻¹(η)', 216, 3], ['weights w & z', 392, 4], ['β_new (WLS solve)', 558, 1]].forEach(([txt, x, c], i) => {
              S.box('s' + i, x, 130, 146, 68, { t: txt, fs: 12.5, f: mix(c, 32), s: `var(--s${c})` });
              if (i < 3) S.line('ar' + i, x + 148, 164, x + 162, 164, { arr: 1 });
            });
            S.curve('loop', [[628, 206], [628, 260], [128, 260], [128, 208]], { c: 'var(--ink2)', w: 2, dash: 1 });
            S.text('lp', 378, 280, 'Repeat until max |β_new − β| < tol (typically 5–7 steps)', { a: 'middle', fs: 13, c: INK2 });
          }
        ),
        st(
          `Because Fisher scoring uses the exact second-order curvature \`X'WX\`, **IRLS hits the optimal deviance in 5–6 steps**. First-order gradient descent takes over 100 steps to catch up.`,
          ['if np.max(np.abs(beta_new - beta)) < tol:', 'se = np.sqrt(np.diag(np.linalg.inv(fisher)))'],
          S => {
            const m = S.axes('ax', 88, 60, 580, 240, [0, 40], [400, 710], {
              title: 'Logistic deviance vs iteration', xl: 'iteration', yt: [[414, '414'], [550, '550'], [700, '700']],
            });
            S.curve('gd', gdDev.map((d, k) => m(k, d)), { c: 'var(--s2)', w: 2.5, dash: 1 });
            S.curve('ir', irlsDev.map((d, k) => m(k, d)), { c: 'var(--s1)', w: 3.5 });
            const e5 = m(5, irlsDev[5]);
            S.dot('d5', e5[0], e5[1], 7, { f: 'var(--s3)' });
            S.text('t5', e5[0] + 12, e5[1] - 18, 'IRLS converged at iter 5–6', { b: 1, fs: 13 });
            S.text('tg', 460, 145, 'Gradient descent (still falling)', { fs: 13, c: 'var(--s2)', b: 1 });
          },
          false,
          {
            q: {
              prompt: 'Why does IRLS converge in ~5 iterations where gradient descent takes 100+?',
              options: [
                'IRLS is Newton-Raphson / Fisher scoring: it rescales each step by the inverse Hessian `(XᵀWX)⁻¹`',
                'IRLS ignores the link function and fits OLS once',
              ],
              answer: 0,
              why: 'Preconditioning the score by the exact Fisher information matrix yields quadratic convergence near the MLE.',
            },
          }
        ),
        st(
          `Poisson **deviance** \`2 Σ [y log(y/μ) − (y − μ)]\` compares your fitted model against a saturated model that hits every data point. For a well-specified Poisson model, \`deviance / (n − p) ≈ 1\`.`,
          ['deviance = float(2.0 * np.sum(term - (y - mu)))'],
          S => {
            const obs = [0, 2, 1, 5, 4, 9, 8];
            const fit = [0.6, 1.1, 1.9, 3.2, 5.0, 7.6, 10.5];
            S.bars('ob', 90, 280, obs, { w: 36, g: 46, h: 180, max: 12, n: 1, title: 'Observed counts (blue) vs fitted μ (orange)', ty: 56, l: range(7).map(i => 'i=' + (i + 1)) });
            fit.forEach((v, i) => {
              const x = 90 + i * 82 + 18, y = 280 - (v / 12) * 180;
              S.dot('mu' + i, x, y, 7, { f: 'var(--s2)' });
            });
          }
        ),
        st(
          `Real count data often has **overdispersion**: \`Var(Y) = μ + αμ²\`. At \`α = ${alpha}\`, Pearson dispersion is **φ ≈ ${f(phi, 2)}**—inflating true SEs by \`√φ = ${f(Math.sqrt(phi), 2)}×\`. Naive Poisson 95% CI coverage drops to **${covNaive}%**, while quasi-Poisson \`SE · √φ\` restores **${covQuasi}%**.`,
          ['return float(np.sum(((y - mu) ** 2) / np.maximum(mu, 1e-12)) / (n - p))'],
          S => {
            S.box('ph', 56, 86, 250, 56, { t: `Pearson φ ≈ ${f(phi, 2)}`, fs: 14, b: 1, f: alpha > 0 ? mix(8, 35) : mix(3, 35), s: alpha > 0 ? BAD : GOOD });
            S.text('ph2', 56, 164, `True SE inflation: √φ ≈ ${f(Math.sqrt(phi), 2)}×`, { fs: 13.5, b: 1, c: INK2 });
            S.bars('cv', 360, 290, [covNaive, covQuasi], {
              w: 110, g: 60, h: 180, max: 100,
              l: ['Naive Poisson SE', 'Quasi-Poisson (×√φ)'],
              t: v => f(v, 0) + '%',
              f: (_, k) => k ? 'var(--s3)' : (alpha > 0 ? 'var(--s8)' : 'var(--s1)'),
              title: `95% CI coverage (α = ${alpha})`, ty: 60,
            });
            const y95 = 290 - 0.95 * 180;
            S.line('r95', 348, y95, 670, y95, { dash: 1, c: TODO });
          }
        ),
      ];
    },
  });

  /* ---------- st_e3_dags_ipw ---------- */
  X('st_e3_dags_ipw', {
    idea: 'Causal inference starts with the graph: block backdoor confounders and never condition on colliders. Doubly Robust AIPW combines propensity weights and outcome models so you stay unbiased whenever either model is right.',
    params: [
      { id: 'scen', label: 'Misspecified model', kind: 'toggle', options: ['none', 'outcome', 'propensity'], default: 'outcome' },
    ],
    build({ scen }) {
      const est = {
        none: { naive: 4.18, ipw: 2.01, or: 2.00, aipw: 2.00 },
        outcome: { naive: 4.18, ipw: 2.01, or: 3.31, aipw: 2.02 },
        propensity: { naive: 4.18, ipw: 3.31, or: 2.00, aipw: 2.01 },
      }[scen];
      const colliderAte = -0.14;
      const dag = (S, mode) => {
        const isCol = mode === 'collider';
        S.box('nX', 290, isCol ? 248 : 54, 150, 50, {
          t: isCol ? 'Collider C (conditioned!)' : 'Confounder X',
          fs: 13, b: 1,
          f: isCol ? mix(8, 45) : mix(4, 35),
          s: isCol ? BAD : 'var(--s4)',
        });
        S.box('nA', 90, 160, 120, 50, { t: 'Treatment A', fs: 13, b: 1, f: mix(1, 35), s: 'var(--s1)' });
        S.box('nY', 520, 160, 120, 50, { t: 'Outcome Y', fs: 13, b: 1, f: mix(3, 35), s: 'var(--s3)' });
        S.line('eAY', 214, 185, 514, 185, { c: GOOD, w: 3, arr: 1 });
        S.text('tAY', 365, 168, 'causal effect = +2.0', { a: 'middle', b: 1, fs: 13, c: GOOD });
        if (!isCol) {
          S.line('eXA', 300, 106, 175, 156, { c: BAD, w: 2.5, arr: 1 });
          S.line('eXY', 430, 106, 555, 156, { c: BAD, w: 2.5, arr: 1 });
        } else {
          S.line('eAC', 175, 212, 300, 250, { c: BAD, w: 2.5, arr: 1 });
          S.line('eYC', 555, 212, 430, 250, { c: BAD, w: 2.5, arr: 1 });
        }
      };

      return [
        st(
          `Confounder \`X\` feeds both treatment \`A\` and outcome \`Y\`, opening a **backdoor path** \`A ← X → Y\`. Taking a raw difference in means \`E[Y|A=1] − E[Y|A=0]\` returns **${f(est.naive, 2)}** instead of the true **2.00**.`,
          ['return float(np.mean(Y[A == 1]) - np.mean(Y[A == 0]))'],
          S => {
            dag(S, 'confounder');
            S.text('nv', 365, 308, `Naive ATE = ${f(est.naive, 2)}  (true = 2.00, confounding bias = +${f(est.naive - 2, 2)})`, { a: 'middle', b: 1, c: BAD });
          }
        ),
        st(
          `**Hájek IPW** reweights each treated row by \`1 / e(X)\` and each control row by \`1 / (1 − e(X))\`, clipping extreme propensities to \`[clip, 1 − clip]\` and normalizing by the sum of weights so the pseudo-population balances \`X\`.`,
          ['e_c = np.clip(np.asarray(e, dtype=np.float64), clip, 1.0 - clip)', 'w1 = A / e_c', 'return float(np.sum(w1 * Y) / np.sum(w1) - np.sum(w0 * Y) / np.sum(w0))'],
          S => {
            S.text('t', 70, 48, 'Treated units with low propensity e(X) get larger inverse weights', { b: 1 });
            const ps = [0.8, 0.5, 0.25, 0.1];
            ps.forEach((pr, i) => {
              const x = 90 + i * 155;
              S.box('p' + i, x, 92, 120, 44, { t: `e(X) = ${f(pr, 2)}`, fs: 13, f: mix(1, 28) });
              S.line('a' + i, x + 60, 140, x + 60, 178, { arr: 1 });
              const h = Math.min(130, (1 / pr) * 13);
              S.box('w' + i, x + 22, 315 - h, 76, h, { t: `${f(1 / pr, 1)}×`, fs: 13, b: 1, f: pr <= 0.15 ? mix(2, 48) : mix(3, 38) });
            });
            S.text('nt', 90, 344, 'Divide weighted sum by sum(w₁) and sum(w₀) — Hajek normalization keeps weights summing to 1.', { fs: 13, c: INK2 });
          }
        ),
        st(
          `**Outcome regression (T-learner)** fits separate models \`μ₁(X)\` on treated rows and \`μ₀(X)\` on control rows, then predicts both counterfactuals for **every** unit and averages \`μ₁(X_i) − μ₀(X_i)\`.`,
          ['b1 = np.linalg.lstsq(Xd[A == 1], Y[A == 1], rcond=None)[0]', 'b0 = np.linalg.lstsq(Xd[A == 0], Y[A == 0], rcond=None)[0]', 'return float(np.mean(mu1 - mu0)), mu1, mu0'],
          S => {
            const m = S.axes('ax', 90, 62, 560, 230, [-2, 2], [-2, 8], {
              title: 'Counterfactual curves μ₁(x) and μ₀(x)', xl: 'confounder x', yt: [[0, '0'], [4, '4'], [8, '8']],
            });
            const xs = range(21).map(i => -2 + i * 0.2);
            S.curve('m1', xs.map(x => m(x, 3.5 + 1.6 * x + 0.4 * x * x)), { c: 'var(--s1)', w: 3 });
            S.curve('m0', xs.map(x => m(x, 1.5 + 1.6 * x + 0.4 * x * x)), { c: 'var(--s2)', w: 3 });
            const p1 = m(0.4, 3.5 + 1.6 * 0.4 + 0.4 * 0.16), p0 = m(0.4, 1.5 + 1.6 * 0.4 + 0.4 * 0.16);
            S.line('gap', p0[0], p0[1], p1[0], p1[1], { c: GOOD, w: 3, arr: 1 });
            S.text('gl', p1[0] + 12, (p1[1] + p0[1]) / 2, 'μ₁(x) − μ₀(x) = +2.0', { b: 1, c: GOOD, fs: 13 });
          }
        ),
        st(
          `**Doubly Robust AIPW** starts with the outcome plug-in \`μ₁ − μ₀\` and adds an IPW-weighted residual correction \`A(Y − μ₁)/e − (1 − A)(Y − μ₀)/(1 − e)\`. Its standard error is simply \`std(ψ) / √n\`.`,
          ['psi = (mu1 - mu0) + A * (Y - mu1) / e_c - (1.0 - A) * (Y - mu0) / (1.0 - e_c)', 'se = float(np.std(psi, ddof=1) / np.sqrt(len(psi)))'],
          S => {
            S.text('t', 60, 56, 'Anatomy of the AIPW influence score ψ_i', { b: 1 });
            S.box('p1', 60, 108, 220, 62, { t: 'μ₁(X_i) − μ₀(X_i)', fs: 14, b: 1, f: mix(1, 35), s: 'var(--s1)' });
            S.text('p1l', 170, 188, 'outcome plug-in', { a: 'middle', fs: 12.5, c: INK2 });
            S.text('pl', 302, 139, '+', { a: 'middle', b: 1, fs: 22 });
            S.box('p2', 324, 108, 376, 62, { t: 'A(Y − μ₁)/e − (1 − A)(Y − μ₀)/(1 − e)', fs: 13, b: 1, f: mix(3, 35), s: 'var(--s3)' });
            S.text('p2l', 512, 188, 'IPW residual debiasing', { a: 'middle', fs: 12.5, c: INK2 });
            S.text('n1', 60, 226, '• If outcome model is right: residual (Y − μ) has mean 0 → bias vanishes.', { fs: 13.5 });
            S.text('n2', 60, 258, '• If propensity e(X) is right: IPW reweighting cancels outcome error → bias vanishes.', { fs: 13.5 });
          }
        ),
        st(
          `Scenario **\`misspec = ${scen}\`**: ${scen === 'none' ? 'both nuisance models are right, so IPW, Outcome Reg, and AIPW all hit 2.00.' : scen === 'outcome' ? 'Outcome regression fails (' + f(est.or, 2) + '), yet **AIPW** leans on propensity weights and nails **' + f(est.aipw, 2) + '**!' : 'IPW fails (' + f(est.ipw, 2) + '), yet **AIPW** leans on the outcome model and nails **' + f(est.aipw, 2) + '**!'} Toggle scenarios above.`,
          ['ate = float(np.mean(psi))'],
          S => {
            S.bars('dr', 84, 300, [est.naive, est.ipw, est.or, est.aipw], {
              w: 105, g: 48, h: 190, max: 4.6,
              l: ['Naive', 'IPW (Hajek)', 'Outcome Reg', 'AIPW (DR)'],
              t: v => f(v, 2),
              f: v => Math.abs(v - 2.0) < 0.2 ? 'var(--s3)' : 'var(--s8)',
              title: `Estimated ATE when misspec = "${scen}" (true = 2.00)`, ty: 56,
            });
            const y2 = 300 - (2.0 / 4.6) * 190;
            S.line('r2', 74, y2, 680, y2, { dash: 1, c: TODO });
            S.text('t2', 686, y2, '2.0', { fs: 12.5, b: 1 });
          },
          false,
          {
            q: {
              prompt: 'When is the Doubly Robust AIPW estimator statistically consistent for the true ATE?',
              options: [
                'Whenever EITHER the propensity model e(X) OR the outcome model μ(A, X) is correctly specified',
                'Only when BOTH models are 100% correctly specified',
              ],
              answer: 0,
              why: 'The product of the propensity error and outcome error drives AIPW bias—so either error being zero eliminates asymptotic bias.',
            },
          }
        ),
        st(
          `Warning: adding a **post-treatment collider** \`C\` (caused by both \`A\` and \`Y\`) to your regression opens a spurious negative path and flips the estimated effect from **+2.00** all the way to **${f(colliderAte, 2)}**!`,
          ['return float(np.mean(mu1 - mu0)), mu1, mu0'],
          S => {
            dag(S, 'collider');
            S.text('cb', 365, 336, `Controlling for C flips ATE from +2.00 → ${f(colliderAte, 2)} (collider bias!)`, { a: 'middle', b: 1, c: BAD });
          }
        ),
      ];
    },
  });

  /* ---------- st_e4_did_iv ---------- */
  X('st_e4_did_iv', {
    idea: 'When an unobserved confounder U hides from your features, lean on external structure: Difference-in-Differences cancels static group gaps under parallel trends, while 2SLS isolates clean variation from an instrument Z.',
    params: [
      { id: 'zs', label: 'Instrument strength', kind: 'toggle', options: [0.15, 0.5, 1.0], default: 0.5 },
      { id: 'trend', label: 'Pre-trends', kind: 'toggle', options: ['parallel', 'diverging'], default: 'parallel' },
    ],
    build({ zs, trend }) {
      const div = trend === 'diverging';
      const ts = range(10);
      const ctrl = ts.map(t => 10 + 0.4 * t);
      const treat = ts.map(t => 13 + 0.4 * t + (div ? 0.55 * t : 0) + (t >= 6 ? 2.5 : 0));
      const cf = ts.map(t => 13 + 0.4 * t);
      const didEst = (treat[6] - treat[5]) - (ctrl[6] - ctrl[5]);
      const fMap = { 0.15: 7.6, 0.5: 74.0, 1.0: 292.0 };
      const rmseMap = { 0.15: 1.85, 0.5: 0.17, 1.0: 0.08 };
      const ivEstMap = { 0.15: 1.98, 0.5: 1.52, 1.0: 1.50 };
      const fVal = fMap[zs], ivVal = ivEstMap[zs], ivRmse = rmseMap[zs];

      return [
        st(
          `**2×2 Difference-in-Differences** subtracts the control group's time shift from the treated group's time shift. Under parallel trends, baseline gaps cancel and the dashed counterfactual reveals the exact **+${f(didEst, 2)}** policy jump.`,
          ['est = float((np.mean(tp1) - np.mean(tp0)) - (np.mean(cp1) - np.mean(cp0)))', 'var = sum(np.var(a, ddof=1) / len(a) for a in (tp0, tp1, cp0, cp1))'],
          S => {
            const m = S.axes('ax', 84, 56, 580, 240, [0, 9], [9, 24], {
              title: `Panel DiD (${trend} pre-trends, policy starts at t = 6)`,
              xl: 'time period', yt: [[10, '10'], [15, '15'], [20, '20']],
            });
            const x6 = m(5.5, 9)[0];
            S.line('pol', x6, 56, x6, 296, { dash: 1, c: TODO });
            S.curve('c', ts.map(t => m(t, ctrl[t])), { c: 'var(--s2)', w: 3 });
            S.curve('cf', ts.slice(5).map(t => m(t, cf[t])), { c: 'var(--s1)', w: 2, dash: 1 });
            S.curve('tr', ts.map(t => m(t, treat[t])), { c: 'var(--s1)', w: 3.5 });
            S.text('lc', 550, m(8, ctrl[8])[1] + 18, 'Control', { b: 1, c: 'var(--s2)', fs: 13 });
            S.text('lt', 530, m(8, treat[8])[1] - 14, 'Treated', { b: 1, c: 'var(--s1)', fs: 13 });
          }
        ),
        st(
          div
            ? `**Parallel trends violated!** In the 6 pre-periods, \`y_treat − y_ctrl\` climbs by **+0.55 per period** (\`p < 0.001\`). DiD mistakes pre-existing momentum for policy lift and overstates +2.50 as **+${f(didEst, 2)}**.`
            : `**Parallel-trends check:** regress the pre-period gap \`y_treat − y_ctrl\` on time \`t = 0..5\`. Here the pre-slope is **0.00** (\`p > 0.5\`), supporting DiD. Toggle **Pre-trends → diverging** to see it fail.`,
          ['slope = float(np.sum(tc * (diff - np.mean(diff))) / ss_t)', 'p_val = float(t_two_sided_p(t_stat, df))'],
          S => {
            const m = S.axes('ax', 90, 62, 560, 230, [0, 5], [1, 7], {
              title: 'Pre-treatment gap: y_treat(t) − y_ctrl(t) for t = 0..5',
              xl: 'pre-period t', yt: [[2, '2'], [4, '4'], [6, '6']],
            });
            const gaps = range(6).map(t => treat[t] - ctrl[t]);
            S.curve('gp', gaps.map((g, t) => m(t, g)), { c: div ? BAD : GOOD, w: 3.5 });
            gaps.forEach((g, t) => { const p = m(t, g); S.dot('d' + t, p[0], p[1], 6, { f: div ? BAD : GOOD }); });
            S.text('sl', 360, 92, div ? 'Pre-trend slope = +0.55/period (p < 0.001 → FAIL!)' : 'Pre-trend slope = 0.00/period (parallel → PASS)', { a: 'middle', b: 1, c: div ? BAD : GOOD });
          }
        ),
        st(
          `Now suppose an **unobserved** confounder \`U\` drives both treatment \`D\` and outcome \`Y\`. No regression adjustment can block \`U\`. Instead, a randomized instrument \`Z\` nudges \`D\` without touching \`Y\` directly.`,
          ['W_first = np.hstack([W_null, z_mat])', 'd_hat = W_first @ gamma'],
          S => {
            S.box('nZ', 50, 170, 130, 50, { t: 'Instrument Z', fs: 13, b: 1, f: mix(3, 35), s: 'var(--s3)' });
            S.box('nD', 256, 170, 136, 50, { t: 'Treatment D', fs: 13, b: 1, f: mix(1, 35), s: 'var(--s1)' });
            S.box('nY', 504, 170, 126, 50, { t: 'Outcome Y', fs: 13, b: 1, f: mix(1, 35), s: 'var(--s1)' });
            S.box('nU', 382, 52, 130, 50, { t: 'Unobserved U', fs: 13, b: 1, f: mix(8, 38), s: BAD, dash: 1 });
            S.line('eZD', 184, 195, 250, 195, { c: GOOD, w: 3, arr: 1 });
            S.line('eDY', 396, 195, 498, 195, { c: 'var(--s1)', w: 3, arr: 1 });
            S.line('eUD', 410, 104, 340, 166, { c: BAD, w: 2, dash: 1, arr: 1 });
            S.line('eUY', 484, 104, 554, 166, { c: BAD, w: 2, dash: 1, arr: 1 });
            S.text('ex', 360, 290, 'Exclusion restriction: Z has NO direct arrow into Y (only through D).', { a: 'middle', fs: 13.5, c: INK2 });
          }
        ),
        st(
          `**Two-Stage Least Squares:** Stage 1 regresses \`D\` on \`Z\` to get clean variation \`D̂\` (uncorrelated with \`U\`). Stage 2 regresses \`Y\` on \`D̂\`. Naive OLS reports **2.38** (confounded), while strong 2SLS recovers **${f(ivVal, 2)}** (true: 1.50).`,
          ['W_stage2 = np.hstack([W_null, d_hat[:, None]])', 'theta = np.linalg.lstsq(W_stage2, y, rcond=None)[0]'],
          S => {
            S.bars('iv', 130, 290, [1.50, 2.38, ivVal], {
              w: 110, g: 70, h: 185, max: 3.0,
              l: ['True effect', 'Naive OLS', `2SLS (z=${zs})`],
              t: v => f(v, 2),
              f: (_, k) => k === 0 ? 'var(--s1)' : k === 1 ? 'var(--s8)' : (zs >= 0.5 ? 'var(--s3)' : 'var(--s2)'),
              title: 'Recovering causal effect under unobserved confounding U', ty: 56,
            });
            const y15 = 290 - (1.5 / 3.0) * 185;
            S.line('r15', 110, y15, 640, y15, { dash: 1, c: TODO });
          }
        ),
        st(
          `A classic implementation bug in 2SLS: Stage 2 gives the right \`θ\`, **not** the right residuals! You must compute \`resid = y − W_actual @ θ\` using the **actual \`d\`** (not \`d_hat\`), then scale \`(W_stage2' W_stage2)⁻¹\`.`,
          ['W_actual = np.hstack([W_null, d[:, None]])', 'resid = y - W_actual @ theta', 'cov = sigma2 * np.linalg.inv(W_stage2.T @ W_stage2)'],
          S => {
            S.box('w1', 64, 96, 292, 64, { t: 'Wrong: resid = y − θ · d_hat', fs: 13.5, b: 1, f: mix(8, 35), s: BAD });
            S.text('w1l', 210, 178, 'mixes first-stage noise into σ²', { a: 'middle', fs: 12.5, c: BAD });
            S.box('w2', 404, 96, 292, 64, { t: 'Right: resid = y − θ · d  (actual d)', fs: 13.5, b: 1, f: mix(3, 38), s: GOOD });
            S.text('w2l', 550, 178, 'then cov = σ² (W_stage2ᵀ W_stage2)⁻¹', { a: 'middle', fs: 12.5, c: GOOD });
            S.text('nt', 380, 224, 'Using stage-2 software SEs verbatim from OLS(y ~ d_hat) is one of the most common IV bugs.', { a: 'middle', fs: 13.5, c: INK2 });
          },
          false,
          {
            q: {
              prompt: 'After estimating `theta` by regressing `y` on `[1, X, d_hat]`, which matrix must you use to compute the 2SLS residuals `y - W @ theta`?',
              options: [
                '`W_actual = [1, X, d]` using the actual endogenous `d`',
                '`W_stage2 = [1, X, d_hat]` using the stage-1 fitted `d_hat`',
              ],
              answer: 0,
              why: 'The structural error is `eps = y - beta * d`, not `y - beta * d_hat`; using `d_hat` mixes first-stage prediction noise into the residual variance.',
            },
          }
        ),
        st(
          `Watch the **Stock–Yogo rule (\`F > 10\`)**: at \`z_strength = ${zs}\`, first-stage **F = ${f(fVal, 1)}** and 2SLS RMSE is **${f(ivRmse, 2)}**. ${fVal < 10 ? 'Below F = 10, the Wald denominator nears zero: variance explodes and finite-sample 2SLS drifts back toward OLS!' : 'Above F = 10, 2SLS is sharp and unbiased. Try 0.15 above to see weak-instrument collapse!'}`,
          ['first_stage_f = float(((rss0 - rss1) / q) / max(rss1 / df2, 1e-15))'],
          S => {
            S.bars('fs', 80, 290, [7.6, 74.0, 292.0], {
              w: 72, g: 32, h: 175, max: 310,
              l: ['z=0.15', 'z=0.50', 'z=1.00'],
              t: v => 'F=' + f(v, 0),
              f: (v, k) => (k === [0.15, 0.5, 1.0].indexOf(zs)) ? (v < 10 ? 'var(--s8)' : 'var(--s3)') : 'var(--surface2)',
              title: 'First-stage F (rule: F > 10)', ty: 66,
            });
            S.bars('rm', 420, 290, [1.85, 0.17, 0.08], {
              w: 72, g: 32, h: 175, max: 2.1,
              l: ['z=0.15', 'z=0.50', 'z=1.00'],
              t: v => f(v, 2),
              f: (_, k) => (k === [0.15, 0.5, 1.0].indexOf(zs)) ? (k === 0 ? 'var(--s8)' : 'var(--s1)') : 'var(--surface2)',
              title: '2SLS RMSE across strengths', ty: 66,
            });
          }
        ),
      ];
    },
  });

  /* ---------- st_e5_survival ---------- */
  X('st_e5_survival', {
    idea: 'Right-censored clocks still tell you who survived up to follow-up. Kaplan-Meier keeps censored subjects in the risk set until exit, and Cox PH estimates hazard ratios without ever modeling the baseline hazard.',
    params: [
      { id: 'hr', label: 'True hazard ratio', kind: 'toggle', options: [0.4, 0.55, 0.85], default: 0.55 },
    ],
    build({ hr }) {
      // Toy 6-subject cohort matching unit test: times=[1,2,2,3,4,5], events=[1,1,0,1,0,1]
      const toy = [
        { id: 'u1', t: 1, e: 1 },
        { id: 'u2', t: 2, e: 1 },
        { id: 'u3', t: 2, e: 0 },
        { id: 'u4', t: 3, e: 1 },
        { id: 'u5', t: 4, e: 0 },
        { id: 'u6', t: 5, e: 1 },
      ];
      const kmT = [0, 1, 2, 3, 5];
      const kmS = [1.0, 5 / 6, 2 / 3, 4 / 9, 0.0];
      const kmSe = [0.0, 0.152, 0.192, 0.222, 0.0];
      const baseRate = 0.08;
      const ts = range(25).map(i => i);
      const sCtrl = ts.map(t => Math.exp(-baseRate * t));
      const sTr = ts.map(t => Math.exp(-baseRate * hr * t));
      const trueMed = Math.log(2) / (baseRate * hr);
      const naiveMed = { 0.4: 6.4, 0.55: 6.9, 0.85: 6.8 }[hr];
      const chi2Val = { 0.4: 34.2, 0.55: 17.6, 0.85: 1.5 }[hr];

      return [
        st(
          `Six subjects followed over time. Solid dots are **observed events** (\`event = 1\`); vertical bars are **right-censored** (\`event = 0\`): we know they survived past time \`t\`, not when they will eventually fail.`,
          ['event_times = np.unique(times[events == 1])'],
          S => {
            S.text('h', 80, 46, 'Swimmer plot: observed events vs right-censored clocks', { b: 1 });
            toy.forEach((u, i) => {
              const y = 84 + i * 40, x0 = 110, x1 = 110 + u.t * 95;
              S.text('l' + i, 96, y, u.id, { a: 'end', fs: 13, c: INK2 });
              S.line('b' + i, x0, y, x1, y, { c: u.e ? 'var(--s1)' : 'var(--s3)', w: 4 });
              if (u.e) {
                S.dot('e' + i, x1, y, 7, { f: 'var(--s8)' });
              } else {
                S.line('c' + i, x1, y - 9, x1, y + 9, { c: 'var(--s3)', w: 3.5 });
                S.text('ct' + i, x1 + 10, y, 'censored (still alive)', { fs: 12, c: GOOD });
              }
            });
            S.line('ax', 110, 326, 620, 326, { c: 'var(--line)' });
            range(6).forEach(t => S.text('xt' + t, 110 + t * 95, 344, 't=' + t, { a: 'middle', fs: 12, c: INK2 }));
          }
        ),
        st(
          `**Kaplan–Meier** steps down ONLY at observed event times by \`(1 − d_k / n_k)\`. At \`t = 2\`, subject \`u3\` is censored right at \`t = 2\`—so \`u3\` is **still in the risk set \`n_k = 5\`** during that failure, then exits before \`t = 3\`.`,
          ['n_k = float(np.sum(times >= tk))', 'd_k = float(np.sum((times == tk) & (events == 1)))', 's_cur *= 1.0 - d_k / n_k'],
          S => {
            const m = S.axes('ax', 86, 60, 560, 230, [0, 5.5], [0, 1.05], {
              title: 'Exact Kaplan–Meier product-limit curve S(t)', xl: 'time t', yt: [[0, '0'], [0.5, '0.5'], [1, '1.0']],
            });
            const stepPts = [];
            for (let i = 0; i < kmT.length; i++) {
              if (i > 0) stepPts.push(m(kmT[i], kmS[i - 1]));
              stepPts.push(m(kmT[i], kmS[i]));
            }
            S.curve('km', stepPts, { c: 'var(--s1)', w: 3.5 });
            [[1, 5 / 6, '5/6'], [2, 2 / 3, '2/3 (n=5)'], [3, 4 / 9, '4/9 (n=3)'], [5, 0, '0']].forEach(([t, s, lbl], k) => {
              const p = m(t, s);
              S.dot('k' + k, p[0], p[1], 6, { f: 'var(--s1)' });
              S.text('kl' + k, p[0] + 10, p[1] - 12, lbl, { fs: 12.5, b: 1 });
            });
          }
        ),
        st(
          `**Greenwood's formula** accumulates \`d_k / (n_k (n_k − d_k))\` at each failure. As subjects fail or leave follow-up, \`n_k\` shrinks and the confidence band widens in the right tail.`,
          ['gw_sum += d_k / (n_k * (n_k - d_k))', 'se[k] = s_cur * np.sqrt(gw_sum)'],
          S => {
            const m = S.axes('ax', 86, 60, 560, 230, [0, 5.5], [0, 1.05], {
              title: 'Kaplan–Meier curve with ±1 Greenwood SE', xl: 'time t', yt: [[0, '0'], [0.5, '0.5'], [1, '1.0']],
            });
            const hi = kmT.map((t, i) => m(t, Math.min(1, kmS[i] + kmSe[i])));
            const lo = kmT.map((t, i) => m(t, Math.max(0, kmS[i] - kmSe[i])));
            S.curve('bd', [...hi, ...lo.reverse()], { c: 'var(--s1)', w: 1, fill: mix(1, 22) });
            S.curve('km', kmT.map((t, i) => m(t, kmS[i])), { c: 'var(--s1)', w: 3 });
            S.text('gn', 370, 92, 'Smaller n_k at late t → larger Greenwood SE', { fs: 13, c: INK2 });
          },
          false,
          {
            q: {
              prompt: 'Why does dropping right-censored users (`times[events == 1]`) bias median survival sharply downward?',
              options: [
                'Long survivors are the most likely to reach the end of follow-up censored, so dropping them deletes the right tail',
                'Because censored users have negative durations',
              ],
              answer: 0,
              why: 'Right-censoring preferentially occurs among subjects with long true event times; deleting them biases every summary statistic downward.',
            },
          }
        ),
        st(
          `On a two-arm cohort with true **HR = ${hr}**, true treatment median is **${f(trueMed, 1)}** (dashed \`S = 0.5\`). Dropping censored rows shrinks the reported median to **${f(naiveMed, 1)}**—a massive downward error!`,
          ['return event_times, surv, se'],
          S => {
            const m = S.axes('ax', 80, 58, 390, 235, [0, 24], [0, 1.05], {
              title: `Survival curves (HR = ${hr})`, xl: 'time', yt: [[0, '0'], [0.5, '0.5'], [1, '1.0']],
            });
            const y5 = m(0, 0.5)[1];
            S.line('m5', 80, y5, 470, y5, { dash: 1, c: TODO });
            S.curve('c0', ts.map((t, i) => m(t, sCtrl[i])), { c: 'var(--s2)', w: 3 });
            S.curve('c1', ts.map((t, i) => m(t, sTr[i])), { c: 'var(--s1)', w: 3.5 });
            S.bars('mb', 515, 290, [Math.min(22, trueMed), naiveMed], {
              w: 74, g: 30, h: 175, max: 23,
              l: ['KM median', 'Naive'],
              t: v => f(v, 1),
              f: (_, k) => k ? 'var(--s8)' : 'var(--s3)',
              title: 'Treated median', ty: 62,
            });
          }
        ),
        st(
          `The **Mantel–Cox log-rank test** compares observed events \`O₁\` in arm 1 against expected \`E₁ = Σ d_k (n₁k / n_k)\` under equal hazards. At \`HR = ${hr}\`, \`χ² ≈ ${f(chi2Val, 1)}\` (${chi2Val > 10 ? 'strong separation!' : 'borderline separation.'}).`,
          ['e1_tot += d_k * (n1_k / n_k)', 'chi2 = float(((o1_tot - e1_tot) ** 2) / max(v_tot, 1e-12))', 'p_val = float(chi2_sf(chi2, 1))'],
          S => {
            S.bars('lr', 140, 290, [34.2, 17.6, 1.5], {
              w: 110, g: 70, h: 185, max: 38,
              l: ['HR = 0.40', 'HR = 0.55', 'HR = 0.85'],
              t: v => 'χ²=' + f(v, 1),
              f: (_, k) => k === [0.4, 0.55, 0.85].indexOf(hr) ? 'var(--s1)' : 'var(--surface2)',
              title: 'Log-rank χ² statistic across hazard ratios (3.84 = p < 0.05)', ty: 56,
            });
            const y38 = 290 - (3.84 / 38) * 185;
            S.line('r38', 120, y38, 640, y38, { dash: 1, c: TODO });
          }
        ),
        st(
          `**Cox Proportional Hazards** models \`h(t|x) = h₀(t) exp(x'β)\`. At every event time, \`h₀(t)\` cancels out of the risk-set probability \`exp(x_i'β) / Σ_{j∈R} exp(x_j'β)\`, and Newton–Raphson recovers \`HR = exp(β) ≈ ${hr}\`.`,
          ['pw = w / s0', 'grad += np.sum(X[ev_mask], axis=0) - d_k * x_bar', 'return beta, np.exp(beta)'],
          S => {
            S.text('t', 70, 56, 'Partial likelihood cancels the unknown baseline hazard h₀(t)', { b: 1 });
            S.box('num', 140, 108, 480, 48, { t: 'h₀(t) · exp(x_iᵀ β)      ← failing subject i', fs: 14, f: mix(1, 30) });
            S.line('div', 140, 168, 620, 168, { c: 'var(--ink)', w: 2 });
            S.box('den', 140, 180, 480, 48, { t: 'Σ_{j ∈ R(t)} h₀(t) · exp(x_jᵀ β)    ← all still at risk', fs: 14, f: mix(3, 30) });
            S.text('res', 380, 276, `h₀(t) cancels → pure softmax weights pw over risk set → exp(β̂) ≈ ${hr}`, { a: 'middle', b: 1, fs: 14, c: GOOD });
          }
        ),
      ];
    },
  });

  /* ---------- st_e6_incident ---------- */
  X('st_e6_incident', {
    idea: 'A helpful onboarding feature looked like it hurt outcomes, retention looked cut in half, and IPW exploded—with zero crashes. Three silent statistical bugs hid inside a clean-looking pipeline.',
    params: [
      { id: 'cs', label: 'Collider feedback strength', kind: 'toggle', options: [0.5, 1.4, 2.5], default: 1.4 },
    ],
    build({ cs }) {
      const brokenAte = 2.0 - (1.1 / (1.1 * 1.1 + 0.8 * 0.8)) * (cs + 1.1 * 2.0);
      return [
        st(
          `**Bug 1 (the headline failure).** \`estimate_feature_ate\` concatenates post-treatment \`collider\` into the regression controls \`Z\`. At feedback strength \`${cs}\`, collider bias drags the true **+2.00** lift down to **${f(brokenAte, 2)}**!`,
          ['Z = np.column_stack([np.ones(n, dtype=np.float64), A, X, collider])'],
          S => {
            S.box('nA', 70, 100, 120, 46, { t: 'Feature A', fs: 13, b: 1, f: mix(1, 35) });
            S.box('nY', 310, 100, 120, 46, { t: 'Outcome Y', fs: 13, b: 1, f: mix(3, 35) });
            S.box('nC', 175, 224, 150, 48, { t: 'Collider C (in Z!)', fs: 13, b: 1, f: mix(8, 48), s: BAD });
            S.line('l1', 194, 123, 306, 123, { c: GOOD, w: 3, arr: 1 });
            S.line('l2', 145, 148, 225, 222, { c: BAD, w: 2.5, arr: 1 });
            S.line('l3', 355, 148, 275, 222, { c: BAD, w: 2.5, arr: 1 });
            S.bars('ba', 485, 225, [2.0, brokenAte], {
              w: 74, g: 34, h: 115, max: 2.5,
              l: ['True lift', 'Broken code'], ly: brokenAte < 0 ? 68 : 16,
              t: v => f(v, 2),
              f: (_, k) => k ? 'var(--s8)' : 'var(--s3)',
              title: `Feature ATE (strength ${cs})`, ty: 54,
            });
          },
          true,
          {
            q: {
              prompt: 'Why did the broken feature ATE drift further negative as you increased the collider feedback knob?',
              options: [
                'Stronger `A → C` coupling strengthens the spurious negative path opened by conditioning on `C`',
                'Because `lstsq` loses numerical precision when adding one column',
              ],
              answer: 0,
              why: 'Conditioning on `C = s·A + 1.1·Y + noise` subtracts roughly `0.595·(s + 2.2)` from the estimated slope on `A`.',
            },
          }
        ),
        st(
          `**Fix 1:** control **only** for pre-treatment confounders \`X\`, never post-treatment descendants. Now changing the collider knob has zero effect and the estimate snaps straight back to **+2.00**.`,
          ['Z = np.column_stack([np.ones(n, dtype=np.float64), A, X])'],
          S => {
            S.bars('ba', 180, 285, [2.0, 2.01], {
              w: 120, g: 90, h: 175, max: 2.5,
              l: ['True feature lift', 'Fixed pipeline'],
              t: v => '+' + f(v, 2),
              f: () => 'var(--s3)',
              title: 'Collider removed from regression controls', ty: 60,
            });
          }
        ),
        st(
          `**Bug 2.** \`median_survival_estimate\` takes \`np.median(times[events == 1])\`—silently deleting every still-active right-censored customer! Treated retention collapses from **15.8** down to **6.9**.`,
          ['return float(np.median(times[events == 1]))'],
          S => {
            S.bars('rt', 180, 290, [15.75, 6.9], {
              w: 120, g: 90, h: 185, max: 18,
              l: ['True median', 'Broken (drop censored)'],
              t: v => f(v, 1),
              f: (_, k) => k ? 'var(--s8)' : 'var(--s1)',
              title: 'Treated cohort median retention (55% censored)', ty: 56,
            });
          },
          true
        ),
        st(
          `**Fix 2:** compute the Kaplan–Meier product-limit survival curve \`S(t)\` with all censored users counted in the risk set \`times >= tk\`, returning the first time \`S(t) <= 0.5\`. Retention returns to **~15.7**.`,
          ['n_k = float(np.sum(times >= tk))', 's_cur *= 1.0 - d_k / n_k', 'if s_cur <= 0.5:'],
          S => {
            S.bars('rt', 180, 290, [15.75, 15.6], {
              w: 120, g: 90, h: 185, max: 18,
              l: ['True median', 'Fixed (Kaplan–Meier)'],
              t: v => f(v, 1),
              f: () => 'var(--s3)',
              title: 'Right-censored customers kept in the risk set', ty: 56,
            });
          }
        ),
        st(
          `**Bug 3.** \`weighted_ipw\` uses raw unclipped Horvitz–Thompson \`mean(A * Y / e)\`. Just four rows with propensity \`e = 0.002\` carry weight \`500×\` each and blow the IPW check sky-high!`,
          ['return float(np.mean(A * Y / e) - np.mean((1.0 - A) * Y / (1.0 - e)))'],
          S => {
            S.bars('wt', 100, 290, [2.0, 2.5, 3.3, 500.0], {
              w: 74, g: 24, h: 180, max: 520,
              l: ['e=0.50', 'e=0.40', 'e=0.30', 'e=0.002!'],
              t: v => f(v, 0) + '×',
              f: (_, k) => k === 3 ? 'var(--s8)' : 'var(--s1)',
              title: 'Unclipped IPW weights 1 / e_i', ty: 58,
            });
            S.box('ex', 506, 130, 210, 62, { t: '4 extreme rows explode IPW!', fs: 13.5, b: 1, f: mix(8, 42), s: BAD });
          },
          true
        ),
        st(
          `**Fix 3:** clip propensities to \`[0.05, 0.95]\` (max weight \`20×\`) and normalize each arm by its weight sum (Hájek IPW). Now all three diagnostics agree on a strong positive feature launch.`,
          ['e_c = np.clip(np.asarray(e, dtype=np.float64), 0.05, 0.95)', 'return float(np.sum(w1 * Y) / np.sum(w1) - np.sum(w0 * Y) / np.sum(w0))'],
          S => {
            S.bars('wt', 100, 290, [2.0, 2.5, 3.3, 20.0], {
              w: 74, g: 24, h: 180, max: 25,
              l: ['e=0.50', 'e=0.40', 'e=0.30', 'clipped 0.05'],
              t: v => f(v, 1) + '×',
              f: () => 'var(--s3)',
              title: 'Clipped weights 1 / clip(e_i, 0.05, 0.95)', ty: 58,
            });
            S.box('ok', 506, 130, 210, 62, { t: 'Hajek IPW ≈ +2.00', fs: 14, b: 1, f: mix(3, 38), s: GOOD });
            S.text('ok2', 611, 210, 'clipped & shift-invariant', { a: 'middle', fs: 12.5, c: INK2 });
          }
        ),
      ];
    },
  });
})();
