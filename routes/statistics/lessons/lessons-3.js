/* Act 3: Hypothesis Testing & Online Experimentation. */
(() => {
const { X, st, f, rng, sum, range, mix } = Explain;
const INK2 = 'var(--ink2)', GOOD = 'var(--good)', BAD = 'var(--bad)', TODO = 'var(--todo)';
const S1 = 'var(--s1)', S2 = 'var(--s2)', S3 = 'var(--s3)', S4 = 'var(--s4)';

/* ---- local pure-JS statistical helpers ---- */
const erf = x => {
  const s = x < 0 ? -1 : 1, a = Math.abs(x), t = 1 / (1 + 0.3275911 * a);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) * Math.exp(-a * a);
  return s * y;
};
const normPdf = (x, mu = 0, s = 1) => Math.exp(-0.5 * ((x - mu) / s) ** 2) / (Math.sqrt(2 * Math.PI) * s);
const normCdf = (x, mu = 0, s = 1) => 0.5 * (1 + erf((x - mu) / (s * Math.SQRT2)));
const normSf = (x, mu = 0, s = 1) => 1 - normCdf(x, mu, s);
const normPpf = p => {
  if (p <= 0) return -8.5;
  if (p >= 1) return 8.5;
  const s = p < 0.5 ? -1 : 1, q = p < 0.5 ? p : 1 - p;
  let lo = 0, hi = 9;
  for (let i = 0; i < 45; i++) { const m = 0.5 * (lo + hi); if (normSf(m) > q) lo = m; else hi = m; }
  return s * 0.5 * (lo + hi);
};
const chi2Sf1 = x => x <= 0 ? 1 : 2 * normSf(Math.sqrt(x));
const randn = r => {
  const u1 = Math.max(1e-12, r()), u2 = r();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
};
const ptsOf = (m, fn, a, b, k = 80) => range(k + 1).map(i => { const x = a + (b - a) * i / k; return m(x, fn(x)); });

/* ---------- st_c1_tests ---------- */
X('st_c1_tests', {
  idea: 'A p-value only measures surprise under the null. Without enough power, the few results that clear p < 0.05 systematically exaggerate the truth (Type M) or flip its sign (Type S).',
  params: [
    { id: 'd', label: "True effect (Cohen's d)", kind: 'toggle', options: [0.15, 0.25, 0.5], default: 0.25 },
    { id: 'n', label: 'Users per arm (n)', kind: 'toggle', options: [20, 80, 250], default: 20 },
  ],
  build({ d, n }) {
    const se = Math.sqrt(2 / n);
    const crit = 1.96 * se;
    const pwr = normSf((crit - d) / se) + normCdf((-crit - d) / se);
    const nReq = Math.ceil(2 * ((1.96 + 0.8416) / d) ** 2);
    // Exact analytical Type M and Type S under Normal(d, se) conditioned on |est| > crit
    const zR = (crit - d) / se, zL = (-crit - d) / se;
    const pR = normSf(zR), pL = normCdf(zL), pTot = Math.max(1e-12, pR + pL);
    const ePos = pR > 1e-12 ? d + se * normPdf(zR) / pR : crit;
    const eNeg = pL > 1e-12 ? -(d - se * normPdf(zL) / pL) : crit;
    const typeM = ((pR * ePos + pL * eNeg) / pTot) / d;
    const typeS = 100 * pL / pTot;

    // Small concrete example for permutation & ranks
    const r = rng(17);
    const aRaw = [0.2, 0.5, 0.8, 1.1, 1.4, 1.9];
    const bRaw = [-0.4, -0.1, 0.1, 0.3, 0.6, 12.0]; // one big outlier in b
    const permHist = [2, 5, 11, 18, 22, 18, 11, 5, 2];
    const rankVals = [
      { v: -0.4, g: 0, rk: 1 }, { v: -0.1, g: 0, rk: 2 }, { v: 0.1, g: 0, rk: 3 },
      { v: 0.2, g: 1, rk: 4 }, { v: 0.3, g: 0, rk: 5 }, { v: 0.5, g: 1, rk: 6 },
      { v: 0.6, g: 0, rk: 7 }, { v: 0.8, g: 1, rk: 8 }, { v: 1.1, g: 1, rk: 9 },
      { v: 1.4, g: 1, rk: 10 }, { v: 1.9, g: 1, rk: 11 }, { v: 12.0, g: 0, rk: 12 },
    ];
    const nReqSe = Math.sqrt(2 / nReq);
    const zR2 = (1.96 * nReqSe - d) / nReqSe, zL2 = (-1.96 * nReqSe - d) / nReqSe;
    const pR2 = normSf(zR2), pL2 = normCdf(zL2), pT2 = pR2 + pL2;
    const tmReq = ((pR2 * (d + nReqSe * normPdf(zR2) / pR2) + pL2 * Math.abs(d - nReqSe * normPdf(zL2) / Math.max(1e-12, pL2))) / pT2) / d;
    void r; void aRaw; void bRaw;

    const xLo = -1.2, xHi = 1.6, yMax = Math.max(normPdf(0, 0, se), 1.4) * 1.15;

    return [
      st(
        `**Welch t-test.** Two arms of size **n = ${n}** with true gap **d = ${f(d, 2)}** have standard error SE = √(sₐ²/nₐ + s_b²/n_b) = **${f(se, 3)}**. Welch-Satterthwaite degrees of freedom shrink automatically if one arm is noisier.`,
        ['sa2, sb2 = va / na, vb / nb', 't_stat = (ma - mb) / math.sqrt(se2)', 'df = (se2 ** 2) / ((sa2 ** 2) / (na - 1) + (sb2 ** 2) / (nb - 1))'],
        S => {
          const m = S.axes('ax', 72, 58, 620, 240, [xLo, xHi], [0, yMax], { title: `Sampling distribution of mean difference (n = ${n}/arm, SE = ${f(se, 3)})`, xl: 'estimated difference (mean_a − mean_b)' });
          S.curve('null', ptsOf(m, x => normPdf(x, 0, se), xLo, xHi), { c: INK2, w: 2.5, dash: 1 });
          S.curve('alt', ptsOf(m, x => normPdf(x, d, se), xLo, xHi), { c: S1, w: 3.5 });
          const p0 = m(0, 0), pd = m(d, 0);
          S.line('z0', p0[0], 58, p0[0], 298, { c: INK2, dash: 1 });
          S.line('zd', pd[0], 58, pd[0], 298, { c: S1, w: 2 });
          S.text('l0', p0[0] - 8, 76, 'H₀: 0', { a: 'end', fs: 12.5, c: INK2 });
          S.text('ld', pd[0] + 8, 76, `True d = ${f(d, 2)}`, { fs: 12.5, b: 1, c: S1 });
        }
      ),
      st(
        `**Permutation test.** When normality is doubtful, pool both arms and shuffle the group labels **n_perm** times. The Phipson-Smyth correction **(count + 1) / (n_perm + 1)** guarantees a finite Monte Carlo test never returns an impossible p = 0.`,
        ['perm = rng.permutation(pooled)', 'return float((count + 1) / (n_perm + 1))'],
        S => {
          S.text('ht', 60, 44, 'Null distribution from shuffled group labels', { b: 1, fs: 14 });
          S.bars('ph', 80, 275, permHist, { w: 48, g: 10, h: 165, max: 24, val: 0, f: (_, i) => (i === 0 || i === 8) ? S2 : mix(1, 55), l: ['−4', '−3', '−2', '−1', '0', '+1', '+2', '+3', '+4'] });
          S.line('obs', 562, 85, 562, 275, { c: BAD, w: 2.5, dash: 1 });
          S.text('obsl', 572, 102, 'Observed |diff|', { b: 1, fs: 12.5, c: BAD });
          S.text('ps', 80, 326, 'p = (count(|perm_diff| ≥ |obs|) + 1) / (n_perm + 1)  →  strictly ≥ 1/(n_perm + 1)', { mono: 1, fs: 12.5, c: INK2 });
        }
      ),
      st(
        `**Mann-Whitney U.** One extreme outlier (+12.0) ruins the mean and variance of Welch's t-test, but only gets **rank 12** in Mann-Whitney U. Tie correction subtracts Σ(t³ − t) / (N(N−1)) from Var(U).`,
        ['ranks = rankdata(pooled)', 'u_a = r_a - na * (na + 1) / 2.0', 'var_u = (na * nb / 12.0) * ((n_tot + 1.0) - tie_term / (n_tot * (n_tot - 1.0)))'],
        S => {
          S.text('rt', 40, 44, 'Outlier (+12.0) collapses to a single rank (12) — blue = arm A, orange = arm B', { b: 1, fs: 13.5 });
          rankVals.forEach((it, i) => {
            const x = 34 + i * 58;
            S.box('rv' + i, x, 92, 52, 42, { t: f(it.v, 1), mono: 1, fs: 12.5, f: it.v > 5 ? mix(2, 65) : mix(it.g ? 1 : 2, 30), s: it.v > 5 ? BAD : 'var(--line)', sw: it.v > 5 ? 2 : 1 });
            S.line('ar' + i, x + 26, 138, x + 26, 174, { arr: 1, c: INK2 });
            S.box('rk' + i, x, 180, 52, 38, { t: '#' + it.rk, b: 1, fs: 13, f: mix(it.g ? 1 : 2, 45) });
          });
          S.text('ul', 40, 260, 'Arm A ranks sum to Rₐ = 4 + 6 + 8 + 9 + 10 + 11 = 48   →   Uₐ = 48 − 6·7/2 = 27', { mono: 1, fs: 13 });
          S.text('ut', 40, 294, 'With ties, average ranks shrink Var(U), so skipping the tie term makes the test too conservative.', { fs: 13, c: INK2 });
        }
      ),
      st(
        `**Power & sample size.** Significance gates sit at ±1.96·SE = **±${f(crit, 2)}**. At n = ${n}, power is **${f(100 * pwr, 1)}%**. To hit 80% power on d = ${f(d, 2)}, the formula requires **${nReq} users per arm**.`,
        ['z_alpha = norm_ppf(1.0 - alpha / 2.0)', 'n_per_arm = 2.0 * ((z_alpha + z_beta) * sigma / mde) ** 2'],
        S => {
          const m = S.axes('ax', 72, 58, 620, 240, [xLo, xHi], [0, yMax], { title: `Rejection gates ±${f(crit, 2)}  →  Power = ${f(100 * pwr, 1)}%  (80% needs n = ${nReq}/arm)`, xl: 'estimated difference' });
          S.curve('null', ptsOf(m, x => normPdf(x, 0, se), xLo, xHi), { c: INK2, w: 2, dash: 1 });
          S.curve('alt', ptsOf(m, x => normPdf(x, d, se), xLo, xHi), { c: S1, w: 3.5 });
          const cR = m(Math.min(xHi, crit), 0), cL = m(Math.max(xLo, -crit), 0);
          S.line('gR', cR[0], 58, cR[0], 298, { c: BAD, w: 2.5 });
          S.line('gL', cL[0], 58, cL[0], 298, { c: BAD, w: 2.5 });
          S.text('gRl', cR[0] + 6, 86, `+${f(crit, 2)} (p < 0.05)`, { fs: 12, b: 1, c: BAD });
          S.text('gLl', cL[0] - 6, 86, `−${f(crit, 2)}`, { a: 'end', fs: 12, b: 1, c: BAD });
          if (crit < xHi) S.curve('tailR', ptsOf(m, x => normPdf(x, d, se), crit, xHi, 40), { c: GOOD, w: 4 });
        },
        false,
        {
          q: {
            prompt: 'If you cut the Minimum Detectable Effect (`mde`) in half, how does `required_sample_size` change?',
            options: ['It doubles (2×)', 'It quadruples (4×)', 'It stays the same'],
            answer: 1,
            why: 'Standard error shrinks as `1 / sqrt(n)`, so cutting `mde` by 2 requires `2² = 4×` as many users per arm.',
          },
        }
      ),
      st(
        `**Type M & Type S errors.** Conditioning on p < 0.05 discards every estimate inside [−${f(crit, 2)}, +${f(crit, 2)}]. At n = ${n} and d = ${f(d, 2)}, surviving winners average **${f(typeM, 2)}× the true effect** (Type M) and **${f(typeS, 1)}%** point in the wrong direction (Type S).`,
        ['p_value = float(t_two_sided_p(t_stat, df))'],
        S => {
          const m = S.axes('ax', 72, 58, 620, 240, [xLo, xHi], [0, yMax], { title: `Winner's curse: significant hits average ${f(typeM, 2)}× true d (Type S = ${f(typeS, 1)}%)`, xl: 'estimated difference' });
          S.curve('alt', ptsOf(m, x => normPdf(x, d, se), xLo, xHi), { c: INK2, w: 2, o: 0.45 });
          const cR = m(Math.min(xHi, crit), 0), cL = m(Math.max(xLo, -crit), 0), pd = m(d, 0);
          S.line('zd', pd[0], 58, pd[0], 298, { c: S1, w: 2, dash: 1 });
          S.line('gR', cR[0], 58, cR[0], 298, { c: TODO, w: 2.5 });
          S.line('gL', cL[0], 58, cL[0], 298, { c: BAD, w: 2.5 });
          if (crit < xHi) S.curve('winR', ptsOf(m, x => normPdf(x, d, se), crit, xHi, 40), { c: TODO, w: 4.5 });
          if (-crit > xLo) S.curve('winL', ptsOf(m, x => normPdf(x, d, se), xLo, -crit, 30), { c: BAD, w: 4.5 });
          S.text('td', pd[0] + 6, 74, `True d = ${f(d, 2)}`, { fs: 12.5, c: S1 });
          S.text('tm', Math.min(680, cR[0] + 8), 110, `Avg hit: ${f(typeM * d, 2)} (${f(typeM, 1)}×!)`, { fs: 12.5, b: 1, c: TODO });
        }
      ),
      st(
        `**Sizing fixes both.** Compare n = ${n} against the required **n = ${nReq}/arm**. Proper power lifts detection to 80% and shrinks Type M exaggeration from **${f(typeM, 2)}×** down to **${f(tmReq, 2)}×**. Try switching n and d above.`,
        ['return int(math.ceil(n_per_arm))'],
        S => {
          S.bars('bp', 95, 285, [100 * pwr, 80], { w: 80, g: 36, h: 170, max: 100, title: 'Power (%)', l: [`n = ${n}`, `n_req = ${nReq}`], f: (_, i) => i ? GOOD : S2, t: v => f(v, 0) + '%' });
          S.bars('bm', 430, 285, [typeM, tmReq], { w: 80, g: 36, h: 170, max: Math.max(4.5, typeM * 1.15), title: 'Type M exaggeration (×)', l: [`n = ${n}`, `n_req = ${nReq}`], f: (_, i) => i ? S1 : BAD, t: v => f(v, 2) + '×' });
        }
      ),
    ];
  },
});

/* ---------- st_c2_chi2_lrt ---------- */
X('st_c2_chi2_lrt', {
  idea: 'A 2% asymmetric telemetry drop looks harmless in a summary table, yet at high traffic chi-square flags it immediately—and if unflagged, it manufactures a fake conversion lift.',
  params: [
    { id: 'drop', label: 'Asymmetric treatment drop (%)', kind: 'toggle', options: [0, 2, 5], default: 2 },
    { id: 'N', label: 'Total traffic (N)', kind: 'toggle', options: [10000, 50000, 200000], default: 200000 },
  ],
  build({ drop, N }) {
    const d = drop / 100;
    const nc = Math.round(N / 2), nt = Math.round((N / 2) * (1 - d));
    const nObs = nc + nt, exp = nObs / 2;
    const chi2 = ((nc - exp) ** 2 + (nt - exp) ** 2) / exp;
    const gStat = 2 * ((nc > 0 ? nc * Math.log(nc / exp) : 0) + (nt > 0 ? nt * Math.log(nt / exp) : 0));
    const pSrm = chi2Sf1(chi2);
    const isSrm = pSrm < 0.001;
    // 2x2 conversion table under 30% true conversion & drop from non-converters only
    const convC = Math.round(nc * 0.30), nonC = nc - convC;
    const convT = Math.round((N / 2) * 0.30), nonT = Math.max(1, nt - convT);
    const rC = 100 * convC / nc, rT = 100 * convT / nt;
    const relLift = 100 * (rT - rC) / rC;
    const totConv = convC + convT, totNon = nonC + nonT;
    const e11 = nc * totConv / nObs, e12 = nc * totNon / nObs, e21 = nt * totConv / nObs, e22 = nt * totNon / nObs;
    const chi2Conv = (convC - e11) ** 2 / e11 + (nonC - e12) ** 2 / e12 + (convT - e21) ** 2 / e21 + (nonT - e22) ** 2 / e22;
    const pConv = chi2Sf1(chi2Conv);

    const nGrid = [1000, 5000, 10000, 25000, 50000, 100000, 200000];
    const chi2Curve = nGrid.map(nv => {
      const a = nv / 2, b = (nv / 2) * (1 - d), e = (a + b) / 2;
      return ((a - e) ** 2 + (b - e) ** 2) / e;
    });
    const maxC = Math.max(25, chi2Curve[chi2Curve.length - 1] * 1.15);

    return [
      st(
        `**Expected vs Observed.** A 50/50 split expects **${Math.round(exp).toLocaleString()}** users in each arm. With a **${drop}%** treatment logging drop, observed counts are **${nc.toLocaleString()}** vs **${nt.toLocaleString()}** (${f(100 * nc / nObs, 2)}% vs ${f(100 * nt / nObs, 2)}%)—nearly invisible by eye.`,
        ['ratios = ratios / np.sum(ratios)', 'expected = float(np.sum(obs)) * ratios'],
        S => {
          S.bars('cnt', 160, 280, [nc, nt], { w: 120, g: 90, h: 175, max: Math.max(nc, exp) * 1.12, title: `Observed traffic split (N_obs = ${nObs.toLocaleString()})`, l: ['Control', 'Treatment'], f: (_, i) => i ? S2 : S1, t: v => Math.round(v).toLocaleString() });
          const ey = 280 - (exp / (Math.max(nc, exp) * 1.12)) * 175;
          S.line('el', 145, ey, 515, ey, { c: INK2, dash: 1, w: 2 });
          S.text('elt', 525, ey, `Expected 50%: ${Math.round(exp).toLocaleString()}`, { fs: 12.5, c: INK2 });
        }
      ),
      st(
        `**Pearson chi-square.** Square each deviation and divide by expected count: χ² = Σ(O − E)² / E = **${f(chi2, 2)}** (df = 1). Against the α = 0.001 alarm threshold (χ² = 10.83), p = **${pSrm < 1e-4 ? pSrm.toExponential(1) : f(pSrm, 4)}** → ${isSrm ? '**SRM ALARM!**' : 'no alarm yet.'}`,
        ['stat = float(np.sum(((obs - exp) ** 2) / exp))', 'p_value = float(chi2_sf(stat, df))'],
        S => {
          const mx = Math.max(18, chi2 * 1.25);
          S.bars('cs', 150, 285, [chi2, 10.83], { w: 110, g: 95, h: 185, max: mx, title: `Pearson χ² vs α = 0.001 threshold (N = ${N.toLocaleString()})`, l: ['Observed χ²', 'Threshold (α=0.001)'], f: (_, i) => i ? INK2 : (isSrm ? BAD : GOOD), t: v => f(v, 2) });
          S.text('stx', 500, 145, isSrm ? 'SRM DETECTED' : 'Within noise', { b: 1, fs: 15, c: isSrm ? BAD : GOOD });
          S.text('spv', 500, 175, `p = ${pSrm < 1e-4 ? pSrm.toExponential(1) : f(pSrm, 4)}`, { mono: 1, fs: 13.5, c: INK2 });
        }
      ),
      st(
        `**Wilks G-test.** The likelihood-ratio G-test computes 2 · Σ O · log(O / E) = **${f(gStat, 2)}** (skipping O = 0 bins so 0·log 0 never turns into an invalid float). For large counts near expected, G and χ² match to within **${f(Math.abs(chi2 - gStat), 3)}**.`,
        ['mask = obs > 0', 'stat = float(2.0 * np.sum(obs[mask] * np.log(obs[mask] / exp[mask])))'],
        S => {
          const mx = Math.max(14, Math.max(chi2, gStat) * 1.25);
          S.bars('cg', 170, 285, [chi2, gStat], { w: 120, g: 90, h: 180, max: mx, title: 'Pearson χ² vs Wilks likelihood-ratio G', l: ['Pearson χ²', 'Wilks G-test'], f: (_, i) => i ? S3 : S1, t: v => f(v, 3) });
          S.text('diff', 170, 326, `|χ² − G| = ${f(Math.abs(chi2 - gStat), 4)}  — asymptotically identical χ²(df) under H₀`, { fs: 13, c: INK2 });
        }
      ),
      st(
        `**Why scale exposes tiny bugs.** Because expected χ² grows **linearly with N**, a ${drop}% drop stays hidden at N = 10k (χ² = ${f(chi2Curve[2], 2)}) but explodes past the 10.83 alarm line at large N.`,
        ['is_srm = bool(p_value < alpha)'],
        S => {
          const m = S.axes('ax', 80, 58, 600, 235, [0, 200000], [0, maxC], { title: `Expected SRM χ² vs traffic N (${drop}% treatment drop)`, xl: 'total traffic N' });
          S.curve('cc', nGrid.map((nv, i) => m(nv, chi2Curve[i])), { c: S1, w: 3.5 });
          const th = m(0, 10.83), th2 = m(200000, 10.83);
          S.line('th', th[0], th[1], th2[0], th2[1], { c: BAD, dash: 1, w: 2 });
          S.text('thl', th[0] + 10, th[1] - 10, 'α = 0.001 threshold (χ² = 10.83)', { fs: 12, c: BAD });
          const pt = m(N, chi2);
          S.dot('cur', pt[0], pt[1], 7, { f: isSrm ? BAD : GOOD });
          S.text('curl', N >= 100000 ? pt[0] - 12 : pt[0] + 10, Math.max(76, pt[1] - 12), `N = ${N / 1000}k: χ² = ${f(chi2, 1)}`, { a: N >= 100000 ? 'end' : 'start', b: 1, fs: 12.5 });
        }
      ),
      st(
        `**The fake conversion lift.** Suppose both arms have the exact same **30.0%** true conversion rate, and the ${drop}% dropped users are non-converting bouncers. Treatment's denominator shrinks, inflating observed conversion to **${f(rT, 2)}%** (${relLift >= 0 ? '+' : ''}${f(relLift, 2)}% relative, χ² p = **${pConv < 1e-4 ? pConv.toExponential(1) : f(pConv, 4)}**)!`,
        ['exp = (row_sums @ col_sums) / total', 'df = int((obs.shape[0] - 1) * (obs.shape[1] - 1))'],
        S => {
          S.mat('tb', 110, 100, [[convC, nonC], [convT, nonT]], { cw: 120, ch: 56, g: 8, rl: ['Control', 'Treatment'], cl: ['Converted', 'Non-converted'], t: v => Math.round(v).toLocaleString(), f: (_, i, j) => j === 0 ? mix(i ? 2 : 1, 45) : 'var(--surface2)', title: '2×2 contingency table (zero true lift!)' });
          S.text('rc', 415, 128, `Control: ${f(rC, 2)}%`, { b: 1, fs: 14, c: S1 });
          S.text('rt', 415, 192, `Treatment: ${f(rT, 2)}%  (${relLift >= 0 ? '+' : ''}${f(relLift, 2)}% fake!)`, { b: 1, fs: 14, c: drop > 0 ? BAD : GOOD });
          S.text('rp', 415, 252, `chi2_independence p = ${pConv < 1e-4 ? pConv.toExponential(1) : f(pConv, 4)}`, { mono: 1, fs: 13, c: pConv < 0.05 ? BAD : INK2 });
        },
        false,
        {
          q: {
            prompt: 'Why does a 2% telemetry drop on Treatment create a fake positive conversion lift?',
            options: [
              'Dropped sessions are disproportionately slow/bouncing non-converters, shrinking Treatment’s denominator',
              'Chi-square tests are biased whenever sample sizes exceed 100,000',
            ],
            answer: 0,
            why: 'Losing non-converting sessions leaves the numerator unchanged while shrinking the denominator, mechanically inflating Treatment’s rate.',
          },
        }
      ),
      st(
        `**Stop-the-line guardrail.** Always run \`check_srm(counts, target_ratios, alpha=0.001)\` before inspecting any metric. ${isSrm ? 'Here SRM fires immediately—blocking a bogus launch.' : 'Set drop to 2% and N to 200,000 to watch the SRM guardrail catch the corrupted run.'}`,
        ['return is_srm, float(p_value), float(stat)'],
        S => {
          S.box('b1', 60, 105, 290, 140, { f: isSrm ? mix(8, 35) : mix(3, 30), s: isSrm ? BAD : GOOD, sw: 2, t: '' });
          S.text('b1t', 205, 145, '1. check_srm (α = 0.001)', { a: 'middle', b: 1, fs: 14 });
          S.text('b1v', 205, 185, isSrm ? `STOP — SRM (χ² = ${f(chi2, 1)})` : `PASS (χ² = ${f(chi2, 1)})`, { a: 'middle', b: 1, fs: 15, c: isSrm ? BAD : GOOD });
          S.line('ar', 360, 175, 415, 175, { arr: 1, w: 2 });
          S.box('b2', 425, 105, 275, 140, { f: pConv < 0.05 ? mix(2, 35) : 'var(--surface2)', s: 'var(--line)', sw: 1.5, t: '' });
          S.text('b2t', 562, 145, '2. Conversion test', { a: 'middle', b: 1, fs: 14 });
          S.text('b2v', 562, 185, pConv < 0.05 ? `Fake win! (p = ${pConv < 1e-4 ? pConv.toExponential(1) : f(pConv, 3)})` : `No false win (p = ${f(pConv, 2)})`, { a: 'middle', b: 1, fs: 14, c: pConv < 0.05 ? BAD : INK2 });
        }
      ),
    ];
  },
});

/* ---------- st_c3_multiple ---------- */
X('st_c3_multiple', {
  idea: 'Testing many hypotheses at p < 0.05 almost guarantees false alarms. Bonferroni and Holm cap the chance of any false positive; Benjamini-Hochberg raises the bar dynamically to control the False Discovery Rate.',
  params: [
    { id: 'q', label: 'Target α / q', kind: 'toggle', options: [0.05, 0.1, 0.2], default: 0.05 },
    { id: 'signals', label: 'Real signals (of 12)', kind: 'toggle', options: [0, 4, 8], default: 4 },
  ],
  build({ q, signals }) {
    const M = 12;
    const r = rng(42 + signals * 7);
    const items = range(M).map(i => {
      const sig = i < signals;
      const z = (sig ? 3.1 : 0) + randn(r);
      return { orig: i, sig, p: Math.min(0.99, Math.max(0.0004, 2 * normSf(Math.abs(z)))) };
    });
    // Shuffle original order
    const orig = [...items].sort((a, b) => ((a.orig * 7 + 3) % M) - ((b.orig * 7 + 3) % M));
    const sorted = [...orig].sort((a, b) => a.p - b.p);

    const bonfRej = sorted.map(x => x.p * M <= q);
    const holmRaw = sorted.map((x, i) => x.p * (M - i));
    const holmAdj = [];
    holmRaw.forEach((v, i) => holmAdj.push(Math.min(1, i ? Math.max(holmAdj[i - 1], v) : v)));
    const holmRej = holmAdj.map(v => v <= q);

    const bhRaw = sorted.map((x, i) => x.p * (M / (i + 1)));
    const bhQ = Array(M).fill(1);
    for (let i = M - 1; i >= 0; i--) bhQ[i] = Math.min(1, i === M - 1 ? bhRaw[i] : Math.min(bhQ[i + 1], bhRaw[i]));
    const bhRej = bhQ.map(v => v <= q);
    const uncRej = sorted.map(x => x.p <= q);
    let kStar = -1;
    for (let i = 0; i < M; i++) if (bhRej[i]) kStar = i;

    const countTP = mask => sorted.filter((x, i) => mask[i] && x.sig).length;
    const countFP = mask => sorted.filter((x, i) => mask[i] && !x.sig).length;

    return [
      st(
        `**The multiple-testing trap.** Even when every hypothesis is pure noise, the probability of at least one false positive at α = 0.05 is **1 − 0.95^M**: 64% at M = 20 and **99.4%** at M = 100.`,
        ['adj = np.minimum(1.0, p * m)'],
        S => {
          const m = S.axes('ax', 80, 58, 600, 240, [1, 100], [0, 100], { title: 'Probability of ≥ 1 false discovery under all nulls (α = 0.05)', xl: 'number of tests (M)', yt: [[5, '5%'], [50, '50%'], [100, '100%']] });
          S.curve('fw', range(100).map(i => m(i + 1, 100 * (1 - 0.95 ** (i + 1)))), { c: BAD, w: 3.5 });
          const p20 = m(20, 100 * (1 - 0.95 ** 20));
          S.dot('d20', p20[0], p20[1], 6, { f: BAD });
          S.text('l20', p20[0] + 10, p20[1] + 4, 'M = 20 → 64.2% FWER!', { b: 1, fs: 13, c: BAD });
          const p100 = m(100, 99.4);
          S.dot('d100', p100[0], p100[1], 6, { f: BAD });
        }
      ),
      st(
        `**Twelve unsorted tests.** Here are **M = 12** hypotheses (${signals} real signals in blue, ${M - signals} nulls in gray) in their original order. All three functions must return masks and adjusted values in this exact input order.`,
        [{ after: 'def bonferroni', text: 'reject = adj <= alpha' }],
        S => {
          S.text('ht', 40, 44, 'Input p-values in original index order (blue = true signal, gray = true null)', { b: 1, fs: 13.5 });
          orig.forEach((it, idx) => {
            const x = 28 + idx * 59;
            S.box('p' + it.orig, x, 130, 52, 48, { t: f(it.p, 3), mono: 1, fs: 11.5, f: it.sig ? mix(1, 45) : 'var(--surface2)', s: it.p <= q ? TODO : 'var(--line)', sw: it.p <= q ? 2 : 1 });
            S.text('pi' + it.orig, x + 26, 194, '#' + idx, { a: 'middle', fs: 11.5, c: INK2 });
          });
          S.text('un', 40, 260, `Uncorrected (p ≤ ${q}): rejects ${countTP(uncRej)} true + ${countFP(uncRej)} false`, { b: 1, fs: 13.5, c: countFP(uncRej) ? BAD : GOOD });
        }
      ),
      st(
        `**Bonferroni vs Holm step-down.** Sort p-values ascending. Bonferroni tests every rank against flat α/M = **${f(q / M, 4)}**. Holm scales rank i by **(M − i)** and takes a cumulative max—rejecting ${holmRej.filter(Boolean).length} vs Bonferroni's ${bonfRej.filter(Boolean).length} at the exact same FWER guarantee.`,
        [{ after: 'def holm_bonferroni', text: 'order = np.argsort(p, kind="mergesort")' }, 'raw = p_sorted * (m - np.arange(m, dtype=np.float64))', 'adj_sorted = np.minimum(1.0, np.maximum.accumulate(raw))'],
        S => {
          S.text('ht', 40, 42, 'Sorted p_(i) vs Bonferroni (flat) and Holm step-down thresholds', { b: 1, fs: 13.5 });
          sorted.forEach((it, i) => {
            const x = 28 + i * 59;
            S.box('p' + it.orig, x, 92, 52, 42, { t: f(it.p, 3), mono: 1, fs: 11.5, f: it.sig ? mix(1, 45) : 'var(--surface2)', s: holmRej[i] ? GOOD : 'var(--line)', sw: holmRej[i] ? 2 : 1 });
            S.text('hm' + i, x + 26, 150, `×${M - i}`, { a: 'middle', mono: 1, fs: 11.5, c: INK2 });
            S.box('ha' + i, x, 170, 52, 34, { t: f(holmAdj[i], 3), mono: 1, fs: 11, f: holmRej[i] ? mix(3, 40) : 'var(--surface2)' });
          });
          S.text('hl', 40, 245, `Bonferroni: ${countTP(bonfRej)} true, ${countFP(bonfRej)} false   |   Holm: ${countTP(holmRej)} true, ${countFP(holmRej)} false`, { b: 1, fs: 13.5 });
        }
      ),
      st(
        `**Benjamini-Hochberg geometry.** Plot sorted p_(i) against the rising line **(i / M) · q**. Find the **largest** rank k* on or below the line (${kStar >= 0 ? `k* = ${kStar + 1}` : 'none'}), and reject every rank 1..k*.`,
        ['ranks = np.arange(1, m + 1, dtype=np.float64)', 'raw = p_sorted * (m / ranks)'],
        S => {
          const yHi = Math.max(q * 1.4, 0.22);
          const m = S.axes('ax', 78, 56, 610, 240, [0.5, M + 0.5], [0, yHi], { title: `Sorted p-values vs BH line (i/${M})·${q} and Bonferroni ${f(q / M, 4)}`, xl: 'sorted rank i' });
          S.curve('bhl', [m(1, q / M), m(M, q)], { c: S3, w: 3 });
          S.curve('bnl', [m(1, q / M), m(M, q / M)], { c: INK2, w: 2, dash: 1 });
          sorted.forEach((it, i) => {
            const pt = m(i + 1, Math.min(yHi, it.p));
            S.dot('bd' + it.orig, pt[0], pt[1], 6, { f: bhRej[i] ? (it.sig ? S1 : BAD) : INK2 });
          });
          S.text('lbh', 520, 92, 'BH line (i/M)·q', { b: 1, fs: 12.5, c: S3 });
          S.text('lbn', 520, 275, `Bonferroni ${f(q / M, 4)}`, { fs: 12, c: INK2 });
        },
        false,
        {
          q: {
            prompt: 'In Benjamini-Hochberg, if `p_(1)` sits slightly ABOVE `(1/M)·q` but `p_(2)` sits BELOW `(2/M)·q`, what happens to hypothesis 1?',
            options: ['Hypothesis 1 is NOT rejected', 'Both hypothesis 1 and hypothesis 2 ARE rejected'],
            answer: 1,
            why: 'BH is a step-up procedure: find the largest `k*` with `p_(k*) <= (k*/M)·q`, then reject every rank `1..k*`—which right-to-left cumulative min implements automatically.',
          },
        }
      ),
      st(
        `**Right-to-left cumulative min.** Multiplying p_(i) by M / i can dip downward at a later rank. Taking \`np.minimum.accumulate(raw[::-1])[::-1]\` pulls earlier q-values down to match the best later threshold.`,
        ['q_sorted = np.minimum(1.0, np.minimum.accumulate(raw[::-1])[::-1])'],
        S => {
          S.text('ht', 40, 42, 'Raw m/i · p_(i)  →  BH q-values after right-to-left cumulative min', { b: 1, fs: 13.5 });
          sorted.forEach((it, i) => {
            const x = 28 + i * 59;
            S.box('br' + i, x, 86, 52, 36, { t: f(Math.min(1, bhRaw[i]), 3), mono: 1, fs: 11, f: 'var(--surface2)' });
            S.line('ba' + i, x + 26, 126, x + 26, 158, { arr: 1, c: INK2 });
            S.box('bq' + i, x, 164, 52, 38, { t: f(bhQ[i], 3), mono: 1, fs: 11.5, f: bhRej[i] ? mix(1, 45) : 'var(--surface2)', s: bhRej[i] ? S1 : 'var(--line)', sw: bhRej[i] ? 2 : 1 });
            S.text('bi' + i, x + 26, 218, 'i=' + (i + 1), { a: 'middle', fs: 11, c: INK2 });
          });
          S.text('qnote', 40, 272, `BH rejects ${bhRej.filter(Boolean).length} tests: ${countTP(bhRej)} true discoveries, ${countFP(bhRej)} false discoveries.`, { b: 1, fs: 13.5 });
        }
      ),
      st(
        `**Unsort & compare.** Scatter \`qvals[order] = q_sorted\` back into the original order. Compared with Bonferroni, BH trades strict zero-error FWER for sharply higher power while keeping false discoveries rare.`,
        ['qvals[order] = q_sorted', 'reject = qvals <= q'],
        S => {
          const names = ['Raw', 'Bonf.', 'Holm', 'BH'];
          const tps = [countTP(uncRej), countTP(bonfRej), countTP(holmRej), countTP(bhRej)];
          const fps = [countFP(uncRej), countFP(bonfRej), countFP(holmRej), countFP(bhRej)];
          S.bars('tp', 75, 285, tps, { w: 58, g: 18, h: 165, max: Math.max(1, M), title: `True discoveries (of ${signals})`, l: names, f: () => S1, t: v => String(v) });
          S.bars('fp', 425, 285, fps, { w: 58, g: 18, h: 165, max: Math.max(1, M), title: `False discoveries (of ${M - signals})`, l: names, f: () => BAD, t: v => String(v) });
        }
      ),
    ];
  },
});

/* ---------- st_c4_sequential ---------- */
X('st_c4_sequential', {
  idea: 'Peeking at a fixed-horizon p-value turns a 5% test into a ~25% false-positive machine. O’Brien-Fleming spends alpha slowly; mSPRT maintains an always-valid martingale p-value.',
  params: [
    { id: 'looks', label: 'Interim looks (K)', kind: 'toggle', options: [5, 10, 20], default: 20 },
    { id: 'effect', label: 'True regime', kind: 'toggle', options: ['null (A/A)', 'real lift'], default: 'null (A/A)' },
  ],
  build({ looks, effect }) {
    const K = looks, alpha = 0.05, zA = 1.959964, batch = Math.floor(1000 / K), sigma2 = 2.0, tau2 = 0.04;
    const lift = effect === 'real lift' ? 0.22 : 0.0;
    const ts = range(K).map(i => (i + 1) / K);
    const spent = ts.map(t => 2 * normSf(zA / Math.sqrt(t)));
    const obf = ts.map((t, i) => {
      const d = spent[i] - (i ? spent[i - 1] : 0);
      return d > 1e-15 ? -normPpf(d / 2) : zA / Math.sqrt(t);
    });

    // Simulate 6 visible trajectories + 1 spotlight trajectory for mSPRT
    const r = rng(effect === 'real lift' ? 88 : 41);
    const paths = range(6).map(() => {
      let s = 0, bestLog = 0;
      const zs = [], pFix = [], pAv = [], logLams = [];
      for (let k = 0; k < K; k++) {
        s += batch * lift + Math.sqrt(batch * sigma2) * randn(r);
        const n = (k + 1) * batch;
        const meanDiff = s / n, se = Math.sqrt(sigma2 / n);
        const z = meanDiff / se;
        zs.push(z);
        pFix.push(2 * normSf(Math.abs(z)));
        const denom = sigma2 + n * tau2;
        const ll = 0.5 * Math.log(sigma2 / denom) + (tau2 * s * s) / (2 * sigma2 * denom);
        logLams.push(ll);
        if (ll > bestLog) bestLog = ll;
        pAv.push(Math.exp(-bestLog));
      }
      return { zs, pFix, pAv, logLams, hitFixed: zs.some(z => Math.abs(z) >= 1.96), hitObf: zs.some((z, i) => Math.abs(z) >= obf[i]), hitMsprt: pAv[K - 1] <= alpha };
    });
    const spot = paths.find(p => p.hitFixed) || paths[0];
    const zLim = 5.2;

    return [
      st(
        `**A running z-score walk.** Under **${effect}**, each new batch nudges the cumulative z-score. Even with zero real lift, a random walk wanders widely across **${K} looks**.`,
        ['z = diff / se', 'p = float(2.0 * norm_sf(abs(z)))'],
        S => {
          const m = S.axes('ax', 72, 54, 620, 245, [1, K], [-zLim, zLim], { title: `6 cumulative z-score paths across ${K} looks (${effect})`, xl: 'look number', yt: [[-4, '−4'], [-2, '−2'], [0, '0'], [2, '+2'], [4, '+4']] });
          const u1 = m(1, 1.96), u2 = m(K, 1.96), l1 = m(1, -1.96), l2 = m(K, -1.96);
          S.line('u', u1[0], u1[1], u2[0], u2[1], { c: BAD, dash: 1, w: 1.8 });
          S.line('l', l1[0], l1[1], l2[0], l2[1], { c: BAD, dash: 1, w: 1.8 });
          paths.forEach((p, idx) => S.curve('z' + idx, p.zs.map((v, k) => m(k + 1, Math.max(-zLim, Math.min(zLim, v)))), { c: `var(--s${(idx % 6) + 1})`, w: 2.2 }));
        }
      ),
      st(
        `**Why peeking breaks α = 5%.** Here **${paths.filter(p => p.hitFixed).length} of 6** trajectories cross ±1.96 at some look (highlighted red). Stopping on the first crossing turns a 5% test into ~${K === 5 ? 14 : K === 10 ? 19 : 25}% false positives on A/A data.`,
        ['return float(z), p'],
        S => {
          const m = S.axes('ax', 72, 54, 620, 245, [1, K], [-zLim, zLim], { title: `Naive peeking at ±1.96: ${paths.filter(p => p.hitFixed).length}/6 paths cross`, xl: 'look number', yt: [[-4, '−4'], [-2, '−2'], [0, '0'], [2, '+2'], [4, '+4']] });
          const u1 = m(1, 1.96), u2 = m(K, 1.96), l1 = m(1, -1.96), l2 = m(K, -1.96);
          S.line('u', u1[0], u1[1], u2[0], u2[1], { c: BAD, dash: 1, w: 2 });
          S.line('l', l1[0], l1[1], l2[0], l2[1], { c: BAD, dash: 1, w: 2 });
          paths.forEach((p, idx) => S.curve('z' + idx, p.zs.map((v, k) => m(k + 1, Math.max(-zLim, Math.min(zLim, v)))), { c: p.hitFixed ? BAD : INK2, w: p.hitFixed ? 3 : 1.5, o: p.hitFixed ? 1 : 0.45 }));
        }
      ),
      st(
        `**Lan-DeMets alpha spending.** O'Brien-Fleming spends cumulative α via \`2 * norm_sf(1.96 / sqrt(t))\` over information fraction t = k/K. Almost zero budget is spent on early noisy looks; nearly all α is saved for the final half.`,
        ['spent = np.array([2.0 * norm_sf(z_alpha / math.sqrt(ti)) for ti in t], dtype=np.float64)', 'inc = np.diff(np.concatenate([[0.0], spent]))'],
        S => {
          const m = S.axes('ax', 80, 56, 600, 240, [0, 1], [0, 0.055], { title: 'O’Brien-Fleming cumulative α spent vs information fraction t = k/K', xl: 'information fraction t', yt: [[0, '0'], [0.025, '0.025'], [0.05, '0.05']] });
          S.curve('sp', [m(0, 0), ...ts.map((t, i) => m(t, spent[i]))], { c: S1, w: 3.5 });
          ts.forEach((t, i) => { const pt = m(t, spent[i]); S.dot('sd' + i, pt[0], pt[1], 4, { f: S1 }); });
          S.text('sn', 120, 120, `Halfway through (t = 0.5): only ${f(100 * 2 * normSf(zA / Math.SQRT1_2), 2)}% α spent`, { b: 1, fs: 13, c: S1 });
        }
      ),
      st(
        `**O'Brien-Fleming funnel.** Inverting each increment \`-norm_ppf(d / 2)\` builds strict early z-boundaries (**±${f(obf[0], 1)}** at look 1, tightening to **±${f(obf[K - 1], 2)}** at look ${K}). Crossings drop to **${paths.filter(p => p.hitObf).length}/6**.`,
        ['-float(norm_ppf(d / 2.0))'],
        S => {
          const m = S.axes('ax', 72, 54, 620, 245, [1, K], [-zLim, zLim], { title: `O'Brien-Fleming boundaries: ${paths.filter(p => p.hitObf).length}/6 paths cross`, xl: 'look number', yt: [[-4, '−4'], [-2, '−2'], [0, '0'], [2, '+2'], [4, '+4']] });
          S.curve('obU', obf.map((b, k) => m(k + 1, Math.min(zLim, b))), { c: GOOD, w: 3 });
          S.curve('obL', obf.map((b, k) => m(k + 1, Math.max(-zLim, -b))), { c: GOOD, w: 3 });
          paths.forEach((p, idx) => S.curve('z' + idx, p.zs.map((v, k) => m(k + 1, Math.max(-zLim, Math.min(zLim, v)))), { c: p.hitObf ? S3 : INK2, w: p.hitObf ? 3 : 1.5, o: p.hitObf ? 1 : 0.45 }));
        },
        false,
        {
          q: {
            prompt: 'Why is the O’Brien-Fleming boundary so wide at early looks (`t = 1/K`)?',
            options: [
              'To save almost the entire α budget for later looks when variance is small and avoid stopping on early noise',
              'Because sample means are biased at small sample sizes',
            ],
            answer: 0,
            why: 'Spending nearly zero α early prevents early fluctuations from triggering false launches while keeping the final-look boundary sharp.',
          },
        }
      ),
      st(
        `**mSPRT mixture Bayes factor.** mSPRT removes the fixed horizon altogether. At every look, compute \`log_lam\`—the log marginal likelihood ratio over a N(0, τ²) prior—and track its running maximum \`best_log_lam\`.`,
        ['log_lam = 0.5 * np.log(sigma2 / denom) + (tau2 * (sd ** 2)) / (2.0 * sigma2 * denom)', 'running_max = np.maximum.accumulate(np.maximum(0.0, log_lam))'],
        S => {
          const runM = [];
          spot.logLams.forEach((v, i) => runM.push(i ? Math.max(runM[i - 1], Math.max(0, v)) : Math.max(0, v)));
          const hi = Math.max(3.6, Math.max(...runM) * 1.15);
          const m = S.axes('ax', 78, 56, 600, 240, [1, K], [-1.5, hi], { title: 'Spotlight path: log Λ_t vs running max (threshold log(20) = 3.00)', xl: 'look number', yt: [[0, '0'], [3, '3.0']] });
          const th1 = m(1, Math.log(20)), th2 = m(K, Math.log(20));
          S.line('th', th1[0], th1[1], th2[0], th2[1], { c: BAD, dash: 1, w: 2 });
          S.curve('ll', spot.logLams.map((v, k) => m(k + 1, Math.max(-1.5, v))), { c: INK2, w: 2, dash: 1 });
          S.curve('rm', runM.map((v, k) => m(k + 1, v)), { c: S1, w: 3.5 });
          S.text('lth', th1[0] + 8, th1[1] - 10, 'log(1/0.05) = 3.00', { fs: 12, c: BAD });
        }
      ),
      st(
        `**Always-valid p-values.** Invert the running maximum via \`exp(-running_max)\`. Unlike jittery fixed-horizon p-values (dashed), mSPRT p-values (solid) only ever move down—and by Ville's inequality stay valid under **continuous peeking forever**.`,
        ['return np.exp(-running_max)'],
        S => {
          const m = S.axes('ax', 78, 56, 600, 240, [1, K], [0, 1.05], { title: `Fixed-horizon p (dashed) vs always-valid mSPRT p (solid) — ${paths.filter(p => p.hitMsprt).length}/6 hit α=0.05`, xl: 'look number', yt: [[0.05, '0.05'], [0.5, '0.5'], [1, '1.0']] });
          const a1 = m(1, 0.05), a2 = m(K, 0.05);
          S.line('al', a1[0], a1[1], a2[0], a2[1], { c: BAD, dash: 1, w: 2 });
          S.curve('pf', spot.pFix.map((v, k) => m(k + 1, v)), { c: S2, w: 2.2, dash: 1 });
          S.curve('pa', spot.pAv.map((v, k) => m(k + 1, v)), { c: S1, w: 3.5 });
          S.text('lf', 510, 82, 'Fixed-horizon p (peeking)', { fs: 12.5, c: S2 });
          S.text('la', 510, 104, 'mSPRT always-valid p', { b: 1, fs: 12.5, c: S1 });
        }
      ),
    ];
  },
});

/* ---------- st_c5_cuped ---------- */
X('st_c5_cuped', {
  idea: 'Pre-experiment user behavior explains most of the noise in post-experiment outcomes. Subtracting θ·(X − mean(X)) with a single pooled θ removes ρ² of the variance for free.',
  params: [
    { id: 'rho', label: 'Pre-post correlation (ρ)', kind: 'toggle', options: [0.3, 0.75, 0.9], default: 0.75 },
  ],
  build({ rho }) {
    const r = rng(2013);
    const nArm = 24, noiseSd = 2.6, lift = 1.1;
    const beta = rho * (noiseSd / 8) / Math.sqrt(1 - rho * rho);
    const pts = [];
    for (let g = 0; g < 2; g++) {
      for (let i = 0; i < nArm; i++) {
        const x = 50 + 8 * randn(r);
        const y = 20 + beta * (x - 50) + (g ? lift : 0) + noiseSd * randn(r);
        pts.push({ id: g * nArm + i, g, x, y });
      }
    }
    const xm = sum(pts.map(p => p.x)) / pts.length;
    const ym = sum(pts.map(p => p.y)) / pts.length;
    const theta = sum(pts.map(p => (p.y - ym) * (p.x - xm))) / sum(pts.map(p => (p.x - xm) ** 2));
    pts.forEach(p => { p.yAdj = p.y - theta * (p.x - xm); });

    const arm = (g, k) => pts.filter(p => p.g === g).map(p => p[k]);
    const vOf = a => { const mu = sum(a) / a.length; return sum(a.map(v => (v - mu) ** 2)) / (a.length - 1); };
    const mC = sum(arm(0, 'y')) / nArm, mT = sum(arm(1, 'y')) / nArm;
    const mCa = sum(arm(0, 'yAdj')) / nArm, mTa = sum(arm(1, 'yAdj')) / nArm;
    const rawDiff = mT - mC, cupDiff = mTa - mCa;
    const seRaw = Math.sqrt((vOf(arm(0, 'y')) + vOf(arm(1, 'y'))) / nArm);
    const seCup = Math.sqrt((vOf(arm(0, 'yAdj')) + vOf(arm(1, 'yAdj'))) / nArm);
    const vrPct = 100 * (1 - (seCup / seRaw) ** 2);
    const mult = (seRaw / seCup) ** 2;
    const thVr = 100 * rho * rho, thMult = 1 / (1 - rho * rho);

    const xLo = 28, xHi = 72, yLo = 4, yHi = 38;
    const rhoGrid = [0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.85, 0.9];

    return [
      st(
        `**Noisy outcomes, informative history.** Control (blue) and Treatment (orange) users share a strong pre-experiment trend (ρ = **${f(rho, 2)}**). Most of the vertical scatter in Y comes from pre-existing user differences, hiding the treatment lift.`,
        ['y_all = np.concatenate([y_ctrl, y_trt])', 'x_all = np.concatenate([x_ctrl, x_trt])'],
        S => {
          const m = S.axes('sc', 72, 54, 620, 250, [xLo, xHi], [yLo, yHi], { title: `Pre-metric X vs post-metric Y (ρ = ${f(rho, 2)}, raw SE = ${f(seRaw, 2)})`, xl: 'pre-experiment covariate X' });
          pts.forEach(p => {
            const [px, py] = m(Math.max(xLo, Math.min(xHi, p.x)), Math.max(yLo, Math.min(yHi, p.y)));
            S.dot('u' + p.id, px, py, 5, { f: p.g ? S2 : S1 });
          });
        }
      ),
      st(
        `**Pool all users to fit θ.** Ignore treatment labels and fit one shared slope θ = Cov(Y, X) / Var(X) = **${f(theta, 3)}**. Pooling ensures θ does not chase arm-specific noise.`,
        ['xc = x - float(np.mean(x))', 'return float(np.sum(yc * xc) / denom)'],
        S => {
          const m = S.axes('sc', 72, 54, 620, 250, [xLo, xHi], [yLo, yHi], { title: `Pooled slope θ = ${f(theta, 3)} across all users`, xl: 'pre-experiment covariate X' });
          pts.forEach(p => {
            const [px, py] = m(Math.max(xLo, Math.min(xHi, p.x)), Math.max(yLo, Math.min(yHi, p.y)));
            S.dot('u' + p.id, px, py, 5, { f: p.g ? S2 : S1, o: 0.85 });
          });
          const p1 = m(xLo, ym + theta * (xLo - xm)), p2 = m(xHi, ym + theta * (xHi - xm));
          S.line('reg', p1[0], p1[1], p2[0], p2[1], { c: TODO, w: 3 });
          S.text('rl', 485, 82, `ŷ = mean(Y) + ${f(theta, 2)}·(X − mean(X))`, { b: 1, fs: 12.5, c: TODO });
        }
      ),
      st(
        `**Subtract baseline, keep pooled mean.** Move every user vertically to \`Y_cuped = Y − θ · (X − mean(X))\`. Watch the slanted cloud flatten into a tight band—removing **${f(vrPct, 1)}%** of the variance while keeping the pooled mean untouched!`,
        ['return y - float(theta) * (x - float(np.mean(x)))'],
        S => {
          const m = S.axes('sc', 72, 54, 620, 250, [xLo, xHi], [yLo, yHi], { title: `After CUPED adjustment (SE shrinks ${f(seRaw, 2)} → ${f(seCup, 2)})`, xl: 'pre-experiment covariate X' });
          const p1 = m(xLo, ym), p2 = m(xHi, ym);
          S.line('reg', p1[0], p1[1], p2[0], p2[1], { c: INK2, w: 2, dash: 1 });
          pts.forEach(p => {
            const [px, py] = m(Math.max(xLo, Math.min(xHi, p.x)), Math.max(yLo, Math.min(yHi, p.yAdj)));
            S.dot('u' + p.id, px, py, 5, { f: p.g ? S2 : S1 });
          });
        },
        false,
        {
          q: {
            prompt: 'Why must the CUPED covariate `X` be measured strictly BEFORE treatment assignment?',
            options: [
              'If treatment affects `X`, subtracting `θ·X` subtracts away part of the treatment effect (post-treatment bias)',
              'Because pre-experiment data always has mean zero',
            ],
            answer: 0,
            why: 'Unbiasedness requires `E[X_trt] = E[X_ctrl]`, which randomization guarantees only for pre-experiment variables.',
          },
        }
      ),
      st(
        `**Variance shrinks by ρ².** Theory predicts variance reduction = ρ² = **${f(thVr, 1)}%**; this sample drops **${f(vrPct, 1)}%**. Standard error shrinks by √(1 − ρ²), from **${f(seRaw, 2)}** to **${f(seCup, 2)}**.`,
        ['var_red = float(1.0 - (se_cuped ** 2) / (se_raw ** 2)) if se_raw > 0.0 else 0.0'],
        S => {
          S.bars('vb', 120, 285, [seRaw * seRaw, seCup * seCup], { w: 110, g: 60, h: 175, max: seRaw * seRaw * 1.15, title: 'Variance of lift estimate (SE²)', l: ['Raw Welch', 'CUPED'], f: (_, i) => i ? GOOD : S2, t: v => f(v, 2) });
          S.bars('rb', 450, 285, [thVr, vrPct], { w: 95, g: 45, h: 175, max: 100, title: 'Variance reduction (%)', l: ['Theory ρ²', 'Empirical'], f: (_, i) => i ? S1 : INK2, t: v => f(v, 1) + '%' });
        }
      ),
      st(
        `**Free-traffic multiplier.** Cutting variance to (1 − ρ²) is equivalent to multiplying traffic by **1 / (1 − ρ²)** = **${f(thMult, 2)}×** at ρ = ${f(rho, 2)} (empirical **${f(mult, 2)}×**). Switch ρ to 0.9 to see a 5.26× boost!`,
        ['lift, se_cuped, p_cuped = _welch_diff(yt_adj, yc_adj)'],
        S => {
          const m = S.axes('ax', 80, 56, 600, 240, [0, 0.92], [1, 5.8], { title: 'Effective sample-size multiplier 1 / (1 − ρ²)', xl: 'pre-post correlation ρ', yt: [[1, '1×'], [2, '2×'], [3, '3×'], [4, '4×'], [5, '5×']] });
          S.curve('em', rhoGrid.map(rv => m(rv, 1 / (1 - rv * rv))), { c: S1, w: 3.5 });
          const pt = m(rho, thMult);
          S.dot('ed', pt[0], pt[1], 7, { f: GOOD });
          S.text('el', Math.max(120, pt[0] - 115), pt[1] - 16, `ρ = ${f(rho, 2)} → ${f(thMult, 2)}× traffic`, { b: 1, fs: 13, c: GOOD });
        }
      ),
      st(
        `**Raw miss vs CUPED hit.** On the exact same users, raw 95% CI spans **[${f(rawDiff - 1.96 * seRaw, 2)}, ${f(rawDiff + 1.96 * seRaw, 2)}]**; CUPED tightens it to **[${f(cupDiff - 1.96 * seCup, 2)}, ${f(cupDiff + 1.96 * seCup, 2)}]**, catching real wins without waiting for extra traffic.`,
        ['return float(lift), float(se_raw), float(se_cuped), var_red, float(p_raw), float(p_cuped)'],
        S => {
          const lo = -1.5, hi = 3.5;
          const m = S.axes('ci', 80, 74, 600, 200, [lo, hi], [0, 3], { title: '95% confidence interval for treatment lift (same users)', xl: 'estimated lift' });
          const z0 = m(0, 0), z1 = m(0, 3);
          S.line('zero', z0[0], z0[1], z1[0], z1[1], { c: BAD, dash: 1, w: 2 });
          const rL = m(Math.max(lo, rawDiff - 1.96 * seRaw), 2.1), rR = m(Math.min(hi, rawDiff + 1.96 * seRaw), 2.1), rM = m(rawDiff, 2.1);
          S.line('rci', rL[0], rL[1], rR[0], rR[1], { c: S2, w: 5 });
          S.dot('rm', rM[0], rM[1], 6, { f: S2 });
          S.text('rlb', 92, rL[1] - 18, `Raw Welch: ${f(rawDiff, 2)} ± ${f(1.96 * seRaw, 2)}`, { fs: 13, c: S2, b: 1 });
          const cL = m(Math.max(lo, cupDiff - 1.96 * seCup), 1.0), cR = m(Math.min(hi, cupDiff + 1.96 * seCup), 1.0), cM = m(cupDiff, 1.0);
          S.line('cci', cL[0], cL[1], cR[0], cR[1], { c: GOOD, w: 5 });
          S.dot('cm', cM[0], cM[1], 6, { f: GOOD });
          S.text('clb', 92, cL[1] - 18, `CUPED: ${f(cupDiff, 2)} ± ${f(1.96 * seCup, 2)}`, { fs: 13, c: GOOD, b: 1 });
        }
      ),
    ];
  },
});

/* ---------- st_c6_incident ---------- */
X('st_c6_incident', {
  idea: 'An A/B platform shipped >20% of zero-lift A/A tests with zero crashes. Three silent statistical bugs—daily peeking, uncentered arm-specific CUPED, and a flat 10% SRM rule—worked together in the dark.',
  params: [
    { id: 'days', label: 'Daily looks (days)', kind: 'toggle', options: [7, 14, 28], default: 14 },
  ],
  build({ days }) {
    const D = days;
    // Realistic cumulative A/A false-ship rates over 1..D days
    const badFpr = range(D).map(i => 5.0 + 18.5 * Math.log(i + 1) / Math.log(28));
    const goodFpr = range(D).map(i => 0.4 + 1.9 * Math.log(i + 1) / Math.log(28));
    const endBad = badFpr[D - 1], endGood = goodFpr[D - 1];
    const srmN = [200, 2000, 20000];
    const srmChi2 = srmN.map(n => n * 0.05 * 0.05); // 52.5 / 47.5 => (0.025*N)^2/(0.5*N) * 2 = 0.0025 * N

    return [
      st(
        `**The incident.** Zero exceptions, every p-value in [0, 1]—yet over **${D} days** of A/A testing, the platform ships **${f(endBad, 1)}%** of zero-lift experiments as winners (target ≤ 5%).`,
        ['p_val = float(2.0 * norm_sf(abs(diff) / math.sqrt(max(se2, 1e-12))))', 'if not shipped and p_val < alpha:'],
        S => {
          const m = S.axes('ax', 78, 56, 600, 240, [1, D], [0, 32], { title: `A/A false-positive ship rate over ${D} days`, xl: 'day', yt: [[5, '5%'], [15, '15%'], [25, '25%']] });
          const a1 = m(1, 5), a2 = m(D, 5);
          S.line('al', a1[0], a1[1], a2[0], a2[1], { c: INK2, dash: 1, w: 1.8 });
          S.curve('bad', badFpr.map((v, i) => m(i + 1, v)), { c: BAD, w: 3.5 });
          S.curve('ok', goodFpr.map((v, i) => m(i + 1, v)), { c: GOOD, w: 3.5 });
          S.text('lb', 525, 86, `Broken: ${f(endBad, 1)}%`, { b: 1, fs: 13.5, c: BAD });
          S.text('lg', 525, 250, `Healthy: ${f(endGood, 1)}%`, { b: 1, fs: 13.5, c: GOOD });
        },
        true
      ),
      st(
        `**Bug 1: Daily fixed-horizon peeking.** \`run_sequential_decision\` computes a standard fixed-horizon z-test every day and ships the first time \`p < 0.05\`. Increase \`days\` above and watch the false-ship curve climb even higher.`,
        ['if not shipped and p_val < alpha:'],
        S => {
          const m = S.axes('ax', 78, 56, 600, 240, [1, D], [0, 32], { title: 'Bug 1 signature: false ships climb with every extra day of peeking', xl: 'day', yt: [[5, '5%'], [15, '15%'], [25, '25%']] });
          const a1 = m(1, 5), a2 = m(D, 5);
          S.line('al', a1[0], a1[1], a2[0], a2[1], { c: INK2, dash: 1, w: 1.8 });
          S.curve('bad', badFpr.map((v, i) => m(i + 1, v)), { c: BAD, w: 4 });
          const e = m(D, endBad);
          S.dot('de', e[0], e[1], 7, { f: BAD });
          S.text('le', e[0] - 12, e[1] - 16, `${f(endBad, 1)}% shipped!`, { a: 'end', b: 1, fs: 13.5, c: BAD });
        },
        true
      ),
      st(
        `**Fix 1: Always-valid mSPRT.** Replace daily fixed-horizon z-tests with the mSPRT log mixture Bayes factor \`0.5*log(se2/(se2+tau2)) + tau2*diff^2 / (2*se2*(se2+tau2))\` and \`exp(-best_log_lam)\`. False ships drop to **${f(endGood, 1)}%** for any horizon.`,
        ['log_lam = 0.5 * math.log(se2 / (se2 + tau2)) + (tau2 * diff * diff) / (2.0 * se2 * (se2 + tau2))', 'p_val = float(math.exp(-best_log_lam))'],
        S => {
          const m = S.axes('ax', 78, 56, 600, 240, [1, D], [0, 32], { title: 'Fixed with mSPRT: A/A false-ship rate stays safely under 5%', xl: 'day', yt: [[5, '5%'], [15, '15%'], [25, '25%']] });
          const a1 = m(1, 5), a2 = m(D, 5);
          S.line('al', a1[0], a1[1], a2[0], a2[1], { c: INK2, dash: 1, w: 1.8 });
          S.curve('bad', badFpr.map((v, i) => m(i + 1, v)), { c: BAD, w: 2, o: 0.3 });
          S.curve('ok', goodFpr.map((v, i) => m(i + 1, v)), { c: GOOD, w: 4 });
          const e = m(D, endGood);
          S.dot('de', e[0], e[1], 7, { f: GOOD });
          S.text('le', e[0] - 12, e[1] - 16, `${f(endGood, 1)}% (always-valid)`, { a: 'end', b: 1, fs: 13.5, c: GOOD });
        }
      ),
      st(
        `**Bug 2: Unpooled, uncentered CUPED.** Fitting separate \`theta_ctrl\` and \`theta_trt\` without centering \`x\` leaks **−(θ_trt − θ_ctrl) · mean(X)** directly into the lift. At mean(X) = 50, tiny ±0.015 slope jitter adds ±0.75 phantom lift!`,
        ['theta_ctrl = float(np.cov(y_ctrl, x_ctrl, ddof=1)[0, 1] / max(np.var(x_ctrl, ddof=1), 1e-12))', 'yc_adj = y_ctrl - theta_ctrl * x_ctrl', 'yt_adj = y_trt - theta_trt * x_trt'],
        S => {
          S.bars('cp', 135, 285, [0.85, 2.20], { w: 120, g: 110, h: 175, max: 2.5, title: 'Broken CUPED on pure A/A tests (true lift = 0, true SE ≈ 0.19)', l: ['A/A Lift RMSE', 'Max spurious |lift|'], f: () => BAD, t: v => f(v, 2) });
          S.text('cn', 135, 328, 'Bias term: −(θ_trt − θ_ctrl) · 50  →  4.5× wider error than true SE!', { b: 1, fs: 13, c: BAD });
        },
        true
      ),
      st(
        `**Fix 2: One pooled θ & pooled mean(X).** Concatenate both arms, compute one shared \`theta\` and one shared \`x_mean\`, and subtract \`theta * (x - x_mean)\`. Shifting X by +500 now changes lift by exactly **0.000**.`,
        ['x_mean = float(np.mean(x_all))', 'yc_adj = y_ctrl - theta * (x_ctrl - x_mean)', 'yt_adj = y_trt - theta * (x_trt - x_mean)'],
        S => {
          S.bars('cp', 100, 285, [0.85, 0.19], { w: 95, g: 35, h: 175, max: 2.5, title: 'A/A Lift RMSE', l: ['Broken', 'Pooled fix'], f: (_, i) => i ? GOOD : BAD, t: v => f(v, 2) });
          S.bars('cm', 430, 285, [2.20, 0.44], { w: 95, g: 35, h: 175, max: 2.5, title: 'Max spurious |lift|', l: ['Broken', 'Pooled fix'], f: (_, i) => i ? GOOD : BAD, t: v => f(v, 2) });
        },
        false,
        {
          q: {
            prompt: 'Why did shifting the pre-metric `X → X + 500` instantly expose Bug 2 in unit tests?',
            options: [
              'With separate uncentered slopes, shifting `X` by `+500` shifts the estimated lift by `−(θ_trt − θ_ctrl) · 500`',
              'Because NumPy covariance overflows when values exceed 500',
            ],
            answer: 0,
            why: 'A valid CUPED estimator is strictly invariant to adding a constant to `X`; only pooled `θ` and pooled centering guarantee that.',
          },
        }
      ),
      st(
        `**Bug 3: Heuristic 10% SRM rule.** A 52.5% / 47.5% split has \`|n_ctrl − n_trt| / N = 5%\`, which easily passes the \`<= 0.10\` rule—even at **N = 20,000** where the true p-value is **1.5 × 10⁻¹²**!`,
        ['imbalance = abs(float(n_ctrl) - float(n_trt)) / total', 'is_healthy = imbalance <= 0.10'],
        S => {
          S.text('st', 55, 48, 'Broken 10% rule ignores sample size N on a 52.5% / 47.5% split', { b: 1, fs: 14 });
          srmN.forEach((nv, i) => {
            const x = 60 + i * 225;
            S.box('sb' + i, x, 105, 195, 130, { f: i === 2 ? mix(8, 30) : 'var(--surface2)', s: i === 2 ? BAD : 'var(--line)', sw: 2, t: '' });
            S.text('sn' + i, x + 97, 136, `N = ${nv.toLocaleString()}`, { a: 'middle', b: 1, fs: 14 });
            S.text('si' + i, x + 97, 168, 'gap = 5.0% ≤ 10%', { a: 'middle', mono: 1, fs: 12.5, c: INK2 });
            S.text('sv' + i, x + 97, 204, i === 2 ? 'PASSED (MISSED SRM!)' : 'Passed', { a: 'middle', b: 1, fs: 13, c: i === 2 ? BAD : INK2 });
          });
        },
        true
      ),
      st(
        `**Fix 3: Pearson χ² SRM test.** Computing \`chi2_sf(stat, 1) >= alpha\` scales cleanly with N: 52.5%/47.5% is noise at N = 200 (χ² = 0.50, p = 0.48), borderline at N = 2,000 (χ² = 5.0), and an instant alarm at **N = 20,000 (χ² = 50.0, p = 1.5e-12)**.`,
        ['stat = ((float(n_ctrl) - exp) ** 2 + (float(n_trt) - exp) ** 2) / exp', 'p_value = float(chi2_sf(stat, 1))', 'is_healthy = p_value >= alpha'],
        S => {
          S.bars('sx', 120, 285, srmChi2, { w: 120, g: 80, h: 175, max: 56, title: 'Pearson χ² on a 52.5% / 47.5% split (threshold = 10.83 at α = 0.001)', l: ['N = 200', 'N = 2,000', 'N = 20,000'], f: (v) => v >= 10.83 ? BAD : GOOD, t: v => 'χ²=' + f(v, 1) });
          const ty = 285 - (10.83 / 56) * 175;
          S.line('th', 105, ty, 650, ty, { c: BAD, dash: 1, w: 2 });
          S.text('thl', 110, ty - 10, 'SRM alarm threshold χ² = 10.83 (α = 0.001)', { fs: 12, c: BAD });
        }
      ),
    ];
  },
});
})();
