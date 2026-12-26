"""Manuscript quantities not produced by the other scripts. Run after extra_analyses.py.
Usage: python src/manuscript_supplement.py"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc_experiment as m, extra_analyses as e
G = m.GAMMA; OUT = e.OUT

def scenarios():
    """Table A1, p-hat ranges, observed remediation rates, IV ratio and first-stage F (S0-S8)."""
    rows = []
    for si, (name, kw) in enumerate(list(m.SCEN.items())[:9]):
        rng = np.random.default_rng(2026+si); p = kw.get('p0', .7); r = []
        for _ in range(400):
            P = m.gen_panel(rng, 2500, **kw); d = e.did(P, p); res = m.run_estimators(P, p)
            t, C, lx, z = P['t'], P['C'], P['lx'], P['z']; k = t >= 3; st = m.starts_from(P['cl'][k]); o = np.ones(k.sum())
            I = (C/t)[k]; Zn = np.c_[o, z[k], lx[k]]; b, se = m.ols_cl(Zn, I, st)
            # observed-period remediation rate: (alerts - unresolved) / alerts at each entity's last observed period
            last = np.r_[P['st'][1:], len(t)] - 1
            d.update(c_pooled=res["Direct c' (pooled)"][0], F=(b[1]/se[1])**2,
                     iv_ratio=m.tsls_cl(C[k], np.c_[o, I, lx[k]], Zn, st)[0][1],
                     mean_response=1 - P['D'][last].sum()/C[last].sum())
            r.append(d)
        a = pd.DataFrame(r)
        rows.append(dict(scenario=name, beta=a.beta.mean(), target=a.bench.mean(), dC_adj=a.dC.mean(), p_hat=a.p_hat.mean(),
                         p_hat_q025=a.p_hat.quantile(.025), p_hat_q975=a.p_hat.quantile(.975), p_eff=a.p_eff.mean(),
                         mean_response=a.mean_response.mean(), direct_c_pooled=a.c_pooled.mean(),
                         iv_ratio=a.iv_ratio.mean(), F_median=a.F.median(), F_min=a.F.min()))
    out = pd.DataFrame(rows); out.to_csv(f'{OUT}/scenario_supplement.csv', index=False); print(out.round(4).to_string(index=False))
    pop = []
    for s in (11, 12, 13, 14):
        P = m.gen_panel(np.random.default_rng(s), 400000); t, C, lx = P['t'], P['C'], P['lx']; k = t >= 3
        st = m.starts_from(P['cl'][k]); o = np.ones(k.sum())
        pop.append(dict(seed=s, iv_ratio=m.tsls_cl(C[k], np.c_[o, (C/t)[k], lx[k]], np.c_[o, P['z'][k], lx[k]], st)[0][1], t_bar=t[k].mean()))
    pop = pd.DataFrame(pop); pop.to_csv(f'{OUT}/iv_population_ratio.csv', index=False); print(pop.round(4).to_string(index=False))

def panel_length():
    """Table A6: balanced panels of length T."""
    src = open(m.__file__).read(); old = 'p=[0.4, 0.3, 0.2, 0.1]'; assert old in src
    rows = []
    for T in (4, 5, 6, 7):
        ns = {'__file__': m.__file__, '__name__': 'balanced'}
        exec(src.replace(old, 'p=%s' % [int(T == x) for x in (4, 5, 6, 7)]), ns)
        for kap in (0, .15, .3):
            rng = np.random.default_rng(3100); r = []
            for _ in range(400):
                d = e.did(ns['gen_panel'](rng, 2500, kappa=kap), .7); d['cov'] = abs(d['beta']-d['bench']) <= 1.96*d['se']; r.append(d)
            a = pd.DataFrame(r).mean()
            rows.append(dict(T=T, kappa=kap, p_eff=a.p_eff, p_hat=a.p_hat, displacement_pct=100*(a.beta-a.bench)/abs(a.bench), coverage_bench=a['cov']))
    out = pd.DataFrame(rows); out.to_csv(f'{OUT}/panel_length.csv', index=False); print(out.round(3).to_string(index=False))

def threshold_summary():
    """Section 5.6 summary of the 900-configuration grid."""
    f = pd.read_csv(f'{OUT}/threshold_factorial.csv')
    g = f[np.isfinite(f[['tau_fat', 'tau_p1', 'tau_const']]).all(axis=1)]
    s = dict(configurations=len(f), no_monitoring_optimal=int(f.no_monitoring_optimal.sum()),
             share_fat_ge_p1_all=(f.tau_fat >= f.tau_p1 - 1e-9).mean(), interior=len(g),
             share_fat_gt_p1=(g.tau_fat > g.tau_p1 + 1e-9).mean(), share_fat_gt_const=(g.tau_fat > g.tau_const + 1e-9).mean(),
             share_fat_lt_const=(g.tau_fat < g.tau_const - 1e-9).mean())
    for c in ('saving_pct', 'regret_pct'):
        for q in (.1, .5, .9): s[f'{c}_p{int(q*100)}'] = g[c].quantile(q)
    out = pd.Series(s); out.to_csv(f'{OUT}/threshold_summary.csv', header=['value'], index_label='quantity'); print(out.round(3))

def foc_full():
    """Table A2 (all seven response models) and the upper limit of the monotone likelihood-ratio region."""
    rows = []
    for lam in (0.0, 'const', m.LAM_CAL, .7, 1.0, 1.5, 2.0):
        tau = m.GRID[m.cost(m.GRID, lam).argmin()]
        lr = (m.norm.pdf((m.MU1-tau)/m.S1)/m.S1) / (m.norm.pdf((tau-m.MU0)/m.S0)/m.S0)
        rhs = m.NNEG/(5*m.NPOS*.7) if lam == 'const' else m.foc_check(lam)[2]     # cost ratio 5:1
        rows.append(dict(model=lam, tau_opt=tau, LR_at_opt=lr, LR_formula=rhs, rel_diff_pct=100*(lr/rhs-1)))
    out = pd.DataFrame(rows); out.to_csv(f'{OUT}/foc_check_full.csv', index=False); print(out.round(4).to_string(index=False))
    print('likelihood ratio increasing for tau <', round((m.MU1/m.S1**2 - m.MU0/m.S0**2)/(1/m.S1**2 - 1/m.S0**2), 3))

if __name__ == '__main__':
    scenarios(); panel_length(); threshold_summary(); foc_full()
