"""Revision analyses. Usage: python src/extra_analyses.py [kappa|ref|threshold|gamma|boot|shared]"""
import os, sys, itertools, numpy as np, pandas as pd
from scipy.stats import norm
from scipy.special import expit
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import mc_experiment as m
G = m.GAMMA; OUT = str(m.ROOT/'results'/'revision'); os.makedirs(OUT, exist_ok=True)

def design(P):
    t, tr = P['t'], P['tr']; post = (t >= 4).astype(float)
    return np.c_[np.ones_like(t), tr, post, tr*post, P['lx']]

def did(P, p0):
    X = design(P); b, se = m.ols_cl(X, P['Y'], P['st'])
    dC = m.ols_cl(X, P['C'], P['st'])[0][3]; dD = m.ols_cl(X, P['D'], P['st'])[0][3]
    return dict(beta=b[3], se=se[3], dC=dC, dD=dD, p_hat=1+b[3]/(G*dC), p_eff=1-dD/dC,
                bench=-G*(1-p0)*dC)

def kappa_grid():
    rows = []
    for N, p0, kap in [(2500, p, k) for p in (.5,.7,.9) for k in (0,.05,.1,.15,.2,.3,.45)] + \
                      [(N, .7, k) for N in (500,1000,5000) for k in (0,.15,.3)]:
        rng = np.random.default_rng(3000); r = []
        for _ in range(400):
            P = m.gen_panel(rng, N, p0=p0, kappa=kap); d = did(P, p0); d['alert_rate_resp'] = P['eff_p']
            d['cov_bench'] = abs(d['beta']-d['bench']) <= 1.96*d['se']; r.append(d)
        a = pd.DataFrame(r).mean()
        rows.append(dict(N=N, p0=p0, kappa=kap, mean_response=a.alert_rate_resp, p_eff=a.p_eff, p_hat=a.p_hat,
                         displacement_pct=100*(a.beta-a.bench)/abs(a.bench), coverage_bench=a.cov_bench))
    out = pd.DataFrame(rows); out.to_csv(f'{OUT}/kappa_p0_N.csv', index=False); print(out.round(3).to_string(index=False))

def ref():
    rows = []
    for kap in (.15,.30):
        for s in range(20):
            P = m.gen_panel(np.random.default_rng(9000+s), 400000, kappa=kap)
            C, D, lx, t = P['C'], P['D'], P['lx'], P['t']; o = np.ones_like(t); k = t >= 3; st = m.starts_from(P['cl'][k])
            a = m.ols_cl(np.c_[o,C,lx], D, P['st'])[0][1]
            Dw, Cw, Lw = [m.within(v, P['st'], P['Tc']) for v in (D,C,lx)]
            afe = m.ols_cl(np.c_[Cw,Lw], Dw, P['st'])[0][0]
            I = (C/t)[k]; iv = m.tsls_cl(D[k], np.c_[o[k],I,lx[k]], np.c_[o[k],P['z'][k],lx[k]], st)[0][1]
            d = did(P, .7)
            rows.append(dict(kappa=kap, seed=9000+s, DiD=-G*d['dD'], path_a=a, ind_pooled=-G*a, ind_fe=-G*afe, iv=-G*iv, p_eff=d['p_eff']))
    r = pd.DataFrame(rows); r.to_csv(f'{OUT}/reference_panels.csv', index=False)
    g = r.drop(columns='seed').groupby('kappa'); mean, se = g.mean(), g.sem()
    print(mean.T.round(6)); print('MC SE'); print(se.T.round(7))
    # Table 3 against 20-panel targets, original seeds
    rows = []
    names = {'DiD':'DiD','Path a (pooled)':'path_a','Indirect a*b (pooled)':'ind_pooled','Indirect a*b (FE)':'ind_fe','IV 2SLS':'iv'}
    for si, kap in ((5,.15),(6,.30)):
        rng = np.random.default_rng(2026+si); res = []
        for _ in range(400):
            e = m.run_estimators(m.gen_panel(rng, 2500, kappa=kap), .7)
            res.append([(e[n][0], e[n][1]) for n in names])
        res = np.array(res)
        for j, (n, key) in enumerate(names.items()):
            b, s_ = res[:,j,0], res[:,j,1]; tg = mean.loc[kap, key]
            rows.append(dict(kappa=kap, estimator=n, target=tg, target_mcse=se.loc[kap,key], mean_est=b.mean(),
                             rel_bias_pct=100*(b.mean()-tg)/abs(tg), coverage=(abs(b-tg) <= 1.96*s_).mean()))
    t3 = pd.DataFrame(rows); t3.to_csv(f'{OUT}/table3_revised.csv', index=False); print(t3.round(5).to_string(index=False))

def threshold():
    base = dict(lam_p=.7, ratio=5., prev=7841/128945, sep=1.0, cr=0.0)
    levels = dict(lam_p=[.5,.7,.9], ratio=[1,2,5,10,20], prev=[.01,.03,7841/128945,.15,.30], sep=[.6,.8,1.0,1.2], cr=[0,.1,.5])
    grid = np.arange(-4, 2.0001, .0005); N = m.N_TOT
    def solve(lam_p, ratio, prev, sep, cr, extra=None):
        Npos, Nneg = N*prev, N*(1-prev); mu1 = m.MU0 + sep*(m.MU1-m.MU0)
        fp = Nneg*norm.sf((grid-m.MU0)/m.S0); tp = Npos*norm.cdf((mu1-grid)/m.S1); V = fp+tp
        lam = -np.log(lam_p)                      # reviewer capacity V_ref is held fixed
        cost = lambda p: fp + cr*V + ratio*(Npos - p*tp)
        cf = cost(np.exp(-lam*V/m.VREF)); c1 = cost(1.0); cc = cost(lam_p); i, j, k = cf.argmin(), c1.argmin(), cc.argmin()
        none = ratio*Npos; off = grid[i] > 1.9      # corner solution: no monitoring is optimal
        d_ = dict(tau_fat=grid[i], tau_p1=grid[j], tau_const=grid[k], alerts=V[i], saving_pct=100*(1-cf[i]/none),
                    saving_p1_pct=100*(1-c1[j]/none), regret_pct=100*(cf[j]/cf[i]-1),
                    edge=bool(i in (0,len(grid)-1)), lr_nonmono=bool(grid[i] > (mu1/m.S1**2-m.MU0/m.S0**2)/(1/m.S1**2-1/m.S0**2)))
        d_['no_monitoring_optimal'] = bool(off)
        if off: d_.update(tau_fat=np.inf, alerts=0.0, saving_pct=0.0, edge=False, lr_nonmono=False)
        for k_ in ('tau_p1','tau_const'):
            if d_[k_] > 1.9: d_[k_] = np.inf
        return d_
    oat = pd.DataFrame([dict(factor=f, value=v, **solve(**{**base, f:v})) for f, vs in levels.items() for v in vs])
    full = pd.DataFrame([dict(zip(levels, c), **solve(**dict(zip(levels, c)))) for c in itertools.product(*levels.values())])
    oat.to_csv(f'{OUT}/threshold_oneway.csv', index=False); full.to_csv(f'{OUT}/threshold_factorial.csv', index=False)
    print(oat.round(3).to_string(index=False)); print('cells', len(full))
    print('no-monitoring optimal', full.no_monitoring_optimal.sum())
    full = full[np.isfinite(full[['tau_fat','tau_p1','tau_const']]).all(axis=1)]; print('interior cells', len(full))
    d = full.tau_fat - full.tau_p1; dc = full.tau_fat - full.tau_const
    print('tau_fat vs p1: higher', (d>1e-9).mean(), 'equal', (abs(d)<=1e-9).mean(), 'lower', (d< -1e-9).mean())
    print('tau_fat vs const: higher', (dc>1e-9).mean(), 'equal', (abs(dc)<=1e-9).mean(), 'lower', (dc< -1e-9).mean())
    print(full[['tau_fat','saving_pct','saving_p1_pct','regret_pct']].quantile([0,.1,.5,.9,1]).round(2))
    print('edge', full.edge.sum(), 'lr_nonmono', full.lr_nonmono.sum(), 'alerts<1', (full.alerts<1).sum(), 'neg saving', (full.saving_pct<0).sum())
    low = full[d < -1e-9]; print('lower cases by factor'); [print(f, low[f].value_counts().to_dict()) for f in levels]

def gamma():
    rows = []; z = np.random.default_rng(1)
    for N, p0, kap in [(N,p,0) for N in (250,500,2500) for p in (.5,.7,.9)] + [(2500,.7,.3)]:
        rng = np.random.default_rng(4000); r = pd.DataFrame([did(m.gen_panel(rng, N, p0=p0, kappa=kap), p0) for _ in range(400)])
        truth = r.p_eff.mean() if kap else p0
        se_p = r.se/(G*r.dC.abs())
        for cv in (0,.05,.10,.20):
            # gamma_hat ~ Normal(G, cv*G): one external calibration per replication
            gh = G*(1+cv*z.standard_normal(len(r))); ph = 1 + r.beta/(gh*r.dC)
            draws = G*(1+cv*z.standard_normal((len(r),4000)))
            draws = np.where(draws > 0, draws, np.nan)
            sim = 1 + (r.beta.values[:,None] + r.se.values[:,None]*z.standard_normal((len(r),4000)))/(draws*(gh/G)[:,None]*r.dC.values[:,None])
            lo, hi = np.nanpercentile(sim, [2.5,97.5], axis=1)
            rows.append(dict(N=N, p0=p0, kappa=kap, gamma_cv=cv, p_hat_mean=ph.mean(), p_hat_sd=ph.std(),
                             coverage_naive=(abs(ph-truth) <= 1.96*(r.se/(gh*r.dC))).mean(),
                             coverage_prop=((lo<=truth)&(truth<=hi)).mean(), width=(hi-lo).mean(), outside_01=((ph<0)|(ph>1)).mean()))
    out = pd.DataFrame(rows); out.to_csv(f'{OUT}/gamma_uncertainty.csv', index=False); print(out.round(3).to_string(index=False))
    mis = pd.DataFrame([dict(gamma_ratio=a, **{f'p={p}': 1-(1-p)/a for p in (.9,.7,.5,.35)}) for a in (.5,.8,.9,1,1.1,1.25,1.5)])
    mis.to_csv(f'{OUT}/gamma_misspecification.csv', index=False); print(mis.round(3).to_string(index=False))

def boot(B=999):
    refm = pd.read_csv(f'{OUT}/reference_panels.csv').groupby('kappa').mean()
    rows = []; only = os.environ.get('SC')
    for si, kw in ((0,{}),(5,dict(kappa=.15)),(6,dict(kappa=.30)),(7,dict(phi_u=-.03))):
        if only and str(si) not in only: continue
        rng = np.random.default_rng(2026+si); brng = np.random.default_rng(77+si); res = []
        for _ in range(400):
            P = m.gen_panel(rng, 2500, **kw); st = P['st']; n = len(st)
            W = brng.multinomial(n, np.full(n,1/n), size=B).astype(float)
            def fit(X, y):
                k = X.shape[1]
                XX = np.add.reduceat((X[:,:,None]*X[:,None,:]).reshape(len(X),-1), st, axis=0)
                Xy = np.add.reduceat(X*y[:,None], st, axis=0)
                return np.linalg.solve((W@XX).reshape(B,k,k), (W@Xy)[...,None])[...,0]
            o = np.ones_like(P['t']); C, D, Y, lx = P['C'], P['D'], P['Y'], P['lx']
            a = fit(np.c_[o,C,lx], D)[:,1]; b = fit(np.c_[o,D,C,lx], Y)[:,1]
            Dw, Cw, Yw, Lw = [m.within(v, st, P['Tc']) for v in (D,C,Y,lx)]
            afe = fit(np.c_[Cw,Lw], Dw)[:,0]; bfe = fit(np.c_[Dw,Cw,Lw], Yw)[:,0]
            X = design(P); beta = fit(X, Y)[:,3]; dC = fit(X, C)[:,3]
            e = m.run_estimators(P, .7); d = did(P, .7)
            boots = {'Indirect a*b (pooled)': a*b, 'Indirect a*b (FE)': afe*bfe, 'p_hat': 1+beta/(G*dC)}
            row = {}
            for name, s in boots.items():
                est, se = (d['p_hat'], d['se']/(G*abs(d['dC']))) if name=='p_hat' else e[name][:2]
                row[name] = (est, se, s.std(), *np.percentile(s,[2.5,97.5]))
            res.append(row)
        kap = kw.get('kappa', 0)
        for name in res[0]:
            v = np.array([r[name] for r in res])
            if name == 'p_hat': tg = refm.loc[kap,'p_eff'] if kap else .7
            else: tg = refm.loc[kap, 'ind_fe' if 'FE' in name else 'ind_pooled'] if kap else -G*.3
            rows.append(dict(scenario=f'S{si}', quantity=name, mean_est=v[:,0].mean(), mc_sd=v[:,0].std(), analytic_se=v[:,1].mean(),
                             boot_se=v[:,2].mean(), cov_analytic=(abs(v[:,0]-tg)<=1.96*v[:,1]).mean(),
                             cov_boot=((v[:,3]<=tg)&(tg<=v[:,4])).mean()))
        print('done', si, flush=True)
    out = pd.DataFrame(rows); out.to_csv(f'{OUT}/bootstrap{"_"+only if only else ""}.csv', index=False); print(out.round(6).to_string(index=False))

# ---- shared reviewer workload: fatigue driven by (1-w)*own + w*reviewer-average cumulative alerts
def gen_shared(rng, arng, N, w, assign='random', per=100, p0=.7, kappa=.3, b0=-.36, b1=.5):
    Tm=7
    Tc = rng.choice([4,5,6,7], size=N, p=[.4,.3,.2,.1]); mm = rng.normal(1.2,.6,N)
    logx = mm[:,None] + .3*rng.standard_normal((N,Tm)); u = rng.normal(0,1,N)
    J = max(N//per,1)
    if assign=='random': rev = arng.permutation(np.arange(N)%J)
    else:                                   # specialised queues: entities grouped by alert propensity
        rev = np.empty(N,int); rev[np.argsort(u)] = np.arange(N)*J//N
    A=np.zeros((N,Tm)); C=np.zeros((N,Tm)); D=np.zeros((N,Tm)); AD=np.zeros((N,Tm)); cC=np.zeros(N); cD=np.zeros(N)
    for t in range(Tm):
        a = (rng.random(N) < expit(b0-b1*(logx[:,max(t-2,0)]-1.2)+u)).astype(float) if t>=1 else np.zeros(N)
        a_obs = a*(t+1<=Tc); cC += a
        if t==0: load=np.zeros(N); Lc=np.zeros(J)
        Lc += np.bincount(rev, a_obs, J)/np.maximum(np.bincount(rev, (t+1<=Tc).astype(float), J),1)
        expo = (1-w)*cC + w*Lc[rev]
        dec = rng.random(N) < p0*np.exp(-kappa*np.maximum(expo-1,0))
        cD += a*(~dec); A[:,t]=a; C[:,t]=cC; D[:,t]=cD; AD[:,t]=a*dec
    tt=np.arange(1,Tm+1)[None,:]; tr=C[:,2]==2
    eta=rng.normal(0,.02,N); Y=.85-.01*(logx-1.2)+eta[:,None]-G*D+rng.normal(0,.02,(N,Tm))
    mask=tt<=Tc[:,None]; fl=lambda M:M[mask]
    P=dict(t=fl(np.broadcast_to(tt,(N,Tm))).astype(float), tr=fl(np.broadcast_to(tr[:,None],(N,Tm))).astype(float),
           C=fl(C), D=fl(D), Y=fl(Y), lx=fl(logx)-1.2, cl=np.repeat(np.arange(N),Tc), resp=fl(AD).sum()/fl(A).sum(),
           rev=np.repeat(rev,Tc))
    P['st']=m.starts_from(P['cl']); return P

def shared():
    # check: w=0 reproduces the released DGP
    a = gen_shared(np.random.default_rng(5), np.random.default_rng(6), 2500, 0.0); b = m.gen_panel(np.random.default_rng(5), 2500, kappa=.3)
    assert np.allclose(a['Y'], b['Y']) and np.allclose(a['D'], b['D'])
    rows=[]
    for assign, w, kap in itertools.product(('random','specialised'), (0,.5,1.0), (.15,.30)):
        ref_ = [did(gen_shared(np.random.default_rng(800+s), np.random.default_rng(900+s), 400000, w, assign, kappa=kap), .7) for s in range(3)]
        target = -G*np.mean([r['dD'] for r in ref_])
        rng=np.random.default_rng(5000); arng=np.random.default_rng(5001); res=[]
        for _ in range(400):
            P=gen_shared(rng,arng,2500,w,assign,kappa=kap); d=did(P,.7)
            # reviewer-clustered SE (25 reviewers)
            o=np.argsort(P['rev'],kind='stable'); X=design(P)
            _, se_r = m.ols_cl(X[o], P['Y'][o], m.starts_from(P['rev'][o]))
            d.update(resp=P['resp'], cov_entity=abs(d['beta']-target)<=1.96*d['se'], cov_rev=abs(d['beta']-target)<=2.064*se_r[3],
                     cov_bench=abs(d['beta']-d['bench'])<=1.96*d['se']); res.append(d)
        r=pd.DataFrame(res).mean()
        rows.append(dict(assign=assign,w=w,kappa=kap,mean_response=r.resp,p_eff=r.p_eff,p_hat=r.p_hat,
                         displacement_pct=100*(r.beta-r.bench)/abs(r.bench), cov_bench=r.cov_bench,
                         cov_adj_entity=r.cov_entity, cov_adj_reviewer=r.cov_rev))
    out=pd.DataFrame(rows); out.to_csv(f'{OUT}/shared_workload.csv',index=False); print(out.round(3).to_string(index=False))

if __name__ == '__main__':
    for n in sys.argv[1:]: dict(kappa=kappa_grid, ref=ref, threshold=threshold, gamma=gamma, boot=boot, shared=shared)[n]()
