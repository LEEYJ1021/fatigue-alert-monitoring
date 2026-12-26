"""Black-and-white revision figures. Run after extra_analyses.py. Usage: python src/figures_revised.py"""
import os, sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Patch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import mc_experiment as m
ROOT=m.ROOT; RV=ROOT/'results'/'revision'; OUT=ROOT/'figures'/'revision'; os.makedirs(OUT,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':8.5,'axes.titleweight':'bold','axes.labelsize':8,
 'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.2,'axes.spines.top':False,'axes.spines.right':False,
 'lines.linewidth':1.4,'axes.linewidth':.7,'pdf.fonttype':42,'legend.frameon':False})
W=6.85
def save(fig,name):
    for ext in ('png','pdf'): fig.savefig(OUT/f'{name}.{ext}',dpi=600,bbox_inches='tight',pad_inches=.02)
    plt.close(fig)

# ---------- Fig 1: model structure
def fig1():
    fig,ax=plt.subplots(figsize=(W,4.0)); ax.set_xlim(0,100); ax.set_ylim(5,63); ax.axis('off'); fig.subplots_adjust(0,0,1,1)
    def box(x,y,w,h,t,ls='-',fc='white'):
        ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0,rounding_size=1',fc=fc,ec='black',lw=1,ls=ls))
        ax.text(x,y,t,ha='center',va='center',fontsize=7.6,linespacing=1.25)
    def arr(a,b,t=None,at=None,ls='-',rad=0):
        ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',color='black',lw=1,ls=ls,shrinkA=0,shrinkB=0,connectionstyle=f'arc3,rad={rad}'))
        if t: ax.text(*at,t,ha='center',va='center',fontsize=7)
    ax.text(0,61.5,'(a) Causal panel model (Eqs. 1–5)',fontweight='bold',fontsize=8.5,va='center')
    y=47
    box(9,y,16,8,'Lagged\ncomplexity\n$x_{i,t-2}$'); box(32,y,16,8,'Cumulative\nalerts $C_{it}$')
    box(60,y,17,8,'Unresolved\ndrift $D_{it}$'); box(89,y,18,8,'Coding\nperformance $Y_{it}$')
    arr((17,y),(24,y),'alert',(20.5,y+1.8)); arr((40,y),(51.5,y),'path $a$',(45.8,y+1.8)); arr((68.5,y),(80,y),'path $b$: $-\\gamma$',(74.2,y+1.8))
    box(46,57,23,6,'Response probability\n$p_{it}$ (Eq. 3)')
    arr((32,51),(34.5,57),'fatigue κ',(27.5,55.5)); arr((57.5,57),(60,51),'remediation',(66,55.3))
    box(9,34,16,6,'Latent\npropensity $u_i$','--'); arr((14,37),(27,43),ls='--')
    box(89,34,20,7,'Departures:\npre-trend δ (S3–S4)\n$u_i$ (S7), $m_i$ (S8)','--'); arr((89,37.5),(89,43),ls='--')
    ax.text(48,39.5,'DiD: treated × post contrast in $Y$\nMediation: $a \\times b$ through $D$\nIV: intensity $C_{it}/t \\rightarrow Y$, instrument $x_{i,t-2}$',ha='center',va='top',fontsize=7.4,
            linespacing=1.6,bbox=dict(boxstyle='square,pad=.5',fc='0.93',ec='none'))
    ax.plot([0,100],[27.5,27.5],color='black',lw=.6)
    ax.text(0,24.5,'(b) Threshold model (Eq. 7): analysed separately, no mapping between κ and λ',fontweight='bold',fontsize=8.5,va='center')
    box(8,16,14,8,'Alert\nthreshold τ'); box(31,16,18,8,'Alert volume\n$V(τ)$\n(true + false)'); box(57,16,20,8,'Response\nprobability\n$p(V)=e^{-λV/V_{ref}}$'); box(87,16,22,8,'Expected cost\nfalse alerts +\nunremediated cases',fc='0.93')
    arr((15,16),(22,16)); arr((40,16),(47,16),'fatigue λ',(43.5,18)); arr((67,16),(76,16),'remediated\ntrue alerts',(71.5,19.3))
    ax.plot([31,31,87],[12,8,8],color='black',lw=1); arr((87,8),(87,12)); ax.text(59,6.2,'false-alert cost',ha='center',fontsize=7)
    save(fig,'Fig1_model_structure')

# ---------- revised coverage table
def coverage():
    G=m.GAMMA; base=pd.read_csv(ROOT/'results'/'mc_estimator_performance.csv'); rows={}
    for si,(name,kw) in enumerate(m.SCEN.items()):
        rng=np.random.default_rng(2026+si); p=kw.get('p0',.7); acc={k:[] for k in ('DiD','IV 2SLS','IV naive OLS')}
        for _ in range(400):
            P=m.gen_panel(rng,2500,**kw); res=m.run_estimators(P,p)
            t,tr,C,lx=P['t'],P['tr'],P['C'],P['lx']; o=np.ones_like(t); post=(t>=4)*1.0; k=t>=3; st=m.starts_from(P['cl'][k])
            Xn=np.c_[o[k],(C/t)[k],lx[k]]
            co={'DiD':m.ols_cl(np.c_[o,tr,post,tr*post,lx],C,P['st'])[0][3],
                'IV 2SLS':m.tsls_cl(C[k],Xn,np.c_[o[k],P['z'][k],lx[k]],st)[0][1],'IV naive OLS':m.ols_cl(Xn,C[k],st)[0][1]}
            for e in acc:
                b,se,_=res[e]; tg=-G*(1-p)*co[e]; acc[e].append((abs(b-tg)<=1.96*se,(b-tg)/abs(tg)*100))
        for e,v in acc.items(): a=np.array(v,float).mean(0); rows[(name,e)]=(a[0],a[1])
    for _,r in base.iterrows():
        rows.setdefault((r.scenario,r.estimator),(r.coverage,r.rel_bias_pct))
    out=pd.DataFrame([(s,e,*rows[(s,e)]) for s in m.SCEN for e in ORDER],columns=['scenario','estimator','coverage','rel_bias_pct'])
    out.to_csv(RV/'fig2_data.csv',index=False); return out
ORDER=['DiD','Path a (pooled)','Indirect a*b (pooled)','Indirect a*b (FE)',"Direct c' (pooled)","Direct c' (FE)",'IV 2SLS','IV naive OLS']

def fig2():
    d=coverage(); S=list(m.SCEN)[:9]
    labs=['S0\nbaseline','S1\np=.50','S2\np=.90','S3\nδ=−.002','S4\nδ=−.005','S5\nκ=.15','S6\nκ=.30','S7\n$φ_u$=−.03','S8\n$κ_m$=−.02']
    names=['DiD','Path $a$','$a×b$ (pooled)','$a×b$ (FE)',"$c′$ (pooled)","$c′$ (FE)",'IV 2SLS','IV OLS']
    fig,ax=plt.subplots(figsize=(W,3.9)); ax.set_xlim(0,9); ax.set_ylim(8,0)
    def shade(c): c*=100; return ('white' if 93<=c<=97 else '0.82') if c>=90 else ('0.58' if c>=50 else '0.18')
    for i,s in enumerate(S):
        for j,e in enumerate(ORDER):
            r=d[(d.scenario==s)&(d.estimator==e)].iloc[0]; fc=shade(r.coverage); col='white' if fc=='0.18' else 'black'
            ax.add_patch(Rectangle((i,j),1,1,fc=fc,ec='0.45',lw=.5))
            rel=r.rel_bias_pct; has=not np.isnan(rel)
            ax.text(i+.5,j+(.36 if has else .5),f'{100*r.coverage:.0f}',ha='center',va='center',color=col,fontsize=10,fontweight='bold')
            if has:
                v=int(round(rel)); txt='0' if v==0 else f'{v:+d}'.replace('-','−')
                ax.text(i+.5,j+.75,('Δ' if s.startswith(('S5','S6')) else '')+txt+'%',ha='center',va='center',color=col,fontsize=7)
    for x in (3,5,7,8): ax.axvline(x,color='black',lw=1.8)
    ax.set_xticks(np.arange(9)+.5,labs); ax.xaxis.tick_top(); ax.set_yticks(np.arange(8)+.5,names); ax.tick_params(length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    for x,t in [(1.5,'Valid design'),(4,'Pre-trend'),(6,'Fatigue'),(7.5,'Confound.'),(8.5,'Invalid IV')]:
        ax.text(x,-1.02,t,ha='center',va='center',fontweight='bold',fontsize=7.5)
    ax.legend(handles=[Patch(fc=c,ec='black',lw=.6,label=l) for c,l in [('white','93–97%'),('0.82','90–93% or >97%'),('0.58','50–<90%'),('0.18','<50%')]],
              loc='upper center',bbox_to_anchor=(.45,-.005),ncol=4,handlelength=1.5)
    save(fig,'Fig2_coverage')

# ---------- Fig 3: thresholds
def fig3():
    fig=plt.figure(figsize=(W,4.9)); gs=fig.add_gridspec(2,2,height_ratios=[1.35,1],hspace=.36,wspace=.24)
    a=fig.add_subplot(gs[0,:]); x=np.linspace(0,1,2001)
    models=[('p=1 (λ=0)',0.0,'-','black',2),('constant p=.70','const',(0,(5,2)),'black',1.3),('λ=0.36',m.LAM_CAL,(0,(6,2,1,2)),'black',1.3),
            ('λ=0.70',.7,(0,(1,1.2)),'black',1.6),('λ=1.00',1.,'-','0.5',1.3),('λ=1.50',1.5,(0,(5,2)),'0.5',1.3),('λ=2.00',2.,(0,(1,1.2)),'0.5',1.6)]
    for lab,l,ls,c,lw in models:
        y=m.cost(x,l)/1000; a.plot(x,y,ls=ls,color=c,lw=lw,label=lab); i=y.argmin(); a.plot(x[i],y[i],'o',ms=4.5,mec='black',mfc=c)
    a.axhline(39.205,color='black',lw=.7); a.text(.995,39.9,'no monitoring',ha='right',va='bottom',fontsize=7)
    a.axvline(.7,color='black',lw=.7,ls=':'); a.text(.708,11,'τ = 0.70',fontsize=7)
    a.set_xlim(0,1); a.set_ylim(9,49); a.set_xlabel('Alert threshold τ',labelpad=1); a.set_ylabel('Simulated quarterly cost\n(USD thousand)')
    a.set_title('(a) Cost curves (markers: minima)',loc='left')
    a.legend(ncol=4,loc='upper center',bbox_to_anchor=(.45,1.01),handlelength=2.8,columnspacing=1)
    a.set_ylim(9,58)
    lam=np.linspace(0,2.2,111); tau=[];sav=[];reg=[]; g=m.GRID; t0=g[m.cost(g,0.).argmin()]
    for l in lam:
        c=m.cost(g,l); i=c.argmin(); tau.append(g[i]); sav.append(100*(1-c[i]/39205)); reg.append(100*(m.cost(t0,l)/c[i]-1))
    b=fig.add_subplot(gs[1,0]); b.plot(lam,tau,'k'); b.set_title('(b) Optimal threshold τ*',loc='left'); b.set_ylim(0,.7)
    c=fig.add_subplot(gs[1,1]); c.plot(lam,sav,'k',label='saving vs. no monitoring'); c.plot(lam,reg,'k--',label='regret of λ=0 threshold')
    c.set_title('(c) Saving and regret (%)',loc='left'); c.set_ylim(0,90); c.legend(loc='upper right')
    for q in (b,c): q.set_xlim(0,2.2); q.set_xlabel('Fatigue intensity λ',labelpad=1); q.axvline(m.LAM_CAL,color='black',lw=.7,ls=':')
    b.text(m.LAM_CAL+.04,.04,'λ = 0.36',fontsize=7)
    save(fig,'Fig3_threshold')

# ---------- Fig 4: fatigue boundary conditions
def fig4():
    k=pd.read_csv(RV/'kappa_p0_N.csv'); s=pd.read_csv(RV/'shared_workload.csv')
    fig,(a,b)=plt.subplots(1,2,figsize=(W,2.55),gridspec_kw=dict(wspace=.28))
    for p,ls,mk in [(.9,'-','o'),(.7,'--','s'),(.5,':','^')]:
        q=k[(k.N==2500)&(k.p0==p)]; a.plot(q.kappa,q.p_eff,ls=ls,marker=mk,color='black',ms=4,label=f'$p_0$ = {p:.1f}')
    a.set_xlabel('Entity-level fatigue κ'); a.set_ylabel('Effective response $p_{eff}$'); a.set_ylim(0,1.15); a.set_yticks([0,.2,.4,.6,.8,1]); a.set_title('(a) Response in the exposure gap',loc='left'); a.legend(ncol=3,loc='upper center')
    for assign,kap,ls,mk,fc in [('random',.15,'-','o','black'),('random',.3,'-','s','black'),('specialised',.15,'--','o','white'),('specialised',.3,'--','s','white')]:
        q=s[(s['assign']==assign)&(s.kappa==kap)]; b.plot(q.w,q.displacement_pct,ls=ls,marker=mk,color='black',mfc=fc,ms=4.5,label=f'{assign}, κ={kap:.2f}')
    b.set_xticks([0,.5,1],['0\n(entity)','0.5','1\n(reviewer)']); b.set_xlabel('Shared-workload weight $w$',labelpad=-6); b.set_ylabel('DiD displacement (%)')
    b.axhline(0,color='black',lw=.7); b.set_ylim(-125,45); b.set_yticks([-100,-75,-50,-25,0]); b.set_title('(b) Workload sharing',loc='left'); b.legend(ncol=2,loc='upper center',columnspacing=.8,handlelength=2.4)
    save(fig,'Fig4_fatigue_boundaries')

# ---------- Fig 5: one-way threshold sensitivity
def fig5():
    d=pd.read_csv(RV/'threshold_oneway.csv')
    F=[('lam_p','Response at $V_{ref}$',.7),('ratio','Cost ratio $C_{FN}:C_{FP}$',5),('prev','Prevalence',7841/128945),('sep','Detector separation (× base)',1),('cr','Review cost per alert',0)]
    fig,ax=plt.subplots(5,2,figsize=(W,7.4),gridspec_kw=dict(hspace=.55,wspace=.18))
    for i,(f,lab,base) in enumerate(F):
        q=d[d.factor==f]; x=q.value; a,b=ax[i]
        for col,ls,mk,fc,l in [('tau_fat','-','o','black','fatigue'),('tau_const','--','s','white','constant p'),('tau_p1',':','^','white','p = 1')]:
            a.plot(x,q[col],ls=ls,marker=mk,color='black',mfc=fc,ms=4,label=l)
        b.plot(x,q.saving_pct,'-o',color='black',ms=4,label='fatigue'); b.plot(x,q.saving_p1_pct,':^',color='black',mfc='white',ms=4,label='p = 1')
        for p in (a,b): p.axvline(base,color='0.65',lw=.8,zorder=0); p.set_xlabel(lab,labelpad=1)
        a.set_ylim(-.25,.75); b.set_ylim(0,105); a.set_ylabel('τ*'); b.set_ylabel('Saving (%)',labelpad=1)
    ax[0,0].set_title('Optimal threshold',pad=16); ax[0,1].set_title('Simulated cost saving',pad=16)
    for p,n in ((ax[0,0],3),(ax[0,1],2)): p.legend(ncol=n,loc='lower center',bbox_to_anchor=(.5,.97),handlelength=2.2)
    save(fig,'Fig5_threshold_sensitivity')

# ---------- Fig 6: where no monitoring is optimal
def fig6():
    d=pd.read_csv(RV/'threshold_factorial.csv')
    fig,axs=plt.subplots(1,3,figsize=(W,2.3),gridspec_kw=dict(wspace=.12),sharey=True)
    for ax,(f,lab),tag in zip(axs,[('prev','Prevalence'),('sep','Detector separation'),('cr','Review cost per alert')],'abc'):
        p=d.pivot_table(index='ratio',columns=f,values='no_monitoring_optimal',aggfunc='mean')*100
        ax.imshow(p.values,cmap='Greys',vmin=0,vmax=100,aspect='auto',origin='lower')
        for (i,j),v in np.ndenumerate(p.values): ax.text(j,i,f'{v:.0f}',ha='center',va='center',fontsize=8,color='white' if v>55 else 'black')
        ax.set_xticks(range(p.shape[1]),[f'{c:.2f}'.lstrip('0') if f=='prev' else f'{c:g}' for c in p.columns]); ax.set_yticks(range(len(p)),[f'{r:g}' for r in p.index])
        ax.set_xlabel(lab,labelpad=1); ax.set_title(f'({tag})',loc='left'); ax.tick_params(length=0)
    axs[0].set_ylabel('Cost ratio $C_{FN}:C_{FP}$')
    save(fig,'Fig6_no_monitoring_region')

# ---------- Fig A1: gamma uncertainty
def figA1():
    d=pd.read_csv(RV/'gamma_uncertainty.csv'); d=d[d.N==2500]
    fig,axs=plt.subplots(1,4,figsize=(W,1.9),sharey=True,gridspec_kw=dict(wspace=.1))
    for ax,(p,k) in zip(axs,[(.5,0),(.7,0),(.9,0),(.7,.3)]):
        q=d[(d.p0==p)&(d.kappa==k)]; x=q.gamma_cv*100
        ax.plot(x,q.coverage_prop*100,'-o',color='black',ms=4,label='γ uncertainty propagated'); ax.plot(x,q.coverage_naive*100,'--s',color='black',mfc='white',ms=4,label='γ treated as known')
        ax.axhline(95,color='0.6',lw=.8,zorder=0); ax.set_ylim(50,100); ax.set_xticks([0,5,10,20]); ax.set_title(f'$p_0$={p}, κ={k:g}')
    axs[0].set_ylabel('Coverage (%)'); fig.supxlabel('CV of γ estimate (%)',fontsize=8,y=-.06)
    axs[0].legend(ncol=2,loc='upper left',bbox_to_anchor=(.6,1.33))
    save(fig,'FigA1_gamma_uncertainty')

if __name__=='__main__':
    for f in [globals()[n] for n in (sys.argv[1:] or ["fig1","fig2","fig3","fig4","fig5","fig6","figA1"])]: f(); print(f.__name__,flush=True)
