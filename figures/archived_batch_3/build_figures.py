import numpy as np,pandas as pd, matplotlib.pyplot as plt, zipfile,io,hashlib
from pathlib import Path
from matplotlib.colors import TwoSlopeNorm
O=Path(__file__).parent; R=O.parent
prov=[]
def load(archive,member):
 z=zipfile.ZipFile(R/archive); b=z.read(member); prov.append([archive,member,hashlib.sha256(b).hexdigest()]); (O/Path(member).name).write_bytes(b); return pd.read_csv(io.BytesIO(b),float_precision='round_trip')
A='PHYS_NEXUS_M8A_REVIEW.zip'; B='PHYS_NEXUS_M8B_REVIEW.zip'; E='PHYS_NEXUS_M7E_COMPACT_REVIEW.zip'
ci=load(A,'review/bootstrap_intervals.csv'); bins=load(A,'review/calibration_bins.csv'); d=load(B,'review/condition_diagnostics.csv'); sens=load(B,'review/interval_sensitivity.csv'); m=load(E,'compact/metrics.csv'); pair=load(B,'review/paired_sensitivity.csv'); lock=load('PHYS_NEXUS_M9A_Evidence_Lock.zip','unique13_recomputed.csv')
z=zipfile.ZipFile(R/A); draws=np.concatenate([np.load(io.BytesIO(z.read(n)))['values'] for n in sorted(z.namelist()) if '/draws_' in n]); assert draws.shape==(2000,10,2)
for i,r in ci.iterrows(): assert np.max(np.abs(np.quantile(draws[:,i//2,i%2],[(1-r.confidence)/2,1-(1-r.confidence)/2])-[r.lower,r.upper]))<1e-10
np.savez_compressed(O/'bootstrap_draws.npz',values=draws)
for ar in [A,B,E,'PHYS_NEXUS_M9A_Evidence_Lock.zip']:
 z=zipfile.ZipFile(R/ar)
 for line in z.read('SHA256SUMS.txt').decode().splitlines():
  h,n=line.split(None,1); assert hashlib.sha256(z.read(n)).hexdigest()==h
T='64_deepset_tail_0.5'; U='64_deepset_erm_0.0'; S='64_deepset_ssl_0.0'; H='HGB_7'
names={T:'DS upper-tail',U:'DS ERM',S:'DS SSL',H:'HGB-7','LR_1':'LR-1','64_deepset_consistency_1.0':'DS consistency','64_deepset_worst_1.0':'DS worst-view','64_deepset_semi_0.95':'DS semi','64_attention_erm_0.0':'ATT ERM','64_attention_tail_0.5':'ATT upper-tail'}
colors={T:'#0072B2',U:'#E69F00',S:'#009E73',H:'#D55E00','LR_1':'#777777','64_deepset_consistency_1.0':'#56B4E9','64_deepset_worst_1.0':'#64748B','64_deepset_semi_0.95':'#8C6D31','64_attention_erm_0.0':'#CC79A7','64_attention_tail_0.5':'#9C4F86'}
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','axes.titleweight':'bold','figure.facecolor':'white'})
def panel(ax,l,t): ax.set_title(l+'   '+t,loc='left',fontsize=10,pad=10); ax.grid(alpha=.15)
def save(f,n):
 for ext in ['pdf','svg','png','tiff']: f.savefig(O/(n+'.'+ext),dpi=600 if ext in ['png','tiff'] else 150,bbox_inches='tight',**({'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tiff' else {}))
 plt.close(f)
def forest(ax,rows):
 for j,(_,r) in enumerate(rows.iterrows()):
  ax.errorbar(r.estimate,j,xerr=[[r.estimate-r.lower],[r.upper-r.estimate]],fmt='o',color=colors[r.a],capsize=3)
 ax.set_yticks(range(len(rows)),[names[r.a]+' − '+names[r.b]+' / '+r.mode_a for _,r in rows.iterrows()],fontsize=8);ax.axvline(0,color='.4',lw=.8);ax.invert_yaxis()
f=plt.figure(figsize=(15,9),layout='constrained'); g=f.add_gridspec(2,6); ax=f.add_subplot(g[0,:3]);panel(ax,'a','Joint predictive-quality contrasts')
for k in [0,4,8]:
 r,q=ci.iloc[k],ci.iloc[k+1];ax.errorbar(q.estimate,r.estimate,xerr=[[q.estimate-q.lower],[q.upper-q.estimate]],yerr=[[r.estimate-r.lower],[r.upper-r.estimate]],fmt='o',color=colors[r.a],capsize=3,label=names[r.a]+' − '+names[r.b])
ax.axhline(0,color='.5');ax.axvline(0,color='.5');ax.set(xlabel='ΔAUROC (higher is better)',ylabel='Δlog loss (lower is better)');ax.legend(fontsize=8)
ax=f.add_subplot(g[0,3:]);panel(ax,'b','Discrimination contrasts');forest(ax,ci.iloc[:12].query("metric=='auc'"));ax.set_xlabel('ΔAUROC')
ax=f.add_subplot(g[1,:2]);panel(ax,'c','Probability-quality contrasts');forest(ax,ci.iloc[:12].query("metric=='ll'"));ax.set_xlabel('Δlog loss')
ax=f.add_subplot(g[1,2:4]);panel(ax,'d','Paired bootstrap: upper-tail − ERM');ax.hist(draws[:,0,0],bins=35,color=colors[T],alpha=.8);ax.axvline(ci.iloc[0].estimate,color='black');ax.set(xlabel='Δlog loss',ylabel='Bootstrap draws')
ax=f.add_subplot(g[1,4:]);panel(ax,'e','Exploratory SSL − ERM');ax.hist(draws[:,4,0],bins=35,color=colors[S],alpha=.8);ax.axvline(ci.iloc[8].estimate,color='black');ax.set(xlabel='Δlog loss',ylabel='Bootstrap draws');f.suptitle('Discrimination and probabilistic quality diverge | clean external observations',fontsize=15,fontweight='bold');save(f,'Fig_05_Decoupling')
clean=d[(d.mechanism=='random')&(d.rate==0)]; order=list(names); b=bins[(bins.mechanism=='random')&(bins.rate==0)].copy();b['family']=b.model.str.split('_',n=1).str[1];
f,axs=plt.subplots(2,3,figsize=(15,9),layout='constrained');
for ax,mode,l in zip(axs[0,:2],['raw','platt'],'ab'):
 panel(ax,l,mode.capitalize()+' reliability');ax.plot([0,1],[0,1],'--',color='.5');
 for k in [T,U,S,H]:
  q=b[(b.family==k)&(b['mode']==mode)].groupby('bin')[['n','sum_probability','sum_label']].sum();q=q[q.n>0];ax.plot(q.sum_probability/q.n,q.sum_label/q.n,'o-',ms=3,color=colors[k],label=names[k])
 ax.set(xlabel='Mean probability',ylabel='Observed positive fraction',xlim=(0,1),ylim=(0,1));ax.legend(fontsize=7)
ax=axs[0,2];panel(ax,'c','Expected calibration error');p=clean.groupby(['family','mode']).ece15.mean().unstack().reindex(order)[['raw','platt']];im=ax.imshow(p,cmap='YlOrRd',aspect='auto');ax.set_xticks([0,1],['Raw','Platt']);ax.set_yticks(range(len(order)),[names[k] for k in order]);f.colorbar(im,ax=ax,shrink=.7)
ax=axs[1,0];panel(ax,'d','Signed probability bias');p=clean.groupby(['family','mode']).calibration_bias.mean().unstack().reindex(order);y=np.arange(len(order));ax.barh(y-.18,p.raw,.35,color='#999999',label='Raw');ax.barh(y+.18,p.platt,.35,color='#0072B2',label='Platt');ax.set_yticks(y,[names[k] for k in order]);ax.axvline(0,color='.3');ax.legend(fontsize=8)
ax=axs[1,1];panel(ax,'e','Calibration-induced loss change');p=clean.groupby(['family','mode']).ll.mean().unstack().reindex(order);v=p.platt-p.raw;ax.barh(y,v,color=[ '#D55E00' if x>0 else '#009E73' for x in v]);ax.set_yticks(y,[names[k] for k in order]);ax.axvline(0,color='.3');ax.set_xlabel('Platt − raw log loss')
ax=axs[1,2];panel(ax,'f','Constant-prevalence reference');ax.barh(y-.18,p.raw,.35,color='#999999',label='Raw');ax.barh(y+.18,p.platt,.35,color='#0072B2',label='Platt');ax.axvline(clean.constant_prevalence_ll.iloc[0],ls='--',color='#D55E00',label='Hindsight reference');ax.set_yticks(y,[names[k] for k in order]);ax.set_xlabel('Log loss');ax.legend(fontsize=7);f.suptitle('Source-fitted calibration does not transfer uniformly',fontsize=15,fontweight='bold');save(f,'Fig_06_Calibration')
f=plt.figure(figsize=(15,9),layout='constrained');g=f.add_gridspec(2,6);ax=f.add_subplot(g[0,:3]);panel(ax,'a','Aggregation sensitivity');raw=d[d['mode']=='raw']; groups=[raw[(raw.mechanism=='random')&(raw.rate==0)],raw,raw[(raw.rate!=0)|(raw.mechanism=='random')]]
for k in [T,S]:
 vals=[q.groupby('family').ll.mean()[k]-q.groupby('family').ll.mean()[U] for q in groups];ax.plot(range(3),vals,'o-',color=colors[k],label=names[k]+' − ERM')
ax.set_xticks(range(3),['Clean','15 conditions','13 conditions']);ax.axhline(0,color='.4');ax.set_ylabel('Δlog loss');ax.legend()
ax=f.add_subplot(g[0,3:]);panel(ax,'b','Matched fitted-seed contrasts');q=pair[(pair['mode']=='raw')&(pair.rate==0)];
for k in [T,S]:
 t=q[(q.a==k)&(q.b==U)].sort_values('seed');ax.plot(t.seed.astype(str),t.delta_ll,'o-',color=colors[k],label=names[k])
ax.axhline(0,color='.4');ax.set(xlabel='Fitted seed',ylabel='Δlog loss');ax.legend()
ax=f.add_subplot(g[1,:2]);panel(ax,'c','Interval confidence sensitivity');q=sens[sens.contrast==0].drop_duplicates('confidence').sort_values('confidence');ax.errorbar(q.estimate,range(len(q)),xerr=[q.estimate-q.lower,q.upper-q.estimate],fmt='o',color=colors[T],capsize=3);ax.set_yticks(range(len(q)),[f'{x*100:g}%' for x in q.confidence]);ax.set_xlabel('Δlog loss (upper-tail − ERM)')
ax=f.add_subplot(g[1,2:4]);panel(ax,'d','Ranking sensitivity');p=[q.groupby('family').ll.mean().rank() for q in groups];
for k in order: ax.plot(range(3),[q[k] for q in p],'o-',color=colors[k],label=names[k],alpha=.85)
ax.set_xticks(range(3),['Clean','15','13']);ax.invert_yaxis();ax.set_ylabel('Log loss rank');ax.legend(fontsize=6,ncol=2)
ax=f.add_subplot(g[1,4:]);panel(ax,'e','Condition-specific loss contrasts');q=pair[(pair['mode']=='raw')&(pair.a==T)&(pair.b==U)].groupby(['mechanism','rate']).delta_ll.mean().unstack();im=ax.imshow(q,cmap='RdBu_r',norm=TwoSlopeNorm(vcenter=0,vmin=min(-.001,q.min().min()),vmax=max(.001,q.max().max())),aspect='auto');ax.set_yticks(range(len(q)),q.index);ax.set_xticks(range(len(q.columns)),q.columns);ax.set_xlabel('Removal severity');f.colorbar(im,ax=ax,shrink=.7,label='Δlog loss');f.suptitle('Sensitivity of the external discrimination–reliability finding',fontsize=15,fontweight='bold');save(f,'Fig_07_Sensitivity')
pd.DataFrame(prov,columns=['archive','member','sha256']).to_csv(O/'provenance.csv',index=False)
(O/'README.txt').write_text('All four archive manifests verified. All 20 archived bootstrap intervals reproduced from 2000 stored draws. No raw-prediction replay or retraining. Fig 5 intervals: primary 99.375%, exploratory SSL 95%. Fig 6 reliability bins pool counts over five fitted seeds, not independent events; selected four models in a,b, all ten in c–f. Fig 7 uses clean and 15/13 condition averages; panel e excludes repeated clean conditions except random. Captions should match actual panels.\n')
with zipfile.ZipFile(R/'PHYS_NEXUS_Stage8_Batch3.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in O.iterdir(): z.write(p,p.name)
