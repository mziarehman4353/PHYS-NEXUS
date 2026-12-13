from pathlib import Path
import zipfile,hashlib,io,json,glob
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent; D=P.parent
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','pdf.fonttype':42,'svg.fonttype':'none'})
C=['#0072B2','#E69F00','#009E73','#CC79A7','#D55E00','#56B4E9','#64748B','#777777','#332288','#882255']; prov=[]
def read(m,f):
 out=P/f'{m}_{f}'; paths=sorted(D.glob(f'PHYS_NEXUS_{m}*zip'))
 if paths:
  with zipfile.ZipFile(paths[0]) as z:
   n=next(n for n in z.namelist() if n.split('/')[-1]==f); b=z.read(n); h=hashlib.sha256(b).hexdigest(); manifest=dict((l.split(None,1)[1].strip(),l.split(None,1)[0]) for l in z.read('SHA256SUMS.txt').decode().splitlines() if l.strip()); assert manifest[n]==h;out.write_bytes(b);prov.append([m,n,h])
 return pd.read_csv(out) if f.endswith('.csv') else json.loads(out.read_text())
def fig(t,n=6):
 f,a=plt.subplots(2,n//2,figsize=(14 if n==6 else 17,8.5),layout='constrained');f.suptitle(t,fontsize=17,fontweight='bold');return f,a.ravel()
def title(a,i,t):a.set_title(chr(97+i)+'  '+t,loc='left',pad=10)
def heat(a,q,label):
 im=a.imshow(q,aspect='auto',cmap='viridis');a.set_xticks(range(len(q.columns)),[str(x) for x in q.columns],rotation=55,ha='right',fontsize=7);a.set_yticks(range(len(q.index)),q.index,fontsize=8);a.figure.colorbar(im,ax=a,shrink=.7,label=label)
def bars(a,q,label):
 a.barh(range(len(q)),q,color=[C[i%10] for i in range(len(q))]);a.set_yticks(range(len(q)),q.index,fontsize=8);a.invert_yaxis();a.set_xlabel(label);a.grid(axis='x',alpha=.2)
def lines(a,d,x,y,g):
 for i,(k,q) in enumerate(d.groupby(g)):
  v=q.groupby(x)[y].mean();a.plot(v.index,v.values,'o-',label=k,color=C[i%10],ms=4)
 a.set(xlabel=x,ylabel=y);a.legend(fontsize=7,frameon=False);a.grid(alpha=.2)
def save(f,n):
 for e in ['pdf','svg','png','tiff']:f.savefig(P/f'{n}.{e}',dpi=600 if e in ['png','tiff'] else 150,**({'pil_kwargs':{'compression':'tiff_lzw'}} if e=='tiff' else {}))
 plt.close(f)
d=read('M1I','expanded_trials.csv');p=pd.DataFrame(read('M1J','pseudo_label_audit.json'));s=read('M3B','trials.csv');f,a=fig('Extended Data 6 | Label availability and learning paradigms')
title(a[0],0,'Supervised label-budget sensitivity');lines(a[0],d[d.paradigm=='supervised'],'fraction','auc','model')
title(a[1],1,'Semi-supervised discrimination');heat(a[1],d[d.paradigm=='semi'].pivot_table(index='model',columns='fraction',values='auc'),'AUROC')
title(a[2],2,'Semi-supervised probability quality');heat(a[2],d[d.paradigm=='semi'].pivot_table(index='model',columns='fraction',values='logloss'),'Log loss')
title(a[3],3,'Pseudo-label acceptance events');q=p.groupby('threshold')[['count','correct']].sum();q.plot.bar(ax=a[3],color=[C[0],C[2]],rot=0);a[3].set_ylabel('Acceptance events (not unique jets)')
title(a[4],4,'Unsupervised anomaly scoring');bars(a[4],d[~d.paradigm.isin(['supervised','semi'])].groupby('model').auc.mean(),'AUROC')
title(a[5],5,'Matched 300-step neural comparison');heat(a[5],s.pivot_table(index='method',columns='arch',values='logloss'),'Log loss');save(f,'ED_06_Label_Budget')
d=read('M6D','summary.csv');o=read('M6C','overlap.json');f,a=fig('Extended Data 7 | Numerical integrity and representation qualification');d['group']=d.corpus+' / '+d.label.astype(str)
for i,(col,t) in enumerate([('jets','Population by class'),('particles','Non-padding constituents'),('absolute_violations','Absolute squared-mass violations'),('affected_jets','Affected jets')]):title(a[i],i,t);bars(a[i],d.set_index('group')[col], 'Count')
title(a[4],4,'Relative deviation thresholds');cols=[c for c in d if c.startswith('particles_rel_gt_')];q=d.groupby('corpus')[cols].sum();q.columns=[c.split('_gt_')[1] for c in cols];heat(a[4],np.log10(q+1),'log10(count + 1)')
title(a[5],5,'Canonical exact-overlap diagnostics');bars(a[5],pd.Series({'Top duplicate excess':o['top_duplicate_excess'],'HLS duplicate excess':o['hls_duplicate_excess'],'HLS matches to Top':o['hls_matching_top']}),'Count');a[5].text(.02,-.17,'Exact representation only; ancestry unresolved.',transform=a[5].transAxes,fontsize=8);save(f,'ED_07_Integrity')
labels={'HGB_7':'HGB-7','LR_1':'LR-1','64_deepset_erm_0.0':'DS-ERM','64_deepset_tail_0.5':'DS-UT','64_deepset_consistency_1.0':'DS-CON','64_deepset_worst_1.0':'DS-WV','64_deepset_ssl_0.0':'DS-SSL','64_deepset_semi_0.95':'DS-SEMI','64_attention_erm_0.0':'ATT-ERM','64_attention_tail_0.5':'ATT-UT'}
def enrich(d):
 d=d.copy();d['family']=d.model.str.split('_',n=1).str[1].map(labels);d['seed']=d.model.str.split('_',n=1).str[0];d['condition']=d.mechanism.str[:3]+' '+d.rate.astype(str);return d
m=enrich(read('M7E','metrics.csv'));f,a=fig('Extended Data 8 | Complete frozen external performance',8)
for i,(mode,metric) in enumerate([('raw','auc'),('raw','ap'),('raw','ll'),('raw','brier'),('platt','ll'),('platt','brier')]):title(a[i],i,f'{mode} · {metric}');heat(a[i],m[m['mode']==mode].pivot_table(index='family',columns='condition',values=metric),metric)
title(a[6],6,'Seed variability · raw log loss');q=m[m['mode']=='raw'].groupby(['family','seed']).ll.mean().unstack();heat(a[6],q,'Log loss')
title(a[7],7,'Aggregation-dependent AUROC ranks');q=m[m['mode']=='raw'];r=pd.DataFrame({'15 conditions':q.groupby('family').auc.mean().rank(ascending=False),'13 conditions':q[(q.rate!=0)|(q.mechanism=='random')].groupby('family').auc.mean().rank(ascending=False)});heat(a[7],r,'Rank');save(f,'ED_08_External')
b=enrich(read('M8A','calibration_bins.csv'));d=enrich(read('M8B','condition_diagnostics.csv'));f,a=fig('Extended Data 9 | Extended probability calibration',8)
for i,mode in enumerate(['raw','platt']):
 title(a[i],i,mode+' clean reliability');q=b[(b.rate==0)&(b.mechanism=='random')&(b['mode']==mode)].groupby(['family','bin'])[['n','sum_probability','sum_label']].sum();
 for j,(k,v) in enumerate(q.groupby(level=0)):
  v=v[v.n>0];a[i].plot(v.sum_probability/v.n,v.sum_label/v.n,'o-',ms=2,color=C[j],label=k)
 a[i].plot([0,1],[0,1],'k--',lw=.7);a[i].set(xlabel='Mean probability',ylabel='Observed fraction');a[i].legend(fontsize=6,ncol=2,frameon=False)
for i,(mode,metric) in enumerate([('raw','ece15'),('platt','ece15'),('raw','calibration_bias'),('platt','calibration_bias')],2):title(a[i],i,mode+' '+metric);heat(a[i],d[d['mode']==mode].pivot_table(index='family',columns='condition',values=metric),metric)
title(a[6],6,'Clean bin occupancy · raw');q=b[(b.rate==0)&(b.mechanism=='random')&(b['mode']=='raw')].pivot_table(index='family',columns='bin',values='n',aggfunc='sum');heat(a[6],q.div(q.sum(axis=1),axis=0),'Fraction')
title(a[7],7,'Loss relative to prevalence reference');q=d[(d.rate!=0)|(d.mechanism=='random')].pivot_table(index='family',columns='mode',values='ll_minus_constant');heat(a[7],q,'Excess log loss');save(f,'ED_09_Calibration')
p=read('M8B','paired_sensitivity.csv');iv=read('M8B','interval_sensitivity.csv');bi=read('M8A','bootstrap_intervals.csv');r=read('M7E','full_metric_replay.csv');cl=read('M9A','claim_registry.csv');f,a=fig('Extended Data 10 | Statistical sensitivity and evidence reconciliation')
for i,(method,t) in enumerate([('64_deepset_tail_0.5','Upper-tail versus ERM'),('64_deepset_ssl_0.0','SSL versus ERM')]):
 title(a[i],i,t);q=p[(p.a==method)&(p.b=='64_deepset_erm_0.0')&(p['mode']=='raw')];q=q[(q.rate!=0)|(q.mechanism=='random')];v=q.groupby('seed')[['delta_auc','delta_ll']].mean();a[i].scatter(v.delta_auc,v.delta_ll,color=C[i]);
 for k,row in v.iterrows():a[i].annotate(str(k),(row.delta_auc,row.delta_ll),fontsize=7)
 a[i].axhline(0,color='k',lw=.7);a[i].axvline(0,color='k',lw=.7);a[i].set(xlabel='ΔAUROC',ylabel='Δ log loss')
title(a[2],2,'Confidence-level sensitivity');q=iv[iv.contrast==0];a[2].errorbar(q.estimate,q.confidence,xerr=[q.estimate-q.lower,q.upper-q.estimate],fmt='o',color=C[0]);a[2].set(xlabel='Upper-tail − ERM log loss',ylabel='Confidence level')
title(a[3],3,'Aggregation sensitivity · raw');q=m[m['mode']=='raw'];v=pd.DataFrame({'15':q.groupby('family').ll.mean(),'13':q[(q.rate!=0)|(q.mechanism=='random')].groupby('family').ll.mean()});heat(a[3],v,'Log loss')
title(a[4],4,'Archived metric replay discrepancies');q=r[[c for c in r if c.startswith('error_')]].abs().max();bars(a[4],q,'Maximum absolute discrepancy');a[4].text(.02,-.16,'Archived replay; not rerun here.',transform=a[4].transAxes,fontsize=8)
title(a[5],5,'Claim registry status');bars(a[5],cl.status.value_counts(),'Number of registered claims');save(f,'ED_10_Statistical')
pd.DataFrame(prov,columns=['milestone','member','sha256']).to_csv(P/'provenance.csv',index=False)
