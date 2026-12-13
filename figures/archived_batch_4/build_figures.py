from pathlib import Path
import zipfile,hashlib,io
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
P=Path(__file__).resolve().parent; D=P.parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.labelsize':9,'pdf.fonttype':42,'svg.fonttype':'none'})
C=['#0072B2','#E69F00','#009E73','#CC79A7','#D55E00','#56B4E9','#64748B','#777777']; prov=[]
def read(s,n):
 p=D/f'PHYS_NEXUS_{s}_REVIEW.zip'; out=P/f'{s}_{Path(n).name}'
 if p.exists():
  with zipfile.ZipFile(p) as z:
   b=z.read(n); manifest=dict((l.split(None,1)[1].strip(),l.split(None,1)[0]) for l in z.read('SHA256SUMS.txt').decode().splitlines()); assert hashlib.sha256(b).hexdigest()==manifest[n];out.write_bytes(b)
  prov.append([s,n,hashlib.sha256(b).hexdigest(),len(pd.read_csv(io.BytesIO(b)))])
 return pd.read_csv(out)
def fig(title):
 f,a=plt.subplots(2,3,figsize=(13.5,8.2),layout='constrained');f.suptitle(title,fontsize=17,fontweight='bold');return f,a.ravel()
def title(a,i,t):a.set_title(chr(97+i)+'   '+t,loc='left',pad=10)
def bars(a,v,xlabel):
 v=v.sort_values();a.barh(range(len(v)),v,color=[C[i%len(C)] for i in range(len(v))]);a.set_yticks(range(len(v)),[str(x).replace('_',' ') for x in v.index],fontsize=8);a.invert_yaxis();a.set_xlabel(xlabel);a.grid(axis='x',alpha=.2)
def heat(a,v,label,div=False):
 kw={'cmap':'RdBu_r','norm':TwoSlopeNorm(vcenter=0,vmin=-max(abs(v.values.min()),abs(v.values.max()),1e-9),vmax=max(abs(v.values.min()),abs(v.values.max()),1e-9))} if div else {'cmap':'viridis'}
 im=a.imshow(v,aspect='auto',**kw);a.set_xticks(range(len(v.columns)),[str(x).replace('_',' ') for x in v.columns],rotation=35,ha='right',fontsize=8);a.set_yticks(range(len(v.index)),[str(x).replace('_',' ') for x in v.index],fontsize=8);a.figure.colorbar(im,ax=a,shrink=.75,label=label)
def lines(a,d,x,y,g,groups):
 for i,k in enumerate(groups):
  q=d[d[g]==k].groupby(x)[y].mean();a.plot(q.index,q.values,'o-',color=C[i%len(C)],label=str(k).replace('_',' '),lw=1.6,ms=4)
 a.set_xlabel(x.replace('_',' '));a.set_ylabel(y.replace('_',' '));a.grid(alpha=.2);a.legend(fontsize=7,frameon=False)
def save(f,name):
 for ext in ['pdf','svg','png','tiff']:
  f.savefig(P/f'{name}.{ext}',dpi=600 if ext in ['png','tiff'] else 150,**({'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tiff' else {}))
 plt.close(f)
d=read('M0D','review/synthetic_seed_results.csv');e=read('M0E','review/seed_results.csv');h=read('M0H','review/seed_results.csv');g=read('M0G','review/seed_results.csv');ff=read('M0F','review/seed_results.csv')
f,a=fig('Extended Data 1 | Synthetic reliability-conditioned inference')
title(a[0],0,'Initial constraint weighting · M0D');bars(a[0],d.groupby('method').mse.mean(),'Mean squared error')
title(a[1],1,'Fixed constraint failure landscape');q=d.pivot_table(index='bias',columns='missing',values='mse',aggfunc='mean') if False else d[d.method=='fixed_075'].pivot_table(index='bias',columns='missing',values='mse');heat(a[1],q,'MSE');a[1].set(xlabel='Missingness',ylabel='Bias')
title(a[2],2,'Flexible versus structured estimators · M0E');bars(a[2],e.groupby('method').mse.mean(),'Mean squared error')
title(a[3],3,'Proxy degradation · M0F');heat(a[3],ff.pivot_table(index='method',columns='shift',values='mse'),'MSE');a[3].set_xlabel('Degraded proxy (True/False)')
title(a[4],4,'Distributional stress · M0G');heat(a[4],g.pivot_table(index='method',columns='shift',values='mse'),'MSE')
title(a[5],5,'Adaptive versus static blend · M0H');q=h.pivot_table(index=['seed','regime','shift'],columns='method',values='mse');v=(q.adaptive_blend-q.static_blend).groupby('shift');a[5].boxplot([x.values for _,x in v],tick_labels=[k.replace('_',' ') for k,_ in v],showfliers=True);a[5].axhline(0,color='k',lw=.8);a[5].tick_params(axis='x',rotation=25);a[5].set_ylabel('Paired MSE difference')
save(f,'ED_01_Synthetic')
j=read('M0J','review/seed_results.csv');i=read('M0I','review/seed_results.csv');f,a=fig('Extended Data 2 | Observability and physical incompleteness')
title(a[0],0,'Synthetic momentum stress · M0I');heat(a[0],i.pivot_table(index='method',columns='shift',values='mse'),'MSE')
title(a[1],1,'Factorial noise–recoil landscape · M0J');heat(a[1],j[j.method=='direct'].pivot_table(index='noise',columns='recoil',values='mse'),'Direct MSE');a[1].set(xlabel='Recoil scale',ylabel='Noise scale')
title(a[2],2,'All 17 estimators · 81 configurations');bars(a[2],j.groupby('method').mse.mean(),'Mean squared error')
title(a[3],3,'Recoil sensitivity');lines(a[3],j,'recoil','mse','method',['direct','adaptive_full','static','structured','closure'])
title(a[4],4,'Empirical 90% coverage');lines(a[4],j,'recoil','coverage_global_0.9','method',['direct','adaptive_full','static','structured']);a[4].axhline(.9,ls='--',color='k',lw=.8)
title(a[5],5,'Width–coverage trade-off');q=j[j.method=='adaptive_full'];
for k,c in zip([.8,.9,.95],C):
 for mode,marker in [('global','o'),('group','s')]:
  a[5].scatter(q[f'width_{mode}_{k}'].mean(),q[f'coverage_{mode}_{k}'].mean(),color=c,marker=marker,label=f'{k:.0%} {mode}')
a[5].set(xlabel='Mean interval width',ylabel='Mean achieved coverage');a[5].legend(fontsize=7,frameon=False);save(f,'ED_02_Observability')
r=read('M4E','risk_coverage.csv');s=read('M4F','trials.csv');f,a=fig('Extended Data 3 | Selective prediction and disagreement')
for idx,kind in enumerate(['random','soft','sector']):
 title(a[idx],idx,f'{kind.title()} removal · severity 0.5');lines(a[idx],r[(r.kind==kind)&(r.rate==.5)],'coverage','risk','method',['single_confidence','ensemble_confidence','ensemble_min_margin','penalty_2'])
title(a[3],3,'Disagreement penalty · M4E');bars(a[3],r.groupby('method').aurc.mean(),'Mean AURC')
title(a[4],4,'Error identification · M4E');bars(a[4],r.groupby('method').error_detection_auc.mean(),'Error-detection AUROC')
title(a[5],5,'Learned error prediction · M4F');heat(a[5],s.pivot_table(index='method',columns='kind',values='aurc'),'Mean AURC');save(f,'ED_03_Selective')
c=read('M5C','trials.csv');d=read('M5D','trials.csv');b=read('M5B','trials.csv');f,a=fig('Extended Data 4 | Consistency learning and exposure controls')
for idx,w in enumerate([32,64]):
 q=c[c.model.str.endswith('_'+str(w))];title(a[idx],idx,f'Directional objectives · width {w}');heat(a[idx],q.pivot_table(index='model',columns='kind',values='ll'),'Log loss')
title(a[2],2,'Paired differences from two-view ERM');q=c.pivot_table(index=['seed','kind','rate'],columns='model',values='ll');v={m:(q[m]-q['deepset_two_view_0_'+m.split('_')[-1]]).mean() for m in q if 'asym' in m or 'gated' in m or 'two_view_1' in m};bars(a[2],pd.Series(v),'Δ log loss');a[2].axvline(0,color='k',lw=.8)
title(a[3],3,'Classical exposure correction · M5D');heat(a[3],d[d.model.str.startswith('hgb')].pivot_table(index='model',columns='kind',values='ll'),'Log loss')
title(a[4],4,'Symmetric consistency · width 64');lines(a[4],d[d.kind=='sector'],'rate','ll','model',['deepset_two_view_0_64','deepset_two_view_1_64','interaction_two_view_0_64','interaction_two_view_1_64'])
title(a[5],5,'Matched objective sensitivity · M5D');heat(a[5],d[~d.model.str.startswith('hgb')].pivot_table(index='model',columns='kind',values='auc'),'AUROC');save(f,'ED_04_Consistency')
e=read('M5E','trials.csv');f,a=fig('Extended Data 5 | Physical attention and semantic negative controls')
for idx,arch in enumerate(['interaction','physics','shuffled']):
 title(a[idx],idx,{'interaction':'Ordinary attention','physics':'Aligned physical bias','shuffled':'Misaligned physical bias'}[arch]);heat(a[idx],e[e.model.str.startswith(arch)].pivot_table(index='model',columns='kind',values='ll'),'Log loss')
q=e.pivot_table(index=['seed','kind','rate'],columns='model',values='ll');
for idx,ref in [(3,'interaction'),(4,'shuffled')]:
 title(a[idx],idx,'Aligned minus '+ref);v={m.replace('physics_',''):(q[m]-q[m.replace('physics',ref)]).groupby('kind').mean() for m in q if m.startswith('physics')};heat(a[idx],pd.DataFrame(v).T,'Δ log loss',True)
title(a[5],5,'Discrimination–loss trade-off');v=e.groupby('model')[['auc','ll']].mean();
for k,col in zip(['interaction','physics','shuffled','hgb'],C):
 t=v[v.index.str.startswith(k)];a[5].scatter(t.auc,t.ll,label=k,color=col,s=35)
a[5].set(xlabel='Mean AUROC',ylabel='Mean log loss');a[5].legend(frameon=False,fontsize=8);save(f,'ED_05_Physical_Attention')
pd.DataFrame(prov,columns=['milestone','member','sha256','rows']).to_csv(P/'provenance.csv',index=False)
