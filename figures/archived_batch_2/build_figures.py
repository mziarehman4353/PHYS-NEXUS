from pathlib import Path
import zipfile, pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import hashlib
P=Path('/mnt/data'); O=Path(__file__).parent
sources={'development':('PHYS_NEXUS_M7B_REVIEW.zip','review/metrics.csv'),'source':('PHYS_NEXUS_M7D_REVIEW.zip','review/metrics.csv'),'external':('PHYS_NEXUS_M7E_COMPACT_REVIEW.zip','compact/metrics.csv'),'selective':('PHYS_NEXUS_M4E_REVIEW.zip','risk_coverage.csv')}
D={}; receipts=[]
for k,(f,n) in sources.items():
 with zipfile.ZipFile(P/f) as z: b=z.read(n)
 import io
 D[k]=pd.read_csv(io.BytesIO(b)); receipts.append([k,f,n,hashlib.sha256(b).hexdigest(),len(D[k])]); D[k].to_csv(O/(k+'_input.csv'),index=False)
pd.DataFrame(receipts,columns=['role','archive','member','sha256_member','rows']).to_csv(O/'provenance.csv',index=False)
for k in ['development','source','external']:
 d=D[k]; d[['seed','family']]=d.model.str.split('_',n=1,expand=True); assert not d.duplicated(['model','mechanism','rate']+(['mode'] if 'mode' in d else [])).any()
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':8,'axes.titlesize':9,'legend.fontsize':7,'pdf.fonttype':42,'svg.fonttype':'none'})
colors={'64_deepset_erm_0.0':'#E69F00','64_deepset_tail_0.5':'#0072B2','64_deepset_ssl_0.0':'#009E73','HGB_7':'#D55E00','LR_1':'#777777','64_deepset_consistency_1.0':'#56B4E9','64_deepset_worst_1.0':'#64748B','64_attention_erm_0.0':'#CC79A7','64_attention_tail_0.5':'#884488','64_deepset_semi_0.95':'#337755'}
names=dict(zip(colors,['DS ERM','DS upper-tail','DS SSL','HGB-7','LR-1','DS consistency','DS worst-view','ATT ERM','ATT upper-tail','DS semi']))
sel=list(colors)[:4]; markers=['o','s','^','D']
def panel(ax,l,t): ax.set_title(t,loc='left',fontweight='medium',pad=9); ax.text(-.13,1.08,l,transform=ax.transAxes,fontweight='bold',fontsize=12)
def heat(ax,mat,fmt='.3f',cmap='viridis_r'):
 im=ax.imshow(mat,aspect='auto',cmap=cmap); ax.set_xticks(range(len(mat.columns)),mat.columns,rotation=35,ha='right'); ax.set_yticks(range(len(mat.index)),mat.index); mid=(np.nanmin(mat.values)+np.nanmax(mat.values))/2
 for i in range(len(mat)):
  for j in range(len(mat.columns)):
   v=mat.iloc[i,j]; ax.text(j,i,format(v,fmt),ha='center',va='center',fontsize=6,color='white' if v<mid else 'black')
 ax.figure.colorbar(im,ax=ax,shrink=.7,pad=.02)
def save(fig,n):
 for ext in ['pdf','svg','png','tiff']:
  kw={'dpi':600} if ext in ['png','tiff'] else {}; 
  if ext=='tiff':kw['pil_kwargs']={'compression':'tiff_lzw'}
  fig.savefig(O/f'Fig_{n}.{ext}',bbox_inches='tight',facecolor='white',**kw)
 plt.close(fig)
d=D['development']; p=d[(d.mechanism!='sector')&(d.rate<=.5)].groupby(['family','seed'])[['ll','auc']].mean().reset_index(); nn=p[p.family.str.contains('deepset|attention')].copy(); nn[['width','arch','objective','coef']]=nn.family.str.split('_',expand=True); nn['objective']=nn.objective+' '+nn.coef
fig=plt.figure(figsize=(12,8),layout='constrained'); gs=fig.add_gridspec(2,6); a=fig.add_subplot(gs[0,:3]); b=fig.add_subplot(gs[0,3:]); c=fig.add_subplot(gs[1,:2]); e=fig.add_subplot(gs[1,2:4]); f=fig.add_subplot(gs[1,4:]);
panel(a,'a','Architecture and objective landscape'); mat=nn.groupby(['arch','width','objective']).ll.mean().unstack(); mat.index=[' '.join(x) for x in mat.index]; heat(a,mat)
panel(b,'b','Discrimination versus probability quality');
for (arch,w),g in nn.groupby(['arch','width']): b.scatter(g.auc,g.ll,s=13,alpha=.55,label=f'{arch} {w}')
cl=p[~p.family.str.contains('deepset|attention')]; b.scatter(cl.auc,cl.ll,marker='D',s=20,c='#D55E00',label='Classical'); b.set(xlabel='AUROC',ylabel='Log loss'); b.legend(frameon=False,ncol=2)
panel(c,'c','Seed-level primary log loss'); fam=list(colors); vals=[p[p.family==x].ll.values for x in fam]; c.boxplot(vals,vert=False,showfliers=False); 
for i,v in enumerate(vals): c.scatter(v,np.full(len(v),i+1),s=12,c=colors[fam[i]],zorder=3)
c.set_yticks(range(1,len(fam)+1),[names[x] for x in fam]); c.invert_yaxis(); c.set_xlabel('Log loss')
panel(e,'d','Matched DeepSet-64 contrasts'); base=p[p.family==sel[0]].set_index('seed').ll
for i,k in enumerate(fam[1:]):
 if not k.startswith('64_deepset'):continue
 v=p[p.family==k].set_index('seed').ll-base; e.scatter(v,[i]*len(v),c=colors[k],s=14); e.plot([v.min(),v.max()],[i,i],c=colors[k]); e.scatter(v.mean(),i,marker='D',c='black',s=16)
e.set_yticks([i for i,k in enumerate(fam[1:]) if k.startswith('64_deepset')],[names[k] for k in fam[1:] if k.startswith('64_deepset')]); e.axvline(0,c='gray',ls='--'); e.set_xlabel('Δ log loss vs ERM')
panel(f,'e','Development adjudication'); rank=p.groupby('family').ll.mean().sort_values(); top=rank.head(12); f.barh(range(len(top)),top,color=[colors.get(k,'#9aa5b1') for k in top.index]); f.set_yticks(range(len(top)),[names.get(k,k.replace('64_deepset_','DS64 ').replace('32_deepset_','DS32 ')) for k in top.index],fontsize=6); f.invert_yaxis(); f.set_xlabel('Mean log loss'); f.set_xlim(.29,.37); fig.suptitle('Source-development learning landscape | 170 fitted instances',fontsize=13,fontweight='bold'); save(fig,'02_Development')
s=D['source'].query("mode=='raw'"); x=D['external'].query("mode=='raw'"); fig,axs=plt.subplots(2,3,figsize=(12,7.4),layout='constrained');
for i,k in enumerate(['random','soft','sector']):
 ax=axs[0,i]; panel(ax,'abc'[i],k.capitalize()+' removal — source holdout');
 for j,m in enumerate(sel):
  g=s[(s.family==m)&(s.mechanism==k)].groupby('rate').auc.agg(['mean','min','max']); ax.plot(g.index,g['mean'],marker=markers[j],color=colors[m],label=names[m]); ax.fill_between(g.index.to_numpy(),g['min'].to_numpy(),g['max'].to_numpy(),color=colors[m],alpha=.10)
 ax.set(xlabel='Removal severity',ylabel='AUROC'); ax.grid(alpha=.15)
axs[0,0].legend(frameon=False)
a=axs[1,0];panel(a,'d','Source holdout log loss'); mat=s[s.family.isin(sel)].groupby(['family','mechanism','rate']).ll.mean().unstack(['mechanism','rate']).loc[sel]; mat.index=[names[k] for k in mat.index]; mat.columns=[f'{k[0][0].upper()}{k[1]:g}' for k in mat.columns]; im=a.imshow(mat,aspect='auto',cmap='magma'); a.set_xticks(range(15),mat.columns,rotation=60,fontsize=6); a.set_yticks(range(4),mat.index); fig.colorbar(im,ax=a,shrink=.7)
a=axs[1,1];panel(a,'e','Exploratory selective prediction (M4E)'); q=D['selective']; q=q[(q.kind=='sector')&(q.rate==.5)];
for k,g in q.groupby('method'):
 if k in ['single_confidence','ensemble_confidence','min_confidence','penalty_2'] or '2.0' in k:
  h=g.groupby('coverage').risk.mean(); a.plot(h.index,h,marker='o',label=k.replace('_',' '))
a.set(xlabel='Retained coverage',ylabel='Classification risk'); a.legend(frameon=False,fontsize=6)
a=axs[1,2];panel(a,'f','Consistency effect — source holdout'); piv=s[s.family.isin([sel[0],'64_deepset_consistency_1.0'])].pivot(index=['seed','mechanism','rate'],columns='family',values='ll'); v=(piv['64_deepset_consistency_1.0']-piv[sel[0]]).rename('delta').reset_index();
for k,g in v.groupby('mechanism'):
 h=g.groupby('rate').delta.mean(); a.plot(h.index,h,marker='o',label=k)
a.axhline(0,c='gray',ls='--'); a.set(xlabel='Removal severity',ylabel='Δ log loss vs ERM'); a.legend(frameon=False); fig.suptitle('Observation-dependent robustness | bands: fitted-seed range',fontsize=13,fontweight='bold');save(fig,'03_Robustness')
fig,axs=plt.subplots(2,3,figsize=(12,7.6),layout='constrained'); fam=list(colors); clean=lambda d:d[d.rate==0].groupby('family')[['auc','ll']].mean().loc[fam]; sc,xc=clean(s),clean(x)
for i,metric in enumerate(['auc','ll']):
 a=axs[0,i];panel(a,'ab'[i], 'Clean '+('AUROC' if metric=='auc' else 'log loss')); y=np.arange(len(fam)); a.hlines(y,sc[metric],xc[metric],color='#b0b7bf'); a.scatter(sc[metric],y,label='Source',marker='o',c='#64748B');a.scatter(xc[metric],y,label='External',marker='D',c='#0072B2');a.set_yticks(y,[names[k] for k in fam]);a.invert_yaxis();a.legend(frameon=False);a.set_xlabel(metric.upper() if metric=='auc' else 'Log loss')
a=axs[0,2];panel(a,'c','External log loss by condition'); mat=x.groupby(['family','mechanism','rate']).ll.mean().unstack(['mechanism','rate']).loc[fam]; im=a.imshow(mat,aspect='auto',cmap='magma');a.set_yticks(range(10),[names[k] for k in fam]);a.set_xticks(range(15),[f'{k[0][0].upper()}{k[1]:g}' for k in mat.columns],rotation=60,fontsize=6);fig.colorbar(im,ax=a,shrink=.7)
a=axs[1,0];panel(a,'d','Clean log-loss rank transfer'); sr=sc.ll.rank(); xr=xc.ll.rank();
for k in fam:a.plot([0,1],[sr[k],xr[k]],marker='o',color=colors[k]);a.text(1.04,xr[k],names[k],fontsize=6,va='center')
a.set(xlim=(-.15,1.7),xticks=[0,1],xticklabels=['Source','External'],ylabel='Rank (1 = lowest loss)');a.invert_yaxis()
a=axs[1,1];panel(a,'e','External discrimination–loss landscape');
for k in fam:a.scatter(xc.loc[k,'auc'],xc.loc[k,'ll'],c=colors[k],s=35,label=names[k]);
a.set(xlabel='Clean AUROC',ylabel='Clean log loss');a.grid(alpha=.15);a.legend(frameon=False,fontsize=6,ncol=2);axs[1,2].axis('off');axs[1,2].text(.05,.85,'Evaluation design',fontweight='bold',fontsize=11);axs[1,2].text(.05,.73,'12,000 reserved source jets\n161,447 external simulated jets\n10 configurations × 5 fitted seeds\nRaw probabilities; no target fitting\n\nClean = mean of equivalent zero-removal\nconditions. Heatmap retains all 15 conditions.',va='top',linespacing=1.6,fontsize=9);fig.suptitle('Frozen cross-corpus generalization',fontsize=13,fontweight='bold');save(fig,'04_Generalization')
