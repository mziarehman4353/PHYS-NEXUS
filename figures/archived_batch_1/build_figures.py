import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from pathlib import Path
import numpy as np
P=Path(__file__).parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'svg.fonttype':'none','pdf.fonttype':42})
navy='#17324D'; blue='#0072B2'; orange='#E69F00'; green='#009E73'; purple='#CC79A7'; red='#D55E00'; gray='#64748B'; pale='#F1F5F9'
def panel(ax,letter,title):
 ax.set(xlim=(0,10),ylim=(0,7));ax.axis('off');ax.text(0,7.05,letter,weight='bold',size=12,color=navy);ax.text(.65,7.05,title,weight='bold',size=9,color=navy);ax.plot([0,10],[6.7,6.7],color='#CBD5E1',lw=.7)
def box(ax,x,y,w,h,t,c=blue,fs=8):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.06,rounding_size=.12',fc=c+'12',ec=c,lw=.9));ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,color=navy)
def arrow(ax,x,y,X,Y): ax.add_patch(FancyArrowPatch((x,y),(X,Y),arrowstyle='-|>',mutation_scale=9,color=gray,lw=.9))
def chain(ax,items):
 for i,(t,c) in enumerate(items):
  y=5.45-i*1.35;box(ax,1,y,8,.9,t,c)
  if i:arrow(ax,5,y+1.35,5,y+.9)
def note(ax,t):ax.text(5,.15,t,ha='center',va='bottom',fontsize=7,color=gray)
def save(fig,name):
 for ext in ['pdf','svg','png','tiff']:
  kw={'dpi':600} if ext in ['png','tiff'] else {}
  if ext=='tiff':kw['pil_kwargs']={'compression':'tiff_lzw'}
  fig.savefig(P/(name+'.'+ext),facecolor='white',**kw)
 plt.close(fig)
def layout(n,title):
 fig,axs=plt.subplots(2,3,figsize=(11.4,7.5));fig.subplots_adjust(left=.035,right=.975,bottom=.045,top=.88,wspace=.23,hspace=.35);fig.text(.035,.955,title,fontsize=16,weight='bold',color=navy);fig.text(.035,.92,'PHYS-NEXUS  /  Phase I  •  controlled simulated-jet classification',fontsize=9,color=gray);return fig,axs.ravel()
fig,a=layout(5,'Scientific framework and research design')
panel(a[0],'a','Observation representation');rng=np.random.default_rng(42); xy=rng.uniform([.8,2.4],[4.2,5.8],(22,2));
for i,(x,y) in enumerate(xy):a[0].add_patch(Circle((x,y),.08+.09*(i%3),fc=blue,alpha=.65));a[0].add_patch(Circle((x+5,y),.08+.09*(i%3),fc=blue if i%3 else 'white',ec=blue,alpha=.65))
arrow(a[0],4.4,4.1,5.5,4.1);a[0].text(2.5,1.8,'Original jet',ha='center');a[0].text(7.5,1.8,'Incomplete view',ha='center');note(a[0],'Schematic particles; random, soft or sector removal')
panel(a[1],'b','Source population');chain(a[1],[('TopTagging training • 1,211,000',blue),('Quarantine + historical exclusion',gray),('Frozen source • 60,000',green),('Development 36k | calibration 12k | holdout 12k',blue)])
panel(a[2],'c','Learning pathways');box(a[2],.5,5.4,9, .8,'Shared four training-view types',gray);arrow(a[2],5,5.4,2.5,4.5);arrow(a[2],5,5.4,7.5,4.5);box(a[2],.4,3.2,4.2,1.3,'Classical\nLR / HGB',orange);box(a[2],5.4,3.2,4.2,1.3,'Neural\nDeepSet / attention',blue);arrow(a[2],2.5,3.2,5,2.3);arrow(a[2],7.5,3.2,5,2.3);box(a[2],1,1.2,8,1.1,'170 fitted development configurations\n10 retained families × 5 seeds',green)
panel(a[3],'d','Frozen cross-corpus evaluation');chain(a[3],[('Original development checkpoints',blue),('Source-only Platt calibration',purple),('HLS4ML • 161,447 binary jets',green),('15 conditions × raw / calibrated probabilities',gray)])
panel(a[4],'e','Multidimensional assessment');box(a[4],.5,4.7,4.3,1.4,'Discrimination\nAUROC • AP',blue);box(a[4],5.2,4.7,4.3,1.4,'Probability quality\nLog loss • Brier',orange);arrow(a[4],2.65,4.7,5,3.5);arrow(a[4],7.35,4.7,5,3.5);box(a[4],1,2.3,8,1.2,'Matched contrasts + paired bootstrap',green);arrow(a[4],5,2.3,5,1.5);box(a[4],1, .5,8,1,'Aggregation sensitivity + claim boundaries',gray)
a[5].axis('off');a[5].text(.05,.75,'Scientific question',transform=a[5].transAxes,weight='bold',color=navy,size=12);a[5].text(.05,.58,'Does better class ranking preserve\nprobabilistic predictive quality\nunder cross-corpus shift?',transform=a[5].transAxes,size=11,color=navy,va='top');a[5].text(.05,.15,'Scope: simulated jets, not detector validation.',transform=a[5].transAxes,size=8,color=gray)
save(fig,'Fig_01_Framework')
fig,a=layout(6,'Particle-learning architectures and optimization')
panel(a[0],'a','Shared constituent encoder');chain(a[0],[('30 × 4 four-vectors; padding mask',blue),('Signed log(1 + |x|) transform',gray),('Linear → LayerNorm → GELU → Linear → GELU',blue),('Masked mean + max pooling (2w)',green)]);note(a[0],'Latent widths w = 32 or 64')
panel(a[1],'b','Attention and hybrid prediction');chain(a[1],[('Encoded constituent tokens',blue),('Optional 4-head self-attention + residual norm',purple),('Masked mean / max + 7 kinematic summaries',green),('Linear → GELU → scalar logit → sigmoid',blue)])
panel(a[2],'c','Classical kinematic pathway');box(a[2],.6,3.1,8.8,3,'Multiplicity • total energy\nScalar transverse momentum • invariant mass\nMaximum transverse momentum\nVector transverse momentum • |total pz|',gray);arrow(a[2],5,3.1,5,2.4);box(a[2],.6,1,4.1,1.3,'Logistic regression\nC = 0.1, 1, 10',orange);box(a[2],5.3,1,4.1,1.3,'Histogram boosting\n7, 15, 31 leaves',red);note(a[2],'Log1p summaries; source-fitted scaling')
panel(a[3],'d','ERM and consistency');box(a[3],.5,5.1,9,1,'Four views → four logits per event',blue);arrow(a[3],5,5.1,5,4.3);box(a[3],.5,3.1,9,1.2,r'ERM: $L=\mathrm{mean}(\ell_{iv})$',orange);arrow(a[3],5,3.1,5,2.3);box(a[3],.5,1,9,1.3,r'Consistency: $L+\lambda\,\mathrm{mean}_i\,\mathrm{Var}_v(p_{iv})$',blue);note(a[3],'Same four labelled views for both objectives')
panel(a[4],'e','Worst-view and upper-tail');box(a[4],.5,5.1,9,1,'Four per-event binary cross-entropy losses',gray);arrow(a[4],5,5.1,5,4.3);box(a[4],.5,3.1,9,1.2,r'Worst-view: $\mathrm{mean}_i\log[\frac{1}{4}\sum_v e^{\ell_{iv}}]$',purple);arrow(a[4],5,3.1,5,2.3);box(a[4],.5,1,9,1.3,r'Upper-tail: $(1-\lambda)L+\lambda L_{\mathrm{top2}}$',blue);note(a[4],'Top two losses among four views, per event')
panel(a[5],'f','Alternative learning schedules');a[5].text(.5,5.8,'SSL',weight='bold',color=green);box(a[5],.5,4.5,3,1,'100 steps\nReconstruction',green);box(a[5],3.7,4.5,5.8,1,'200 steps\nClassification',blue);a[5].text(.5,3.6,'Semi-supervised',weight='bold',color=purple);box(a[5],.5,2.3,3,1,'100 steps\nClassification',blue);box(a[5],3.7,2.3,5.8,1,'200 steps\nClass + pseudo-label loss',purple);note(a[5],'300 steps • batch 128 • AdamW 0.001 • 25% labels')
save(fig,'Fig_08_Architectures')
fig,a=layout(5,'Experimental integrity and reproducibility')
panel(a[0],'a','Data provenance');chain(a[0],[('Zenodo 2603256 / 3601436',blue),('Archive identity + integrity receipts',gray),('HDF5 schema and feature mapping',purple),('Canonical E, px, py, pz; top 30 by pT',green)])
panel(a[1],'b','Duplicate quarantine');box(a[1],.5,5.1,4.3,1.1,'Train\n1,211,000',blue);box(a[1],5.2,5.1,4.3,1.1,'Validation\n403,000',blue);arrow(a[1],2.65,5.1,2.65,4.2);arrow(a[1],7.35,5.1,7.35,4.2);box(a[1],.5,3.1,4.3,1.1,'Exclude 19,418',red);box(a[1],5.2,3.1,4.3,1.1,'Exclude 6,320',red);arrow(a[1],2.65,3.1,2.65,2.2);arrow(a[1],7.35,3.1,7.35,2.2);box(a[1],.5,1.1,4.3,1.1,'Retain 1,191,582',green);box(a[1],5.2,1.1,4.3,1.1,'Retain 396,680',green);note(a[1],'Complete duplicate groups removed')
panel(a[2],'c','Four-vector integrity');box(a[2],.5,5,9,1.1,r'$d=\max(0,|\mathbf{p}|^2-E^2)/\max(E^2+|\mathbf{p}|^2,\epsilon)$',blue);box(a[2],.5,3.2,9,1.1,'HLS4ML: 682 constituents above 10⁻⁷\nTopTagging train: 2,828 above 10⁻⁷',gray);box(a[2],.5,1.4,9,1.1,'Neither corpus exceeds 10⁻⁶\nNo retrospective mass-shell correction',green);note(a[2],'Numerical diagnostic, not proof of physical validity')
panel(a[3],'d','Population separation');chain(a[3],[('240,000 historical IDs excluded',red),('60,000 fresh source observations',blue),('28,800 train / 7,200 internal validation',blue),('12,000 calibration / 12,000 source holdout',green)]);note(a[3],'External 161,447 jets remain separate')
panel(a[4],'e','Checkpoint and metric verification');chain(a[4],[('50 original checkpoint identities',blue),('Development prediction replay ≤ 10⁻⁶',purple),('750 external prediction files',green),('1,500 conditions × 4 metrics = 6,000 checks',gray)]);note(a[4],'Full external replay reported by Colab audit')
a[5].axis('off');a[5].text(.05,.8,'Evidence boundaries',transform=a[5].transAxes,weight='bold',size=12,color=navy);a[5].text(.05,.64,'Exact representation matching ≠\nindependent simulation ancestry.\n\nMetric replay ≠ independent retraining.\n\nSynthetic removal ≠ detector simulation.',transform=a[5].transAxes,va='top',size=9,color=navy)
save(fig,'Fig_09_Integrity')
