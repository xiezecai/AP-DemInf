"""Run from paper/ after supplement.py. All inputs are in the archive."""
import csv,json,numpy as np,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
P=Path('appendix')
def read(s):return list(csv.DictReader(open(s)))
def table(name,rows):
 (P/(name+'.tex')).write_text('\n'.join(' & '.join(map(str,r))+r'\\' if isinstance(r,list) else r for r in rows)+'\n')
W=[0,.1,.5,1,2,5,10];T=['can','square']
r=read('evidence/per_seed.csv')
def get(t,w,k):
 a=[float(v[k]) for v in r if v['task']==t and float(v['weight'])==w]
 assert len(a)==3
 return np.array(a)
b=read('evidence/budget.csv');h=read('evidence/history.csv');m=read('../results/ap_suite_v1/per_seed.csv')
rows=[]
def record(t,H,w,n,a):
 assert len(a)==3
 a=np.array(a,dtype=int)
 rows.append([t.title(),H,w,n,*a,'%.2f'%(a.mean()/2),'%.2f'%(a.std(ddof=1)/2)])
for t in T:
 for v in ['base','aux']:
    record(t,1,int(v=='aux'),135,[a['successes'] for a in m if a['group']==t+'_1_'+v])
 for w in W:record(t,4,w,135,get(t,w,'wins'))
 rows.append(r'\midrule')
for j in [2,8]:
 for v in ['base','aux']:record('can',j,int(v=='aux'),135,[a['wins'] for a in h if a['group']==f'can_{j}_{v}'])
rows.append(r'\midrule')
for j,v in [(1,'base'),(4,'base'),(4,'aux')]:record('can',j,int(v=='aux'),54,[a['wins'] for a in b if a['group']==f'can_{j}_{v}' and a['n']=='54'])
assert sum(isinstance(x,list) for x in rows)==25
table('allseeds',rows)
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6})
def save(n):
 plt.savefig(P/(n+'.pdf'),dpi=320);plt.close()
blue='#215699';orange='#d8611e';green='#008270'
fig,axs=plt.subplots(1,2,figsize=(7,2.83))
fig.subplots_adjust(left=.04,right=.91,top=.88,bottom=.104,wspace=.06)
pairs=read('evidence/pairwise.csv')
sel=[]
for ax,t in zip(axs,T):
 mat=np.eye(7)
 for i,w in enumerate(W):
    for j,v in enumerate(W[:i]):
        a=[x for x in pairs if x['task']==t and float(x['weight_a'])==v and float(x['weight_b'])==w]
        assert len(a)==3 and all(abs(float(x['jaccard'])-(135-int(x['replaced']))/(135+int(x['replaced'])))<1e-8 for x in a)
        mat[i,j]=mat[j,i]=np.mean([float(x['jaccard']) for x in a])
    sel.append([t.title(),w]+['%.3f'%get(t,w,k).mean() for k in ('pearson','spearman','quality','jaccard_vs_0','jaccard_vs_1')]+['%.1f'%get(t,w,'replaced_vs_1').mean()])
 print(t,mat.min(),mat[-1,3])
 im=ax.imshow(mat,cmap='Blues',vmin=.65,vmax=1)
 for i,j in np.ndindex(mat.shape):ax.text(j,i,'%.2f'%mat[i,j],color='white' if mat[i,j]>.86 else '#102a46',va='center',ha='center',fontsize=8)
 ax.set_xticks(range(7),W);ax.set_yticks(range(7),W);ax.tick_params(length=0)
 ax.set_title(t.title()+' MH',weight='bold',fontsize=10)
fig.colorbar(im,cax=fig.add_axes([.92,.11,.014,.75]),ticks=[.65,.75,.85,.95,1])
save('overlap');table('selection',sel[:7]+[r'\midrule']+sel[7:])
fig,axs=plt.subplots(2,4,figsize=(7,3.22))
fig.subplots_adjust(left=.078,right=.982,top=.89,bottom=.19,hspace=.34,wspace=.38)
for i,t in enumerate(T):
 for j,k in enumerate(['rec','kl','aux','aux_share']):
    ax=axs[i,j]
    for split,c,label in [('train',blue,'Train'),('val',orange,'Validation')]:
        x=np.arange(int(k=='aux'),7)
        vals=np.array([get(t,W[l],split+'_'+k) for l in x])*(100 if j==3 else 1)
        y=vals.mean(1);sd=vals.std(1,ddof=1)
        ax.fill_between(x,y-sd,y+sd,color=c,lw=0,alpha=.15)
        ax.plot(x,y,'o-' if split=='train' else 's-',ms=2.9,lw=1.05,color=c,label=label)
    ax.set_xticks(range(7),W);ax.tick_params(labelsize=7.7,pad=2)
    ax.set_xlim(-.25,6.25);ax.grid(axis='y',alpha=.22,ls=':')
    if not i:ax.set_title(['Reconstruction','KL divergence','Action SSE','Action share (%)'][j],weight='bold',fontsize=9)
    if not j:ax.set_ylabel(t.title(),weight='bold')
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
save('loss')
probe=[]
for t in T:
 for k in ['ols','mlp']:
    a,b=[np.array([float(x[k]) for x in read('evidence/encoder_seeds.csv') if x['group']==t+'_4_'+v]) for v in ['base','aux']]
    probe.append([t.title(),k.upper()]+['%.3f'%x for x in a]+['%.3f'%x for x in b]+['%.1f'%((1-b.mean()/a.mean())*100)])
table('probes',probe)
d=np.load(P/'observations.npz')
fig,axs=plt.subplots(2,3,figsize=(7,3.58))
fig.subplots_adjust(left=.113,right=.91,top=.89,bottom=.142,wspace=.16,hspace=.44)
for i,t in enumerate(T):
 a=d[t+'_poses']
 for j,label in enumerate(['All 270','DemInf 135','Random 135']):
    ax=axs[i,j];z=a if not j else a[a[:,2+j]>0];assert len(z)==(135 if j else 270)
    im=ax.scatter(z[:,0]*1000,z[:,1]*1000,c=z[:,2],cmap='twilight_shifted',vmin=-np.pi,vmax=np.pi,s=7,linewidths=0)
    if j:ax.set_xlim(axs[i,0].get_xlim());ax.set_ylim(axs[i,0].get_ylim());ax.tick_params(labelleft=False)
    else:ax.set_ylabel(t.title()+'\n$y$ (mm)')
    ax.tick_params(labelsize=8,pad=2)
    if not i:ax.set_title(label,weight='bold',fontsize=10)
fig.colorbar(im,cax=fig.add_axes([.93,.145,.012,.74]),ticks=[-np.pi,0,np.pi]).ax.set_yticklabels(['−π','0','π'])
fig.text(.5,.016,'Initial object position $x$ (mm)',ha='center')
save('poses')
fig,axs=plt.subplots(4,5,figsize=(7,5.12))
fig.subplots_adjust(left=.112,right=.995,top=.9,bottom=.012,wspace=.035,hspace=.24)
for i,t in enumerate(T):
 for j,title in enumerate(['Before','Start','Middle','Last','After']):
    for k in range(2):
        ax=axs[i*2+k,j];ax.imshow(d[t+'_frames'][k,j],interpolation='none');ax.set_xticks([]);ax.set_yticks([])
        for sp in ax.spines.values():sp.set_visible(False)
        if k==0:ax.set_title((title+'\n' if not i else '')+'$t='+str(d[t+'_times'][j])+'$',fontsize=9,pad=2)
        if not j:ax.set_ylabel(t.title()+'\n'+['External','Wrist'][k],rotation=0,ha='right',va='center',labelpad=6,fontsize=9)
save('frames')
cov=[json.load(open('../results/coverage_selection_seed1/'+t+'/summary.json'))['results'] for t in T]
table('coverage',[[name]+['%.3f'%x[key][field] for x in cov for field in ('quality_mean','audit_mean_distance','audit_p95_distance')] for key,name in [('deminf','DemInf'),('random','Random'),('coverage','Coverage'),('quality_coverage','Coverage in top 203')]])
