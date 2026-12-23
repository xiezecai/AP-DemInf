import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Polygon
import numpy as np,csv
from pathlib import Path
ink='#142338'; blue='#b3c8eb'; peach='#fac9a5'; pale='#c6ede0'; green='#007857'; orange='#dc651b'; cobalt='#2955ba'
mpl.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','pdf.fonttype':42,'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':ink})
def canvas(h):
    global fig,a
    fig=plt.figure(figsize=(7,h/72));a=fig.add_axes([0,0,1,1]);a.set(xlim=(0,504),ylim=(0,h));a.axis('off')
def txt(x,y,s,c=ink,b=False,f=9,ha='center'):
    a.text(x,y,s,ha=ha,va='center',fontsize=f,color=c,weight='bold' if b else 'normal',linespacing=1.05)
def line(p,c=ink,d='-',lw=.8):
    a.plot(*zip(*p),lw=lw,c=c,ls=d)
def arrow(x,y,X,Y,c=ink):
    a.annotate('',(X,Y),(x,y),arrowprops=dict(arrowstyle='-|>',shrinkA=0,shrinkB=0,lw=.95,color=c,mutation_scale=8))
def wedge(x,y,s,fc=blue,w=51,h=38,rev=False):
    k=h*.5;l=h*.29
    if rev:k,l=l,k
    a.add_patch(Polygon([(x-w/2,y-k),(x+w/2,y-l),(x+w/2,y+l),(x-w/2,y+k)],fc=fc))
    txt(x,y,s,f=8.7)
def vec(x,y,n=6,fc=blue,hh=25):
    for j in range(n):
        a.add_patch(Rectangle((x-4,y-hh/2+j*hh/n),8,hh/n-.35,fc=fc,ec='white',lw=.35))
def save(n):
    fig.savefig(n+'.pdf',dpi=460);plt.close(fig)
canvas(163)
a.imshow(plt.imread('deminf-detail.png'),extent=(0,173,8,147),aspect='auto',interpolation='none')
txt(2,157,'(a)  DemInf',b=True,f=10,ha='left')
txt(218,157,'(b)  State embedding during training',b=True,f=10,ha='left')
a.add_patch(Rectangle((117,13),42,62,fc='none',ec=green,lw=1,ls='--'))
for y,Y in [(75,147),(13,4)]:line([(159,y),(209,Y)],green,'--',.7)
line([(209,147),(209,4)],green)
txt(219,138,'Single state',b=True,ha='left')
txt(219,79,'Four states',green,True,ha='left')
txt(276,79,'+ action prediction',green,True,ha='left')
line([(218,91),(502,91)],'#b7c5d0',':')
for y,new in [(113,False),(52,True)]:
    if new:
        for j,t in enumerate(['t-3','t-2','t-1','t']):
            vec(224+15*j,y,5,pale,21);txt(224+15*j,y-18,'$s_{'+t+'}$',f=8)
    else:
        vec(268,y,5,blue,21);txt(253,y,r'$s_t$',f=11)
    arrow(276,y,291,y);wedge(317,y,'Encoder',w=48,h=35)
    arrow(343,y,359,y);vec(365,y);txt(365,y+19,r'$q_\phi$',f=10)
    arrow(372,y,395,y)
    txt(449,y,'Reconstruct '+(r'$s_{t-3:t}$' if new else r'$s_t$')+'\n'+r'$+\ \beta\,\mathrm{KL}$',f=9.4)
line([(365,39),(365,15)],green);arrow(365,15,395,15,green)
txt(449,15,r'Predict $a_t$ from $\mu_s$',green,True,10)
save('comparison')
canvas(182)
txt(1,174,'(a)  State VAE training',b=True,f=10,ha='left')
txt(353,174,'(b)  Offline scoring',b=True,f=10,ha='left')
line([(344,178),(344,5)],'#a8b6c4','--')
for j,t in enumerate(['t-3','t-2','t-1','t']):
    vec(10+j*16,120,6,pale,30);txt(10+j*16,142,'$s_{'+t+'}$',f=8.5)
txt(34,94,'Stack 4 frames',green,True,8.6)
arrow(62,120,75,120);wedge(101,120,'State\nencoder',h=51)
txt(101,86,'512, 512',f=8.5)
arrow(128,120,144,120)
vec(151,120,12,blue,38);vec(164,120,12,'#e0e7f2',38)
txt(157,149,r'$\mu_s,\ \log\sigma_s^2$',f=10)
arrow(171,120,192,120);txt(205,120,r'$z_s$',f=12);txt(204,143,'Sample',f=8.4)
arrow(216,120,230,120);wedge(256,120,'State\ndecoder',rev=True,h=51)
arrow(283,120,298,120)
txt(318,120,r'$\hat x_t^{4}$',f=12);txt(317,96,r'$\mathcal{L}_{\rm rec}$',f=11)
line([(164,100),(164,83),(173,83)],ink);txt(192,83,r'$\mathcal{L}_{\rm KL}$',f=10)
line([(151,100),(151,53)],green);arrow(151,53,191,53,green)
txt(118,62,r'Mean $\mu_s$ only',green,True,8.8)
a.add_patch(Rectangle((192,40),83,26,ec='none',fc=pale))
txt(234,53,'Action predictor\n12 → 128 → 7'.replace('→',r'$\to$'),green,True,8.8)
arrow(276,53,299,53,green);txt(317,53,r'$\hat a_t$',green,f=12)
txt(317,31,r'$\mathcal{L}_{\rm act}$',green,f=10)
txt(4,53,'Training only',green,True,9,ha='left')
line([(2,24),(338,24)],'#c4cbd5')
txt(171,11,r'$\mathcal{L}_{\rm rec}+0.05\,\mathcal{L}_{\rm KL}+\lambda\,\mathcal{L}_{\rm act}\qquad(\lambda=1)$',f=11)
for x,col,lab,n in [(385,blue,'State',12),(470,peach,'Action',6)]:
    txt(x,148,lab+' mean',b=True);vec(x-12,119,n,col,30);txt(x+8,119,str(n)+'-D')
    line([(x-12,103),(x-12,92),(416,92)])
arrow(416,92,416,81);txt(416,73,'KSG scores',b=True)
arrow(416,64,416,51);txt(416,43,'Trajectory average')
arrow(416,34,416,21);txt(416,12,'Top 135 of 270',b=True)
save('architecture')
def rows(p):return list(csv.DictReader(open(p)))
data=rows('../results/ap_suite_v1/per_seed.csv')
def series(t,h,v):
    return np.array([100*float(r['rate']) for r in data if r['group']==f'{t}_{h}_{v}'])
fig,axs=plt.subplots(1,3,figsize=(7,1.96))
fig.subplots_adjust(left=.065,right=.98,top=.85,bottom=.27,wspace=.39)
for ax,t in zip(axs,['can','square']):
    for j,h in enumerate((1,4)):
        x=np.array([0,1])+j*2.4
        p=np.stack([series(t,h,v) for v in ['base','aux']])
        for k in range(3):
            ax.plot(x,p[:,k],color='#9caabb',lw=.8,marker='o',mfc='white',ms=3)
        ax.plot(x,p.mean(1),color=ink,lw=1.4)
        for i,c in enumerate([cobalt,orange]):
            ax.scatter(x[i],p[i].mean(),color=c,s=24,zorder=5)
    ax.set(xticks=[0,1,2.4,3.4],xticklabels=['H1','H1+','H4','H4+'],ylim=(53,79) if t=='can' else (14,28),xlim=(-.45,3.85))
    ax.set_title(t.title()+' MH',fontsize=10,weight='bold')
    ax.grid(axis='y',ls=':',lw=.55)
axs[0].set_ylabel('BC success (%)')
ax=axs[-1];ax.axvline(0,lw=.7,color=ink,ls='--')
for i,(t,h) in enumerate([('can',1),('can',4),('square',1),('square',4)]):
    d=series(t,h,'aux')-series(t,h,'base')
    ax.plot([min(d),max(d)],[3-i]*2,lw=1,c='#8994a1')
    ax.scatter(d,[3-i]*3,c='white',edgecolors=ink,s=14,zorder=3,lw=.8)
    ax.scatter(d.mean(),3-i,c=orange,s=23,marker='D',zorder=4)
ax.set(yticks=range(4),yticklabels=['Square H4','Square H1','Can H4','Can H1'],xticks=[-8,-4,0,4,8,12],ylim=(-.5,3.5),xlim=(-9,13))
ax.set_title('Paired change (pp)',fontsize=10,weight='bold')
fig.text(.5,.022,'Gray lines pair training seeds.   Blue and orange mark means without and with the head.   Diamonds mark mean changes.',ha='center',fontsize=8.2)
save('success')
verified=rows('verified.csv')
fig,axs=plt.subplots(1,3,figsize=(7,2.23))
fig.subplots_adjust(left=.081,right=.98,top=.845,bottom=.305,wspace=.33)
x=np.arange(244);m=270-x
output=[]
for ax,t in zip(axs,['can','square']):
    for h,v,c,label,ls in [(1,'base',cobalt,'H1','-'),(4,'base','#8b52ac','H4','--'),(4,'aux',orange,'H4+','-')]:
        curves=[]
        for r in verified:
            if r['group']!=f'{t}_{h}_{v}':continue
            sc=rows(Path(r['path'])/'scores'/f'{t}_mh.csv')
            q=np.array([float(i['quality']) for i in sorted(sc,key=lambda i:-float(i['score']))])
            curves.append(q.cumsum()[m-1]/m)
        mu=np.mean(curves,0);sd=np.std(curves,0,ddof=1)
        for xx,yy,ss in zip(x,mu,sd):output.append([t,label,xx,yy,ss])
        ax.fill_between(x,mu-sd,mu+sd,color=c,alpha=.13,lw=0)
        ax.plot(x,mu,color=c,lw=1.18,ls=ls,label=label)
        ax.plot(135,mu[135],'o',color=c,ms=3)
    ax.plot(x,np.sort(q)[::-1].cumsum()[m-1]/m,color='#464d55',ls='--',lw=.75,label='Oracle')
    ax.axhline(q.mean(),color='#8994a1',ls=':',lw=1.05,label='Random (expected)')
    ax.axvline(135,color='#576573',ls=':',lw=.8)
    ax.set(xlim=(0,243),xticks=[0,75,135,210],ylim=(1.92,3.05),yticks=[2,2.25,2.5,2.75,3],xlabel='Trajectories filtered')
    ax.set_title(t.title()+' MH',fontsize=10,weight='bold')
axs[0].set_ylabel('Mean quality retained')
ax=axs[2]
for t,c,mk in [('can',green,'o'),('square','#ac385d','s')]:
    vals=np.array([r[3] for r in output if r[:2]==[t,'H4+']])-np.array([r[3] for r in output if r[:2]==[t,'H4']])
    ax.plot(x,vals,c=c,lw=1.1,label=t.title(),marker=mk,markevery=[135],ms=4,ls='-' if t=='can' else '--')
ax.axhline(0,c=ink,lw=.65);ax.axvline(135,c=ink,lw=.8,ls=':')
ax.set(xlim=(0,243),xticks=[0,75,135,210],xlabel='Trajectories filtered')
ax.set_title('H4+ minus H4',fontsize=10,weight='bold')
ax.legend(loc='upper left',frameon=False,fontsize=8,handlelength=1.4,borderpad=.05,labelspacing=.1)
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False,fontsize=8.5,borderaxespad=.05)
save('retention')
with open('curves.csv','w') as f:
    w=csv.writer(f);w.writerow(['task','method','filtered','mean','sample_sd']);w.writerows(output)
