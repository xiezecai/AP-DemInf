from ap_v3 import matrix,weights,out,table,probe_metrics,write
import numpy as np, csv,json,pickle,itertools
from pathlib import Path
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows={};sets={}
for x in matrix:
    t,s,w=x['task'],x['seed'],x['weight']
    d=Path(x['folder']);ck=Path(x['encoder']).parent
    ev=d/'eval_results.json'
    if not ev.exists():continue
    e=json.load(ev.open())
    if e['episodes']!=200:continue
    assert e['seed']==s and e['checkpoint']==100000 and e['horizon']==400
    assert [r['episode'] for r in e['trials']]==list(range(200))
    wins=sum(int(i['success']) for i in e['trials'])
    assert abs(wins/200-e['success_rate'])<1e-8
    c=json.load((ck/'config.json').open())
    assert c['dataloader']['n_obs']==4 and c['alg']['kwargs'].get('aux_weight',0)==w
    logs=list(csv.DictReader((ck/'val.csv').open()))
    z=logs[-1];assert int(z['step'])==50000
    r=dict(task=t,weight=w,seed=s,reused=x['reused'],wins=wins,success_pct=wins/2)
    for which,prefix in [('train','train/'),('val','val/'+t+'_mh/')]:
        rec=float(z[prefix+('state_recon' if w else 'recon_loss/total')])
        kl=float(z[prefix+'kl_loss'])
        aux=float(z[prefix+'action_sse']) if w else None
        a=w*(aux or 0)
        total=rec+.05*kl+a
        assert np.isclose(total,float(z[prefix+'loss']),rtol=.001),(d,total,z)
        for key,val in dict(rec=rec,kl=kl,aux=aux,rec_share=rec/total,kl_share=.05*kl/total,aux_share=a/total).items():r[which+'_'+key]=val
    pr=Path(x['probe'])
    info=json.load((pr/'results.json').open())
    assert len(info)==3 and all(len(v['per_episode'])==30 for v in info.values())
    r.update(probe_metrics(pr))
    sc=pickle.loads((d/'scores'/(t+'_mh.pkl')).read_bytes())
    ids=sorted(sc['ep_idx']);q=sc['quality_by_ep_idx'];scores=sc['ep_idx']
    selected=set(json.load((d/'selection.json').open())['selected'])
    assert len(ids)==270 and selected==set(sorted(ids,key=lambda i:(-scores[i],i))[:135])
    u=[scores[i] for i in ids];v=[q[i] for i in ids]
    r.update(pearson=float(np.corrcoef(u,v)[0,1]),spearman=float(spearmanr(u,v)[0]),quality=float(np.mean([q[i] for i in selected])))
    rows[t,w,s]=r;sets[t,w,s]=selected
pairs=[]
for (t,w,s),r in sorted(rows.items()):
    for a in [0,1]:
        r['gain_vs_'+str(a)+'_pp']=r['success_pct']-rows[t,a,s]['success_pct']
        b=sets[t,w,s];c=sets[t,a,s]
        r['replaced_vs_'+str(a)]=len(b-c);r['jaccard_vs_'+str(a)]=len(b&c)/len(b|c)
    for j in weights:
        if j<w and (t,j,s) in sets:
            b=sets[t,w,s];c=sets[t,j,s]
            pairs.append(dict(task=t,seed=s,weight_a=j,weight_b=w,replaced=len(b-c),jaccard=len(b&c)/len(b|c)))
table('pairwise',pairs);table('per_seed',[rows[k] for k in sorted(rows)])
groups={}
for t,w in itertools.product(['can','square'],weights):
    g=[rows[t,w,s] for s in [1,2,3] if (t,w,s) in rows]
    if len(g)!=3:continue
    rec=dict(task=t,weight=w)
    for k in list(g[0])[4:]:
        values=[x[k] for x in g]
        rec[k+'_mean']=float(np.mean(values)) if None not in values else None
        rec[k+'_sd']=float(np.std(values,ddof=1)) if None not in values else None
    groups[t,w]=rec
table('mean_sd',list(groups.values()))
print('Verified',len(rows),'of 42, complete groups',len(groups),flush=True)
write(out/'progress.json',dict(verified=len(rows),new=sum(not x['reused'] for x in rows.values()),total=42,complete_groups=len(groups)))
plt.rcParams.update({'font.family':'STIXGeneral','pdf.fonttype':42,'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6})
fig,axes=plt.subplots(2,4,figsize=(7,3.35))
fig.subplots_adjust(left=.087,right=.983,bottom=.19,top=.84,hspace=.35,wspace=.35)
for i,t in enumerate(['can','square']):
 for j,(k,title) in enumerate(zip(['val_rec','mlp','pearson','success_pct'],['(a) Validation recon.','(b) MLP probe MSE','(c) Pearson r','(d) BC success (%)'])):
    ax=axes[i,j];xx=np.arange(7)
    y=np.array([groups.get((t,w),{}).get(k+'_mean',np.nan) for w in weights])
    sd=np.array([groups.get((t,w),{}).get(k+'_sd',np.nan) for w in weights])
    ax.axhline(y[0],color='#6a707b',lw=.8,ls='--')
    ax.fill_between(xx,y-sd,y+sd,color='#5089cf',alpha=.22,lw=0)
    ax.plot(xx,y,'o-',color='#1c5994',ms=3,lw=1.15)
    ax.plot(3,y[3],'D',color='#d8621e',ms=4)
    ax.set_xticks(xx,labels=list(map(str,weights)));ax.tick_params(labelsize=7,length=2,pad=2)
    ax.set_xlim(-.28,6.28);ax.grid(axis='y',alpha=.25,ls=':')
    if not i:ax.set_title(title,fontsize=8.7,weight='bold')
    if not j:ax.set_ylabel(t.title(),weight='bold',fontsize=10)
fig.suptitle('Sensitivity to the Action Prediction Loss Weight',fontsize=10,weight='bold')
fig.text(.5,.035,'Auxiliary weight λ (categorical)      |      Mean ± 1 SD over 3 training seeds      |      Dashed: H4 without head      |      Diamond: λ = 1',ha='center')
if len(groups)==14 or '--preview' in __import__('sys').argv:
    stem='fig5' if len(groups)==14 else 'layout_test'
    fig.savefig(out/(stem+'.pdf'));fig.savefig(out/(stem+'.png'),dpi=300)
