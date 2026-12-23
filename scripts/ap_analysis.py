"""Summaries for frozen probes, paired training seeds and lambda sensitivity."""
import sys,json,csv,pickle
from pathlib import Path
import numpy as np
from scipy.stats import t
import matplotlib.pyplot as plt

o=Path('DIdata/runs/ap_suite_v1')
archive=sys.argv[1]=='archive'
if archive:
    o=Path('results/ap_suite_v1')
dest=Path('recomputed') if archive else o
dest.mkdir(exist_ok=True)
m=json.loads((o/'manifest.json').read_text())
def read(p):
    return json.loads(p.read_text())

def save(name,rows):
    with (dest/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (dest/(name+'.json')).write_text(json.dumps(rows,indent=2,allow_nan=False))

def probe(p):
    return [v['mse'] for v in read(p/'results.json').values()]

def figure(name):
    plt.tight_layout()
    for ext in ('png','pdf'):
        plt.savefig(dest/(name+'.'+ext),dpi=200,bbox_inches='tight')
    plt.close()

if sys.argv[1]=='square':
    rows=[]
    for g in m['seed1']:
        x=probe(o/'probes'/g)
        rows.append(dict(group=g,mean=np.mean(x),sd=np.std(x,ddof=1),seed1=x[0],seed2=x[1],seed3=x[2]))
    save('probe_summary',rows)
    import ap_square
    sys.exit(0)

def metrics(p,task):
    ev=read(p/'eval_results.json')
    assert len(ev['trials'])==200 and ev['checkpoint']==100000
    wins=sum(int(v['success']) for v in ev['trials'])
    if archive:
        with (p/'scores'/(task+'_mh.csv')).open() as f:
            data=list(csv.DictReader(f))
        assert len(data)==270
        corr=np.corrcoef([[float(v[k]) for v in data] for k in ('score','quality')])[0,1]
        return dict(successes=wins,rate=wins/200,pearson=corr,quality=read(p/'selection.json')['quality_mean'])
    with (p/'scores'/(task+'_mh.pkl')).open('rb') as f:
        s=pickle.load(f)
    ids=sorted(s['ep_idx'])
    assert len(ids)==270
    corr=np.corrcoef([[s[k][i] for i in ids] for k in ('ep_idx','quality_by_ep_idx')])[0,1]
    return dict(successes=wins,rate=wins/200,pearson=corr,quality=read(p/'selection.json')['quality_mean'])

rows=[]
summary=[]
values={}
for g,p in m['seed1'].items():
    task,h,v=g.split('_')
    vals=[]
    for seed in (1,2,3):
        root=Path(p) if seed==1 else o/f'{seed}_{g}'
        scores=metrics(root,task)
        rows.append(dict(group=g,seed=seed,**scores))
        vals.append(scores)
    entry=dict(group=g)
    for k in ('rate','pearson','quality'):
        x=np.array([s[k] for s in vals])
        entry[k+'_mean']=x.mean()
        entry[k+'_sd']=x.std(ddof=1)
        values[g,k]=x
    summary.append(entry)
save('per_seed',rows)
save('mean_sd',summary)
effects=[]
pairs=['can_1','can_4','square_1','square_4']
for g in pairs:
    for k in ('rate','pearson','quality'):
        delta=values[g+'_aux',k]-values[g+'_base',k]
        margin=t.ppf(.975,2)*delta.std(ddof=1)/np.sqrt(3)
        effects.append(dict(group=g,metric=k,delta_mean=delta.mean(),seed1=delta[0],seed2=delta[1],
                            seed3=delta[2],ci95_low=delta.mean()-margin,ci95_high=delta.mean()+margin))
save('paired_seed_effects',effects)
fig,axes=plt.subplots(1,2,figsize=(10,4))
for ax,k,label in zip(axes,['rate','pearson'],['Success rate','Pearson r']):
    for j,v in enumerate(['base','aux']):
        a=np.array([values[g+'_'+v,k] for g in pairs])
        x=np.arange(4)+(j-.5)*.34
        ax.bar(x,a.mean(1),.32,yerr=a.std(1,ddof=1),capsize=3,label=['DemInf','AP-DemInf'][j],color=['#8294ad','#128476'][j])
        ax.scatter(np.repeat(x,3),a.ravel(),s=9,color='black')
    ax.set_xticks(range(4),['Can H1','Can H4','Square H1','Square H4'])
    ax.set_ylabel(label)
    ax.legend(fontsize=8)
fig.suptitle('Three training seeds | mean and sample SD')
figure('cross_task')
sweep=[]
for weight in m['lambdas']:
    p=Path(m['seed1']['can_1_aux']) if weight==1 else o/('1_can_1_w'+str(weight).replace('.','p'))
    with (p/'vae/val.csv').open() as f:
        last=list(csv.DictReader(f))[-1]
    assert int(float(last['step']))==50000
    x=probe(o/'probes/can_1_aux' if weight==1 else p/'probe')
    sweep.append(dict(weight=weight,**metrics(p,'can'),probe_mse=np.mean(x),probe_sd=np.std(x,ddof=1),
                      **{k:float(last['val/can_mh/'+k]) for k in ('state_recon','kl_loss','action_sse')}))
save('lambda_sweep',sweep)
fig,axes=plt.subplots(1,3,figsize=(10,3.6))
for ax,k in zip(axes,['rate','pearson','probe_mse']):
    ax.plot([str(row['weight']) for row in sweep],[row[k] for row in sweep],'o-',color='#128476')
    ax.set(xlabel='Auxiliary weight',ylabel=k)
fig.suptitle('Can H1 | training seed 1')
figure('lambda_sensitivity')
fig,ax=plt.subplots(figsize=(9,4))
pr=read(o/'probe_summary.json')
ax.bar(range(len(pr)),[v['mean'] for v in pr],yerr=[v['sd'] for v in pr],color=['#8294ad','#128476']*4)
ax.set_xticks(range(len(pr)),[v['group'] for v in pr],rotation=30,ha='right')
ax.set_ylabel('Validation MSE')
ax.set_title('Frozen encoders | three probe seeds, mean and sample SD')
figure('frozen_probes')
