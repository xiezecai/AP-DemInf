"""Run from paper/ with Python >=3.10 and NumPy. No checkpoints or simulator needed."""
from pathlib import Path
import os,json,csv,statistics as st,itertools as it
root=Path('../results/ap_suite_v1')
def read(p):
    return list(csv.DictReader(p.open()))
def save(name,rows):
    with open(name+'.csv','w') as out:
        w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
manifest=json.load(open(root/'manifest.json'))
rank={};labels={};rates={};audit=[]
for row in read(root/'per_seed.csv'):
    g=row['group']; t,h,a=g.split('_');s=int(row['seed'])
    d=Path('..')/manifest['seed1'][g] if s==1 else root/f'{s}_{g}'
    scores=read(d/'scores'/f'{t}_mh.csv')
    q={int(x['episode']):float(x['quality']) for x in scores}
    assert labels.setdefault(t,q)==q and len(q)==270
    r=sorted(q,key=dict((int(x['episode']),float(x['score'])) for x in scores).get,reverse=True)
    keep={int(x['episode']) for x in read(d/'selection.csv') if float(x['selected'])}
    assert set(r[:135])==keep, d
    rank[t,h,a,s]=r
    ev=json.load(open(d/'eval_results.json'))['trials']
    k=sum(x['success'] for x in ev)
    rates[t,h,a,s]=k/2
    corr=st.correlation([float(x['score']) for x in scores],list(q.values()))
    assert len(ev)==200 and k==int(row['successes']) and abs(corr-float(row['pearson']))<1e-5
    assert abs(st.mean(q[i] for i in keep)-float(row['quality']))<1e-5
    audit.append(dict(group=g,seed=s,wins=k,pearson=corr,path=str(d)))
save('verified',audit)
swaps=[];stability=[]
for t,h in it.product(['can','square'],'14'):
    q=labels[t]
    for m in [54,81,108,135,162,189,216]:
        for s in (1,2,3):
            b,a=[set(rank[t,h,v,s][:m]) for v in ('base','aux')]
            swaps.append(dict(task=t,H=h,n=m,seed=s,replaced=len(a-b),net_quality=sum(q[i] for i in a)-sum(q[i] for i in b),entered=sorted(a-b),exited=sorted(b-a)))
        if m==135:
            for v in ['base','aux']:
                for i,j in it.combinations([1,2,3],2):
                    b,a=[set(rank[t,h,v,s][:m]) for s in (i,j)]
                    stability.append(dict(task=t,H=h,variant=v,i=i,j=j,replaced=len(a-b)))
            print(t,h,[(x['replaced'],x['net_quality']) for x in swaps[-3:]], [x['replaced'] for x in stability[-6:]])
    print([round(st.mean(x['net_quality']/m for x in swaps if x['task']==t and x['H']==h and x['n']==m),3) for m in range(54,217,27)])
save('swaps',swaps);save('stability',stability)
import numpy as np
res=[]; rng=np.random.default_rng(42)
for t,h in it.product(['can','square'],'14'):
    preds=[]
    for a in ['base','aux']:
        path=root/'probes'/f'{t}_{h}_{a}'
        full=Path(os.getenv("AP_FEATURES","../DIdata/runs/ap_suite_v1/probes"))/path.name/"features.npz"
        saved=Path("ols")/(path.name+".json")
        if full.exists():
            z=np.load(full)
            def mat(split):
                x=z[split+'_z'].astype(float)
                return np.c_[(x-z['mu'])/z['std'],np.ones(len(x))]
            w=np.linalg.lstsq(mat('train'),z['train_y'],rcond=None)[0]
            err=np.square(mat('val')@w-z['val_y']).mean(1)
            ids=np.unique(z['val_ids']);assert len(ids)==30
            if a=='base': ref=[z[k] for k in ('train_y','train_ids','val_y','val_ids')]
            else:
                for k,x in zip(('train_y','train_ids','val_y','val_ids'),ref):assert np.array_equal(z[k],x)
            lin=[err[z['val_ids']==i].mean() for i in ids]
            saved.parent.mkdir(exist_ok=True)
            saved.write_text(json.dumps({str(i):e for i,e in zip(ids,lin)},indent=2))
        else:
            held=json.loads(saved.read_text())
            ids=sorted(map(int,held))
            lin=[held[str(i)] for i in ids]
        if a=='base':base_ids=list(ids)
        else:assert list(ids)==base_ids
        r=json.load(open(path/'results.json'))
        mlp=[np.mean([v['per_episode'][str(i)] for v in r.values()]) for i in ids]
        preds.append(np.array([lin,mlp]))
    for j,name in enumerate(['OLS','MLP']):
        b,a=[x[j] for x in preds];d=a-b
        lo,hi=np.quantile(rng.choice(d,(10000,30)).mean(1),[.025,.975])
        print(t,h,name,np.round([b.mean(),a.mean(),lo,hi],4),(d<0).sum())
        res.append(dict(task=t,H=h,probe=name,base=b.mean(),aux=a.mean(),delta=d.mean(),low=lo,high=hi,improved=(d<0).sum()))
save('probes',res)
