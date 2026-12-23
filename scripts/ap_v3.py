import os,sys,json,subprocess,time,traceback,itertools
from datetime import datetime
from pathlib import Path
runs=Path('DIdata/runs')
old=runs/'ap_suite_v1'
out=runs/'ap_suite_v3'
m=json.loads((old/'manifest.json').read_text())
def status(msg):
    line=datetime.now().astimezone().isoformat()+' '+msg
    print(line,flush=True)
    (out/'status.txt').write_text(line)
def run(path,stage,script,*args,cpu=False):
    path.mkdir(parents=True,exist_ok=True)
    status(str(path.relative_to(out))+' '+stage)
    with (path/(stage+'.log')).open('a') as log:
        subprocess.run([sys.executable,'-u','scripts/'+script,*map(str,args)],stdout=log,stderr=log,check=True,
                       env=dict(os.environ,JAX_PLATFORMS='cpu' if cpu else 'cuda'))
def probe(tag,model,skip=3):
    seed,t,h,v=tag.split('_')
    dest=out/f'probes{skip}'/tag
    if not (dest/'results.json').exists():
        run(dest,'probe','ap_probe_v2.py',t,h,model,dest,skip,cpu=True)
    d=json.loads((dest/'results.json').read_text())
    assert len(d)==3 and all(len(v['per_episode'])==30 for v in d.values())
def prev(seed,key):
    return Path(m['seed1'][key]) if seed==1 else old/f'{seed}_{key}'
import csv, h5py, pickle, numpy as np, statistics, shutil
def write(p,d):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2))
    tmp.replace(p)
def table(name,rows):
    if rows:
        with (out/(name+'.csv')).open('w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def checkpoint(seed,key):
    return Path(m['encoders'][key]) if seed==1 else prev(seed,key)/'vae/50000'
def train(d,kind):
    n=50000 if kind=='vae' else 100000
    cfg='quality' if kind=='vae' else 'bc'
    ck=d/kind/str(n)/'default'
    if not (ck/'_METADATA').exists():
        run(d,kind,'train.py','--config=configs/'+cfg+('/ap_suite.py:' if kind=='vae' else '/ap_v3.py:')+d.name,'--path='+str(d),'--name='+kind,'--include_timestamp=False','--resume')
    assert (ck/'_METADATA').exists()
    return ck.parent
def select(d,src,n,task,ids):
    d.mkdir(parents=True,exist_ok=True)
    p=src/'scores'/(task+'_mh.pkl')
    with p.open('rb') as f:data=pickle.load(f)
    scores=data['ep_idx'];labels=data['quality_by_ep_idx']
    assert len(ids)==270 and set(ids)==set(scores) and np.isfinite(list(scores.values())).all()
    keep=sorted(ids,key=lambda i:(-float(scores[i]),i))[:n]
    flags={i:int(i in keep) for i in ids}
    threshold=np.percentile(list(flags.values()),80 if n==54 else 50)
    assert {i for i in ids if flags[i]>=threshold}==set(keep)
    if d!=src:
        (d/'scores').mkdir(exist_ok=True)
        shutil.copyfile(p,d/'scores/can_mh.pkl')
        assert set(keep)<=set(json.loads((src/'selection.json').read_text())['selected'])
    result=dict(selected=keep,retained=n,source=str(p),quality_mean=float(np.mean([labels[i] for i in keep])),
        pearson=float(np.corrcoef([scores[i] for i in ids],[labels[i] for i in ids])[0,1]))
    if (d/'selection.json').exists():
        assert json.loads((d/'selection.json').read_text())['selected']==keep
    write(d/'selection.json',result)
    tmp=d/'selection.tmp'
    tmp.write_bytes(pickle.dumps({'ep_idx':flags}))
    tmp.replace(d/'selection.pkl')
    with (d/'scores.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['episode','score','quality','selected'])
        w.writerows([i,scores[i],labels[i],flags[i]] for i in ids)
def probe_metrics(d):
    z=json.loads((d/'results.json').read_text())
    a=np.load(d/'features.npz')
    def x(k):
        u=(a[k+'_z'].astype(float)-a['mu'])/a['std']
        return np.c_[u,np.ones(len(u))]
    coef=np.linalg.lstsq(x('train'),a['train_y'],rcond=None)[0]
    err=np.square(x('val')@coef-a['val_y']).mean(1)
    v=a['val_ids']
    assert len(np.unique(v))==30
    return dict(mlp=float(np.mean([r['mse'] for r in z.values()])),ols=float(np.mean([err[v==i].mean() for i in np.unique(v)])))
v2=runs/'ap_suite_v2'
out.mkdir(exist_ok=True,parents=True)
weights=[0,0.1,0.5,1,2,5,10]
tasks=['square','can']
matrix=[]
for w,s,t in itertools.product([5,2,10,0.5,0.1,0,1],[1,2,3],tasks):
    key=t+'_4_'+({0:'base',1:'aux'}.get(w,'w'+str(w).replace('.','p')))
    tag=f'{s}_{key}'
    ac=old/f'{s}_{t}_1_action/vae/50000'
    assert (ac/'default/_METADATA').exists(),ac
    if w in (0,1):
        d=prev(s,key);ck=checkpoint(s,key)
        pr=old/'probes'/key if s==1 else v2/'probes3'/tag
    else:
        d=(v2 if t=='can' and s==1 and w!=10 else out)/tag
        ck=d/'vae/50000';pr=d.parent/'probes3'/tag
    reused=d.parent!=out
    if reused:
        for p in [pr/'results.json',pr/'features.npz',d/'scores'/(t+'_mh.pkl'),ck/'default/_METADATA',ck.parent/'val.csv',d/'eval_results.json',d/'selection.json']:
            assert p.exists(),p
        ev=json.loads((d/'eval_results.json').read_text())
        assert len(ev['trials'])==200 and ev['seed']==s and ev['checkpoint']==100000
    matrix.append(dict(tag=tag,task=t,weight=w,seed=s,reused=reused,action=str(ac),folder=str(d),encoder=str(ck),probe=str(pr)))
jobs=[x for x in matrix if not x['reused']]
assert len(matrix)==42 and len(jobs)==26
def execute(x):
    tag=x['tag'];t=x['task'];s=x['seed'];d=Path(x['folder'])
    d.mkdir(exist_ok=True)
    os.environ.update(TEMPORAL_H='4',TEMPORAL_K='1')
    ck=train(d,'vae')
    cfg=json.load(open(d/'vae/config.json'))
    assert cfg['alg']['kwargs']['aux_weight']==x['weight'] and cfg['dataloader']['n_obs']==4 and cfg['seed']==s
    if not (d/'scores'/(t+'_mh.pkl')).exists():
        run(d,'scoring','score_can_temporal.py','--estimator=ksg','--seed='+str(s),'--full_dataset','--batch_size=1024',
            '--obs_ckpt='+str(ck),'--action_ckpt='+x['action'],'--path='+str(d/'scores'))
    with h5py.File(runs.parent/t/'mh/low_dim.hdf5') as f:
        ids=sorted(int(i.decode().split('_')[-1]) for i in f['mask/train'][:])
    select(d,d,135,t,ids)
    probe(tag,ck,3)
    train(d,'policy')
    ev=d/'eval_results.json'
    if not ev.exists() or json.loads(ev.read_text())['episodes']!=200:
        run(d,'eval200','ap_eval_v2.py','--task='+t,'--root='+str(d),'--episodes=200')
    result=json.loads(ev.read_text())
    assert result['seed']==s and result['episodes']==200 and len(result['trials'])==200
    status(tag+' finished '+str(result['success_rate']))
if __name__=='__main__':
    write(out/'manifest.json',dict(matrix=matrix,weights=weights,history=4,horizon=400,episodes=200,retain=135,seed=[1,2,3],vae_steps=50000,bc_steps=100000,
        zero='H4 no head',primary=1,probe_skip=3,primary_metric='BC success; paired by training seed',analysis='Exploratory only. No automatic changes of primary weight or extensions beyond 10.'))
    failures=[]
    for x in jobs:
        for attempt in range(2):
            try:
                execute(x)
                break
            except Exception:
                traceback.print_exc()
                if attempt==0: time.sleep(20)
                else: failures.append(x['tag'])
        write(out/'failed.json',failures)
        if Path('scripts/ap_v3_analysis.py').exists():
            if subprocess.call([sys.executable,'-u','scripts/ap_v3_analysis.py']):status('Analysis error; check queue.log')
    status('INCOMPLETE '+str(failures) if failures else 'TRAINING COMPLETE')
