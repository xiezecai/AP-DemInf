"""Executed inside ap_v2.py after the H1/H4 seed extension."""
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
def action(seed):
    return old/f'{seed}_can_1_action/vae/50000'
def train(d,kind):
    n=50000 if kind=='vae' else 100000
    cfg='quality' if kind=='vae' else 'bc'
    ck=d/kind/str(n)/'default'
    if not (ck/'_METADATA').exists():
        run(d,kind,'train.py','--config=configs/'+cfg+'/ap_v2.py:'+d.name,'--path='+str(d),'--name='+kind,'--include_timestamp=False','--resume')
    assert (ck/'_METADATA').exists()
    return ck.parent
with h5py.File(runs.parent/'can/mh/low_dim.hdf5') as f:
    ids=sorted(int(i.decode().split('_')[-1]) for i in f['mask/train'][:])
def select(d,src,n):
    d.mkdir(parents=True,exist_ok=True)
    p=src/'scores/can_mh.pkl'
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
def metrics(d):
    s=json.loads((d/'selection.json').read_text())
    e=json.loads((d/'eval_results.json').read_text())
    assert e['episodes']==200 and e['checkpoint']==100000 and e['horizon']==400
    assert [i['episode'] for i in e['trials']]==list(range(200))
    wins=sum(int(i['success']) for i in e['trials'])
    if 'pearson' not in s:
        scores=pickle.loads((d/'scores/can_mh.pkl').read_bytes())
        s['pearson']=float(np.corrcoef([scores['ep_idx'][i] for i in ids],[scores['quality_by_ep_idx'][i] for i in ids])[0,1])
    return dict(pearson=s['pearson'],quality=s['quality_mean'],wins=wins,success_pct=wins/2)
windows=[f'{s}_can_{h}_{v}' for s,h,v in itertools.product([1,2,3],[8,2],['base','aux'])]
weights=['1_can_4_w'+v for v in ['0p1','0p5','2','5']]
small=[f'{s}_can_{k}p20' for s,k in itertools.product([1,2,3],['1_base','4_base','4_aux'])]
jobs=windows+weights+small
write(out/'manifest.json',dict(jobs=jobs,windows=windows,weights=weights,small=small,vae_steps=50000,policy_steps=100000,
  n_action=1,batch=256,ksg_batch=1024,ks=[5,6,7],evaluation_episodes=200,horizon=400,reset='10000+episode',
  retain={'small':54,'other':135},seed_extension_skip=3,history_comparison_skip=7,weight_probe_skip=3,
  probe_head_seeds=[1,2,3],probe_steps=5000,previous=str(old),lambda0='no-head H4 control',lambda1='H4 aux seed 1'))
assert len(set(jobs))==25
for s,k in itertools.product((1,2,3),m['seed1']):
    assert (checkpoint(s,k)/'default/_METADATA').exists()
    if k.startswith('can_'):
        assert (action(s)/'default/_METADATA').exists()
        assert (prev(s,k)/'scores/can_mh.pkl').exists()
for tag in small:
    s,key=tag[:-3].split('_',1)
    select(out/tag,prev(int(s),key),54)
if globals().get('preflight',False):sys.exit(0)
rows=[]
for s,k in itertools.product((1,2,3),m['seed1']):
    d=old/'probes'/k if s==1 else out/'probes3'/f'{s}_{k}'
    rows.append(dict(seed=s,group=k,**probe_metrics(d)))
table('encoder_seeds',rows)
subprocess.run([sys.executable,'scripts/ap_v2_summary.py'],check=True)
hist=[];weights_results=[];budget=[]
for s,k in itertools.product((1,2,3),['can_1_base','can_1_aux','can_4_base','can_4_aux']):
    tag=f'{s}_{k}'
    probe(tag,checkpoint(s,k),7)
    hist.append(dict(seed=s,group=k,**metrics(prev(s,k)),**probe_metrics(out/'probes7'/tag)))
    if '4_' in k and s==1:
        weights_results.append(dict(weight=int(k.endswith('aux')),**metrics(prev(s,k)),**probe_metrics(old/'probes'/k)))
    if k!='can_1_aux':
        budget.append(dict(seed=s,group=k,n=135,**metrics(prev(s,k))))
table('history',hist);table('weights',weights_results);table('budget',budget)
def execute(tag):
    d=out/tag;d.mkdir(exist_ok=True)
    s,task,h,v=tag.split('_');key=tag.split('_',1)[1]
    seed=int(s)
    os.environ.update(TEMPORAL_H=h,TEMPORAL_K='1')
    if tag not in small:
        ck=train(d,'vae')
        if not (d/'scores/can_mh.pkl').exists():
            run(d,'scoring','score_can_temporal.py','--estimator=ksg','--seed='+s,'--full_dataset','--batch_size=1024',
                '--obs_ckpt='+str(ck),'--action_ckpt='+str(action(seed)),'--path='+str(d/'scores'))
        select(d,d,135)
        skip=7 if tag in windows else 3
        probe(tag,ck,skip)
        pm=probe_metrics(out/f'probes{skip}'/tag)
    train(d,'policy')
    ev=d/'eval_results.json'
    if not ev.exists() or json.loads(ev.read_text())['episodes']!=200:
        run(d,'eval200','ap_eval_v2.py','--task=can','--root='+str(d),'--episodes=200')
    assert json.loads(ev.read_text())['seed']==seed
    values=metrics(d)
    if tag in windows:
        hist.append(dict(seed=seed,group=key,**values,**pm));table('history',hist)
    elif tag in weights:
        weights_results.append(dict(weight=float(v[1:].replace('p','.')),**values,**pm));table('weights',weights_results)
    else:
        budget.append(dict(seed=seed,group=key[:-3],n=54,**values));table('budget',budget)
    status(tag+' finished '+str(values))
failed=[]
for tag in jobs:
    for attempt in range(2):
        try:
            execute(tag)
            break
        except Exception:
            traceback.print_exc()
            if attempt==0: time.sleep(15)
            else: failed.append(tag)
    write(out/'failed.json',failed)
    subprocess.run([sys.executable,'scripts/ap_v2_summary.py'],check=True)
status('INCOMPLETE '+str(failed) if failed else 'COMPLETE')
