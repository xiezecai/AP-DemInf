"""Square training subsets and held-out BC errors by normalized time thirds."""
import json
from pathlib import Path
import numpy as np
import h5py
import tensorflow as tf
import jax
from openx.utils.evaluate import load_checkpoint
from openx.data.core import load_dataset
from openx.data.datasets.robomimic import robomimic_dataset_transform

tf.config.set_visible_devices([], "GPU")
out=Path('DIdata/runs/ap_suite_v1')
refs=json.loads((out/'manifest.json').read_text())['seed1']
rows={}
actions={}
with h5py.File('DIdata/square/mh/low_dim.hdf5') as f:
    valid={int(i.decode().split('_')[-1]) for i in f['mask/valid'][:]}
    labels={x.decode():k for k in ('better','okay','worse') for x in f['mask/'+k][:]}
    for x in f['mask/train'][:]:
        n=x.decode()
        i=int(n.split('_')[-1])
        g=f['data/'+n]
        a=g['actions'][:].astype(float)
        actions[i]=a
        p=g['obs/object'][0]
        rows[i]=dict(label=labels[n],length=len(a),xy=p[:2].tolist(),yaw=float(2*np.arctan2(p[5],p[6])%(2*np.pi)),
                     action_mean=a.mean(0).tolist(),action_sd=a.std(0).tolist(),
                     action_change=float(np.linalg.norm(np.diff(a,axis=0),axis=1).mean()))
def stats(ids):
    if not ids: return dict(count=0)
    ids=sorted(ids)
    xy=np.array([rows[i]['xy'] for i in ids])
    yaw=np.array([rows[i]['yaw'] for i in ids])
    a=np.concatenate([actions[i] for i in ids])
    return dict(count=len(ids),labels={l:sum(rows[i]['label']==l for i in ids) for l in ('better','okay','worse')},
                length_quantiles=np.quantile([rows[i]['length'] for i in ids],[.1,.5,.9]).tolist(),
                xy_mean=xy.mean(0).tolist(),xy_sd=xy.std(0).tolist(),
                yaw_histogram=np.histogram(yaw,bins=12,range=(0,2*np.pi))[0].tolist(),
                action_mean=a.mean(0).tolist(),action_sd=a.std(0).tolist(),
                action_covariance_eigenvalues=np.linalg.eigvalsh(np.cov(a.T)).tolist(),
                action_change=float(np.mean([rows[i]['action_change'] for i in ids])))
report={'train':stats(rows),'episodes':rows,'time_bins':'equal thirds of held-out demonstrations, normalized BC action MSE; not physical task stages'}
for h in (1,4):
    sets={}
    for variant in ('base','aux'):
        name=f'square_{h}_{variant}'
        root=Path(refs[name])
        keep=set(json.loads((root/'selection.json').read_text())['selected'])
        assert len(keep)==135 and keep.issubset(rows)
        sets[variant]=keep
        report[name]=stats(keep)
        alg,state,norm,c=load_checkpoint(str(root/'policy'),100000)
        pred=jax.jit(alg.predict)
        structure=c.structure.to_dict()
        structure['ep_idx']=None
        ds,_=load_dataset(c.dataloader.datasets.square_mh.path,'val',standardization_transform=robomimic_dataset_transform,
                          structure=structure,dataset_statistics=norm['square_mh'],shuffle=False,num_parallel_reads=1,num_parallel_calls=1)
        errors={}
        for ep in ds.as_numpy_iterator():
            i=int(ep['ep_idx'][0])
            x=np.concatenate(tf.nest.flatten(ep['observation']['state']),axis=-1)[:-1]
            y=np.concatenate(tf.nest.flatten(ep['action']),axis=-1)[:-1]
            predictions=[]
            for j in range(0,len(x),256):
                b=x[j:j+256]
                padded=np.pad(b,((0,256-len(b)),(0,0)))[:,None,:]
                predictions.append(np.asarray(pred(state,{'observation':{'state':padded}},jax.random.key(1)))[:len(b),0])
            a=np.concatenate(predictions)
            assert a.shape==y.shape and np.isfinite(a).all()
            errors[i]=[float(z.mean()) for z in np.array_split((a-y)**2,3)]
        assert set(errors)==valid
        report[name].update(validation_mse_by_third=np.mean(list(errors.values()),0).tolist(),per_episode=errors)
        print(name,report[name]['validation_mse_by_third'],flush=True)
    b,u=sets['base'],sets['aux']
    report[f'h{h}_difference']=dict(overlap=len(b&u),jaccard=len(b&u)/len(b|u),added=sorted(u-b),
                                    removed=sorted(b-u),added_stats=stats(u-b),removed_stats=stats(b-u))
(out/'square_diagnostic.json').write_text(json.dumps(report,indent=2))
