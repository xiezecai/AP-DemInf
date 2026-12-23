"""Fixed-budget trajectory facility-location selection in frozen state VAE space."""
import argparse,json,pickle
from pathlib import Path
import numpy as np, tensorflow as tf,jax,h5py
from scipy.spatial.distance import cdist
from openx.utils.evaluate import load_checkpoint
from openx.data.core import load_dataset
from openx.data.datasets.robomimic import robomimic_dataset_transform
p=argparse.ArgumentParser();p.add_argument('--task',choices=['can','square'],required=True);a=p.parse_args();task=a.task
ROOT=Path('DIdata/runs/coverage_selection_seed1');out=ROOT/task;out.mkdir(parents=True,exist_ok=True)
tf.config.set_visible_devices([], 'GPU')
ckpt='DIdata/runs/'+('can_baseline/state/50000' if task=='can' else 'square_state_seed1/vae_s/50000')
scorepath='DIdata/runs/'+('can_baseline/scores/can_mh.pkl' if task=='can' else 'square_state_seed1/scores/square_mh.pkl')
alg,state,stats,c=load_checkpoint(ckpt);structure=c.structure.to_dict();structure['ep_idx']=None
# Reuse the exact training normalization and original transform.
ds,_=load_dataset(c.dataloader.datasets[task+'_mh'].path,'train',standardization_transform=robomimic_dataset_transform,structure=structure,dataset_statistics=stats[task+'_mh'],shuffle=False,num_parallel_reads=1,num_parallel_calls=1)
predict=jax.jit(alg.predict);emb={};audit={};lengths={}
for ep in ds.as_numpy_iterator():
    i=int(ep['ep_idx'][0]);x=np.concatenate(tf.nest.flatten(ep['observation']['state']),axis=-1);n=len(x)
    ix=np.round(np.linspace(0,n-1,32)).astype(int);jx=np.round((np.arange(31)+.5)*(n-1)/31).astype(int)
    z=np.asarray(predict(state,{'observation':{'state':x[np.r_[ix,jx],None,:]}},jax.random.key(1)))
    assert z.shape==(63,12) and np.isfinite(z).all()
    emb[i]=z[:32];audit[i]=z[32:];lengths[i]=n
ids=sorted(emb);n=len(ids);budget=n//2
with h5py.File('DIdata/'+task+'/mh/low_dim.hdf5') as f:
    train={int(s.decode().split('_')[-1]) for s in f['mask/train'][:]};assert set(ids)==train
    labels=np.array([3 if ('demo_'+str(i)).encode() in f['mask/better'][:] else 2 if ('demo_'+str(i)).encode() in f['mask/okay'][:] else 1 for i in ids])
scores=pickle.load(open(scorepath,'rb'))['ep_idx'];assert set(scores)==set(ids)
E=np.stack([emb[i] for i in ids]);A=np.stack([audit[i] for i in ids]);np.savez_compressed(out/'embeddings.npz',episode=ids,selection_frames=E,audit_frames=A)
# Per reference-frame distance to nearest frame of each candidate trajectory.
refs=E.reshape(-1,12);queries=A.reshape(-1,12)
D=np.stack([cdist(refs,z).min(axis=1) for z in E]).astype('float32')
DA=np.stack([cdist(queries,z).min(axis=1) for z in E]).astype('float32')
rank=np.array(sorted(range(n),key=lambda j:(-float(scores[ids[j]]),ids[j])))

def greedy(pool):
    selected=[];best=np.full(D.shape[1],np.inf,dtype='float32');avail=list(pool)
    for k in range(budget):
        costs=np.minimum(D[avail],best).mean(axis=1)
        j=avail.pop(int(np.argmin(costs)));selected.append(j);best=np.minimum(best,D[j])
    return np.array(selected)

selected={'deminf':rank[:budget],'coverage':greedy(range(n)),'quality_coverage':greedy(rank[:int(np.ceil(.75*n))])}
# Preserve earlier random comparison membership.
sp='DIdata/runs/'+('can_state_bc_half_seed1/manifest.json' if task=='can' else 'square_state_seed1/selection.json')
selected['random']=np.array([ids.index(i) for i in json.load(open(sp))['selected']['random']])
results={}
for name,ix in selected.items():
    assert len(set(ix.tolist()))==budget
    dist=DA[ix].min(axis=0);chosen=[ids[j] for j in ix]
    results[name]=dict(selected=chosen,quality_mean=float(labels[ix].mean()),quality_counts={str(k):int((labels[ix]==k).sum()) for k in (1,2,3)},audit_mean_distance=float(dist.mean()),audit_p95_distance=float(np.quantile(dist,.95)),exchanged_vs_deminf=len(set(ix.tolist())-set(selected['deminf'].tolist())),training_frames=sum(lengths[i] for i in chosen))
    pickle.dump({'ep_idx':{i:int(i in chosen) for i in ids}},open(out/(name+'_selection.pkl'),'wb'))
b=results['deminf'];v=results['quality_coverage'];gain=1-v['audit_mean_distance']/b['audit_mean_distance'];drop=b['quality_mean']-v['quality_mean']
# Predefined diagnostic gate, not a claim of generalization. Labels never enter selection.
report=dict(task=task,train_episodes=n,budget=budget,candidate_pool=int(np.ceil(.75*n)),results=results,quality_coverage_gain=gain,quality_mean_drop=drop,diagnostic_gate_pass=bool(gain>=.05 and drop<=.05 and v['audit_p95_distance']<=b['audit_p95_distance']),limitations='Coverage uses same VAE geometry as selection; interleaved frames are not held-out trajectories. No rollout outcomes used. Quality labels only for diagnostics.')
(out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='results'},indent=2))
