"""Frozen four-frame VAE probes. Input widths differ for the capacity control."""
import json,time
from pathlib import Path
import numpy as np,tensorflow as tf,jax,torch,h5py
from torch import nn
from openx.utils.evaluate import load_checkpoint
from openx.data.core import load_dataset
from openx.data.datasets.robomimic import robomimic_dataset_transform
OUT=Path('DIdata/runs/can_predictive_seed1/probe');OUT.mkdir(exist_ok=True,parents=True)
tf.config.set_visible_devices([], 'GPU');torch.set_num_threads(2)
previous=Path('DIdata/runs/can_history_prediction_seed1');protocol=json.load(open(previous/'protocol.json'));norm=np.load(previous/'normalization.npz');am=norm['am'];ast=norm['ast'];splits=protocol['split_ids']
manifest=dict(seed=1,steps=5000,batch=256,lr=.0001,hidden=[512,512],frozen_checkpoints={str(h):str(OUT.parent/f'vae_{h}/50000') for h in ('aux12','wide24')},latent_dim=[12,24],split_ids=splits,exclude_first_frames=3,latent_normalization='per dimension training-only mean/std',targets='same action normalization as raw history probe',checkpoint_selection='final only',limitations='one seed; frozen VAEs may have used validation losses for monitoring but no validation gradient updates; diagnostic does not prove downstream selection improvement')
(OUT/'protocol.json').write_text(json.dumps(manifest,indent=2))
results={}
with h5py.File('DIdata/can/mh/low_dim.hdf5') as f:
 actions={i:f[f'data/demo_{i}/actions'][:].astype('float32') for i in sum(splits.values(),[])}
for name,width in [('aux12',12),('wide24',24)]:
 h=4;(OUT/'status.txt').write_text('ENCODING '+name)
 alg,state,stats,c=load_checkpoint(manifest['frozen_checkpoints'][name]);structure=c.structure.to_dict();structure['ep_idx']=None;pred=jax.jit(alg.predict);data={}
 for split in ('train','valid'):
  ds,_=load_dataset(c.dataloader.datasets.can_mh.path,'train' if split=='train' else 'val',standardization_transform=robomimic_dataset_transform,structure=structure,dataset_statistics=stats['can_mh'],shuffle=False,num_parallel_reads=1,num_parallel_calls=1)
  chunks={}
  for ep in ds.as_numpy_iterator():
   i=int(ep['ep_idx'][0]);x=np.concatenate(tf.nest.flatten(ep['observation']['state']),axis=-1);assert len(x)==len(actions[i])+1; x=x[:-1];t=np.arange(3,len(x));ix=t[:,None]+np.arange(1-h,1)
   # Exact original preprocessing, no padded history, only causal observations.
   z=[]
   for start in range(0,len(t),256):
    block=x[ix[start:start+256]];length=len(block);block=np.pad(block,((0,256-length),(0,0),(0,0)))
    z.append(np.asarray(pred(state,{'observation':{'state':block}},jax.random.key(1)))[:length])
   z=np.concatenate(z);assert z.shape==(len(t),width) and np.isfinite(z).all();assert len(actions[i])==len(x)
   chunks[i]=(z,(actions[i][t]-am)/ast)
  assert set(chunks)==set(splits[split])
  ids=splits[split];data[split]=(np.concatenate([chunks[i][0] for i in ids]),np.concatenate([chunks[i][1] for i in ids]),np.concatenate([np.full(len(chunks[i][0]),i) for i in ids]))
 zm=data['train'][0].mean(0);zs=np.maximum(data['train'][0].std(0),1e-6)
 np.savez_compressed(OUT/(name+'_encoded.npz'),train_z=data['train'][0],val_z=data['valid'][0],train_episode=data['train'][2],val_episode=data['valid'][2],mean=zm,std=zs)
 tx=torch.from_numpy((data['train'][0]-zm)/zs);ty=torch.from_numpy(data['train'][1]);vx=torch.from_numpy((data['valid'][0]-zm)/zs);vy=torch.from_numpy(data['valid'][1]);ve=data['valid'][2]
 torch.manual_seed(1);rng=np.random.default_rng(1)
 model=nn.Sequential(nn.Linear(width,512),nn.ReLU(),nn.Linear(512,512),nn.ReLU(),nn.Linear(512,7));optim=torch.optim.Adam(model.parameters(),lr=1e-4);start=time.time();(OUT/'status.txt').write_text('TRAINING '+name)
 for step in range(5000):
  ix=torch.tensor(rng.integers(len(tx),size=256));loss=(model(tx[ix])-ty[ix]).square().mean();assert torch.isfinite(loss)
  optim.zero_grad();loss.backward();optim.step()
  if (step+1)%1000==0:print(name,step+1,float(loss.detach()),flush=True)
 torch.save(model.state_dict(),OUT/(name+'_head.pt'));model.eval();errors=[]
 with torch.no_grad():
  for j in range(0,len(vx),512):errors.append((model(vx[j:j+512])-vy[j:j+512]).square().mean(1).numpy())
 error=np.concatenate(errors);per={str(i):float(error[ve==i].mean()) for i in splits['valid']}
 results[name]=dict(parameters=sum(p.numel() for p in model.parameters()),macro_normalized_mse=float(np.mean(list(per.values()))),micro_normalized_mse=float(error.mean()),per_trajectory_mse=per,training_seconds=time.time()-start)
 (OUT/'results.json').write_text(json.dumps(results,indent=2));print(name,results[name]['macro_normalized_mse'],flush=True)

baseline=json.loads((OUT.parent.parent/'can_latent_history_prediction_seed1/results.json').read_text())['h4']
comparison={}
for name, result in results.items():
    base=baseline['per_trajectory_mse']
    other=result['per_trajectory_mse']
    assert set(base)==set(other)
    delta=np.array([base[k]-other[k] for k in base])
    boot=np.random.default_rng(1).choice(delta,(10000,len(delta))).mean(1)
    comparison[name]=dict(reduction=float(delta.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),baseline_mse=baseline['macro_normalized_mse'],mse=result['macro_normalized_mse'])
(OUT/'comparison.json').write_text(json.dumps(comparison,indent=2))
(OUT/'status.txt').write_text('COMPLETE')
