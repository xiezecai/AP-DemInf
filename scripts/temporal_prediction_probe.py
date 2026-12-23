"""Matched-parameter history diagnostic; trajectory-held-out action prediction."""
import json,time
from pathlib import Path
import numpy as np,h5py,torch
from torch import nn
OUT=Path('DIdata/runs/can_history_prediction_seed1');OUT.mkdir(exist_ok=True)
torch.set_num_threads(2)
np.random.seed(1)
raw={};splits={}
with h5py.File('DIdata/can/mh/low_dim.hdf5') as f:
 for split in ('train','valid'):
  splits[split]=sorted(int(x.decode().split('_')[-1]) for x in f['mask/'+split][:])
 assert not set(splits['train'])&set(splits['valid'])
 for i in sum(splits.values(),[]):
  g=f['data/demo_'+str(i)];o=g['obs']
  x=np.concatenate([o['robot0_eef_pos'][:],o['robot0_eef_quat'][:],o['robot0_gripper_qpos'][:,:1],o['object'][:]],axis=1).astype('float32')
  raw[i]=(x,g['actions'][:].astype('float32'))
xtrain=np.concatenate([raw[i][0] for i in splits['train']]);atrain=np.concatenate([raw[i][1] for i in splits['train']])
xm=xtrain.mean(0);xs=np.maximum(xtrain.std(0),1e-6);am=atrain.mean(0);ast=np.maximum(atrain.std(0),1e-6)
np.savez(OUT/'normalization.npz',xm=xm,xs=xs,am=am,ast=ast)
data={}
for split,ids in splits.items():
 xx=[];yy=[];eps=[]
 for i in ids:
  x,a=raw[i];x=(x-xm)/xs
  # Identical valid timesteps for every model; no padded-history cue.
  t=np.arange(3,len(x));xx.append(x[t[:,None]+np.arange(-3,1)]);yy.append((a[t]-am)/ast);eps.extend([i]*len(t))
 data[split]=(torch.from_numpy(np.concatenate(xx)),torch.from_numpy(np.concatenate(yy)),np.array(eps))
manifest=dict(seed=1,task='can',steps=5000,batch=256,optimizer='Adam',lr=.0001,hidden=[512,512],history=4,variants=['current_repeated','history_ordered','history_shuffled'],normalization='training split only',split_ids=splits,notes=['diagnostic regressor, not paper BC reproduction','first 3 frames excluded in every group','current state stays last; previous 3 states permuted independently','identical parameter count, initialization and minibatch sequence','validation trajectory macro-average; final checkpoint only; no early stopping','CPU PyTorch because installed torch is CPU-only'])
(OUT/'protocol.json').write_text(json.dumps(manifest,indent=2))
trainx,trainy,_=data['train'];vx,vy,ve=data['valid'];results={}
def transform(x,variant,rng):
 if variant=='current_repeated':return x[:,-1:].expand(-1,4,-1).reshape(len(x),-1)
 if variant=='history_shuffled':
  ix=np.argsort(rng.random((len(x),3)),axis=1)
  x=torch.cat([x[torch.arange(len(x))[:,None],torch.tensor(ix)],x[:,-1:]],dim=1)
 return x.reshape(len(x),-1)
for variant in manifest['variants']:
 (OUT/'status.txt').write_text('TRAINING '+variant)
 torch.manual_seed(1);batch_rng=np.random.default_rng(1);shuffle_rng=np.random.default_rng(2)
 model=nn.Sequential(nn.Linear(trainx.shape[-1]*4,512),nn.ReLU(),nn.Linear(512,512),nn.ReLU(),nn.Linear(512,7))
 optimizer=torch.optim.Adam(model.parameters(),lr=1e-4);start=time.time()
 for step in range(5000):
  ix=torch.tensor(batch_rng.integers(len(trainx),size=256));inp=transform(trainx[ix],variant,shuffle_rng)
  pred=model(inp);loss=(pred-trainy[ix]).square().mean()
  assert torch.isfinite(loss)
  optimizer.zero_grad();loss.backward();optimizer.step()
  if (step+1)%500==0:print(variant,step+1,float(loss.detach()),'seconds',round(time.time()-start),flush=True)
 torch.save(model.state_dict(),OUT/(variant+'.pt'))
 model.eval();errs=[];original=[];eval_rng=np.random.default_rng(3)
 with torch.no_grad():
  for j in range(0,len(vx),512):
   inp=transform(vx[j:j+512],variant,eval_rng);error=(model(inp)-vy[j:j+512]).numpy()
   errs.append((error**2).mean(1));original.append((error*ast)**2)
 err=np.concatenate(errs);orig=np.concatenate(original);per={str(i):float(err[ve==i].mean()) for i in splits['valid']}
 results[variant]=dict(parameters=sum(p.numel() for p in model.parameters()),macro_normalized_mse=float(np.mean(list(per.values()))),micro_normalized_mse=float(err.mean()),per_trajectory_mse=per,action_dimension_mse=orig.mean(0).tolist(),seconds=time.time()-start)
 (OUT/'results.json').write_text(json.dumps(results,indent=2))
comparisons={};rng=np.random.default_rng(4);bootstrap=rng.integers(len(splits['valid']),size=(10000,len(splits['valid'])))
for other in ('current_repeated','history_shuffled'):
 baseline=np.array(list(results[other]['per_trajectory_mse'].values()));history=np.array(list(results['history_ordered']['per_trajectory_mse'].values()));delta=baseline-history
 comparisons[other]=dict(relative_macro_improvement=float(1-history.mean()/baseline.mean()),paired_mse_reduction=float(delta.mean()),bootstrap_95ci=np.quantile(delta[bootstrap].mean(1),[.025,.975]).tolist(),note='trajectory bootstrap; conditional on one trained seed')
(OUT/'comparisons.json').write_text(json.dumps(comparisons,indent=2));(OUT/'status.txt').write_text('COMPLETE');print(comparisons,flush=True)
