"""Frozen state probes, identical trajectory split and matched 12-D heads."""
import sys,json
from pathlib import Path
import numpy as np, h5py, torch, tensorflow as tf, jax
from torch import nn
from openx.utils.evaluate import load_checkpoint
from openx.data.core import load_dataset
from openx.data.datasets.robomimic import robomimic_dataset_transform

task,hs,ckpt,dest,skip=sys.argv[1:]
h=int(hs)
out=Path(dest)
out.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(2)
tf.config.set_visible_devices([], "GPU")
with h5py.File(f"DIdata/{task}/mh/low_dim.hdf5") as f:
    ids={s:sorted(int(i.decode().split("_")[-1]) for i in f["mask/"+s][:]) for s in ("train","valid")}
    a={i:f[f"data/demo_{i}/actions"][:].astype("float32") for i in ids["train"]+ids["valid"]}
assert len(ids["train"])==270 and len(ids["valid"])==30 and len(a)==300
train=np.concatenate([a[i] for i in ids["train"]])
am,sd=train.mean(0),train.std(0).clip(1e-6)
alg,state,stats,c=load_checkpoint(ckpt)
assert c.dataloader.n_obs==h
structure=c.structure.to_dict()
structure["ep_idx"]=None
predict=jax.jit(alg.predict)
key=task+"_mh"
data={}
for split in ids:
    ds,_=load_dataset(c.dataloader.datasets[key].path,"train" if split=="train" else "val",
        standardization_transform=robomimic_dataset_transform,structure=structure,dataset_statistics=stats[key],
        shuffle=False,num_parallel_reads=1,num_parallel_calls=1)
    chunks={}
    for ep in ds.as_numpy_iterator():
        i=int(ep["ep_idx"][0])
        x=np.concatenate(tf.nest.flatten(ep["observation"]["state"]),axis=-1)[:-1]
        assert len(x)==len(a[i])
        assert int(skip)>=h-1; t=np.arange(int(skip),len(x))
        blocks=x[t[:,None]+np.arange(1-h,1)]
        z=[]
        for j in range(0,len(t),256):
            b=blocks[j:j+256]
            padded=np.pad(b,((0,256-len(b)),(0,0),(0,0)))
            z.append(np.asarray(predict(state,{"observation":{"state":padded}},jax.random.key(1)))[:len(b)])
        chunks[i]=(np.concatenate(z),(a[i][t]-am)/sd,np.full(len(t),i))
    assert set(chunks)==set(ids[split])
    data[split]=[np.concatenate([chunks[i][k] for i in ids[split]]) for k in range(3)]
x,y,ei=data["train"]
v,w,vi=data["valid"]
mu,std=x.mean(0),x.std(0).clip(1e-6)
assert x.shape[1]==12 and np.isfinite(x).all()
np.savez_compressed(out/"features.npz",train_z=x,train_y=y,train_ids=ei,val_z=v,val_y=w,val_ids=vi,mu=mu,std=std,am=am,sd=sd)
x,y,v,w=map(torch.from_numpy,((x-mu)/std,y,(v-mu)/std,w))
result={}
for seed in (1,2,3):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=nn.Sequential(nn.Linear(12,512),nn.ReLU(),nn.Linear(512,512),nn.ReLU(),nn.Linear(512,7))
    opt=torch.optim.Adam(model.parameters(),lr=1e-4)
    for step in range(5000):
        ix=torch.from_numpy(rng.integers(len(x),size=256))
        loss=(model(x[ix])-y[ix]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step+1)%1000==0: print(seed,step+1,loss.item(),flush=True)
    torch.save(model.state_dict(),out/f"head{seed}.pt")
    with torch.no_grad():
        errors=(model(v)-w).square().mean(1).numpy()
    assert np.isfinite(errors).all()
    per={str(i):float(errors[vi==i].mean()) for i in ids["valid"]}
    result[seed]=dict(mse=float(np.mean(list(per.values()))),per_episode=per)
(out/"results.json").write_text(json.dumps(result,indent=2))
