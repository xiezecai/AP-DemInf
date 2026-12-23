from pathlib import Path
import pickle,json,numpy as np,h5py
out=Path('DIdata/runs/square_state_seed1')
s=pickle.load(open(out/'scores/square_mh.pkl','rb'))['ep_idx']
with h5py.File('DIdata/square/mh/low_dim.hdf5') as f:
 ids=sorted(int(x.decode().split('_')[-1]) for x in f['mask/train'][:])
assert set(ids)==set(s) and np.isfinite(list(s.values())).all()
n=len(ids)//2
selected={'deminf':sorted(sorted(ids,key=lambda i:(-float(s[i]),i))[:n]),'random':sorted(map(int,np.random.default_rng(1).choice(ids,n,replace=False)))}
for group,keep in selected.items():
 assert len(keep)==n
 pickle.dump({'ep_idx':{i:int(i in keep) for i in ids}},open(out/(group+'_selection.pkl'),'wb'))
(out/'selection.json').write_text(json.dumps(dict(train_total=len(ids),retained=n,selection_seed=1,selected=selected),indent=2))
print('Verified score coverage and selections:',len(ids),n)
