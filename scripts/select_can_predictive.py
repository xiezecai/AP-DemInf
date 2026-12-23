import sys,pickle,json
from pathlib import Path
import numpy as np,h5py
root=Path('DIdata/runs/can_predictive_seed1')/sys.argv[1]
s=pickle.load(open(root/'scores/can_mh.pkl','rb'))
with h5py.File('DIdata/can/mh/low_dim.hdf5') as f:
 ids=sorted(int(x.decode().split('_')[-1]) for x in f['mask/train'][:])
assert set(ids)==set(s['ep_idx']) and np.isfinite(list(s['ep_idx'].values())).all()
keep=sorted(ids,key=lambda i:(-float(s['ep_idx'][i]),i))[:len(ids)//2]
pickle.dump({'ep_idx':{i:int(i in keep) for i in ids}},open(root/'selection.pkl','wb'))
(root/'selection.json').write_text(json.dumps(dict(selected=keep,retained=len(keep),quality_mean=float(np.mean([s['quality_by_ep_idx'][i] for i in keep]))),indent=2))
