"""Optional local extraction of recorded observations. Run from paper/."""
import json,h5py,numpy as np
from scipy.spatial.transform import Rotation
from pathlib import Path
root=Path('../DIdata')
arr={}
for task in ['can','square']:
    selection=json.load(open(root/'runs'/('can_state_bc_half_seed1/manifest.json' if task=='can' else 'square_state_seed1/selection.json')))['selected']
    seg=json.load(open('../results/pause_diagnostic_seed1/followup/summary.json'))[task]['inspected_segments'][0]
    with h5py.File(root/task/'mh/low_dim.hdf5') as f,h5py.File(root/task/'mh/image.hdf5') as im:
        ids=sorted(int(x.decode().split('_')[-1]) for x in f['mask/train'][:])
        init=np.array([f[f'data/demo_{i}/obs/object'][0,:7] for i in ids])
        arr[task+'_poses']=np.c_[init[:,:2],Rotation.from_quat(init[:,3:7]).as_euler('xyz')[:,2],np.isin(ids,selection['deminf']),np.isin(ids,selection['random'])]
        a,b=seg['start'],seg['end']
        times=[a-15,a,(a+b)//2,b-1,b+15]
        arr[task+'_times']=times
        arr[task+'_frames']=np.array([im['data/demo_'+str(seg['episode'])+'/obs/'+cam][times] for cam in ('agentview_image','robot0_eye_in_hand_image')])
np.savez_compressed('appendix/observations.npz',**arr)
