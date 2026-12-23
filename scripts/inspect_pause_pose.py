"""Read-only diagnostics: recorded-frame inspection and initial-pose coverage."""
import json, csv
from pathlib import Path
import numpy as np, h5py
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('DIdata/runs/pause_diagnostic_seed1')
OUT=ROOT/'followup'; OUT.mkdir(exist_ok=True)
report={}
for task in ('can','square'):
    candidates=json.load(open(ROOT/task/'candidate_segments.json'))
    chosen=[]; seen=set()
    for c in candidates:
        if c['episode'] not in seen:chosen.append(c);seen.add(c['episode'])
        if len(chosen)==6:break
    details=[]
    fig,axs=plt.subplots(len(chosen)*2,5,figsize=(10,len(chosen)*3.5),squeeze=False)
    with h5py.File('DIdata/'+task+'/mh/low_dim.hdf5') as f,h5py.File('DIdata/'+task+'/mh/image.hdf5') as im:
        for i,c in enumerate(chosen):
            g=f['data/demo_'+str(c['episode'])]; ig=im['data/demo_'+str(c['episode'])];a,b=c['start'],c['end'];n=len(g['actions'])
            assert n==len(ig['actions']) and np.allclose(g['actions'][:],ig['actions'][:])
            pos=g['obs/robot0_eef_pos'][a:b];obj=g['obs/object'][a:b,:3]
            rewards=g['rewards'][:].reshape(-1); success=np.flatnonzero(rewards>0)
            details.append(dict(**c,duration_seconds=(b-a)/20,episode_length=n,relative_start=a/n,eef_displacement_mm=float(np.linalg.norm(pos[-1]-pos[0])*1000),object_displacement_mm=float(np.linalg.norm(obj[-1]-obj[0])*1000),first_positive_reward=int(success[0]) if len(success) else None,pause_after_success=bool(len(success) and a>=success[0])))
            times=[max(0,a-15),a,(a+b)//2,b-1,min(n-1,b+15)]
            for j,t in enumerate(times):
                for k,cam in enumerate(('agentview_image','robot0_eye_in_hand_image')):
                    axs[2*i+k,j].imshow(ig['obs/'+cam][t]);axs[2*i+k,j].axis('off')
                    axs[2*i+k,j].set_title(f'demo {c["episode"]} t={t} '+('agent' if k==0 else 'wrist'),fontsize=8)
    fig.suptitle(task+' candidate low-motion segments: before / start / middle / end / after');fig.tight_layout(rect=(0,0,1,0.98));fig.savefig(OUT/(task+'_pause_frames.png'),dpi=125);plt.close(fig)
    selection_path=Path('DIdata/runs')/('can_state_bc_half_seed1/manifest.json' if task=='can' else 'square_state_seed1/selection.json')
    selection=json.load(open(selection_path))['selected']
    with h5py.File('DIdata/'+task+'/mh/low_dim.hdf5') as f:
        ids=sorted(int(x.decode().split('_')[-1]) for x in f['mask/train'][:]); init=np.array([f[f'data/demo_{i}/obs/object'][0,:7] for i in ids]);labels=np.array([3 if ('demo_'+str(i)).encode() in f['mask/better'][:] else 2 if ('demo_'+str(i)).encode() in f['mask/okay'][:] else 1 for i in ids])
    xy=init[:,:2]; yaw=Rotation.from_quat(init[:,3:7]).as_euler('xyz')[:,2]; scale=xy.std(axis=0);z=(xy-xy.mean(axis=0))/np.maximum(scale,1e-8)
    spatial=cdist(z,z); da=np.abs((yaw[:,None]-yaw[None,:]+np.pi)%(2*np.pi)-np.pi)/np.pi; pose=np.sqrt(spatial**2+da**2)
    indexes={name:np.array([ids.index(i) for i in selection[name]]) for name in ('deminf','random')}
    rng=np.random.default_rng(1); draws=[rng.choice(len(ids),len(ids)//2,replace=False) for _ in range(1000)]
    coverage={}
    for metric,dist in [('xy',spatial),('xy_yaw',pose)]:
        def calc(ix):
            nearest=dist[:,ix].min(axis=1)
            return [float(nearest.mean()),float(np.quantile(nearest,.95)),float(nearest.max())]
        random_stats=np.array([calc(ix) for ix in draws]); results={}
        for group,ix in indexes.items():
            values=np.array(calc(ix));results[group]=dict(mean=values[0],p95=values[1],max=values[2],random_percentile=(100*(random_stats<=values).mean(axis=0)).tolist())
        coverage[metric]=dict(groups=results,random_1000_median=np.median(random_stats,axis=0).tolist(),note='lower is better; all 270 training initial poses are query points; normalized units')
    # Fixed marginal quantile position bins and circular yaw bins, fitted to full training data.
    bx=np.digitize(xy[:,0],np.quantile(xy[:,0],[1/3,2/3]));by=np.digitize(xy[:,1],np.quantile(xy[:,1],[1/3,2/3]));ba=np.minimum(((yaw+np.pi)/(2*np.pi)*4).astype(int),3)
    cell=bx*12+by*4+ba; cell_rows=[]
    for c in np.unique(cell):
        members=np.flatnonzero(cell==c);row=dict(cell=int(c),total=len(members),mean_quality=float(labels[members].mean()))
        for group,ix in indexes.items():row[group]=int(np.isin(members,ix).sum())
        cell_rows.append(row)
    fig,axs=plt.subplots(1,3,figsize=(12,4))
    for ax,(name,ix) in zip(axs,[('full',np.arange(len(ids))),*indexes.items()]):
        ax.scatter(xy[:,0],xy[:,1],c='lightgray',s=15);sc=ax.scatter(xy[ix,0],xy[ix,1],c=yaw[ix],cmap='twilight',vmin=-np.pi,vmax=np.pi,s=23);ax.set_title(name);ax.set_xlabel('Object initial x (m)');ax.set_ylabel('Object initial y (m)')
    fig.colorbar(sc,ax=axs,label='yaw (rad)');fig.savefig(OUT/(task+'_pose_coverage.png'),dpi=160);plt.close(fig)
    report[task]=dict(inspected_segments=details,coverage=coverage,cells=cell_rows,omitted_occupied_cells={g:sum(row[g]==0 for row in cell_rows) for g in indexes},occupied_cells=len(cell_rows),quality_means={g:float(labels[ix].mean()) for g,ix in indexes.items()})
(OUT/'summary.json').write_text(json.dumps(report,indent=2))
print('Saved',OUT)
