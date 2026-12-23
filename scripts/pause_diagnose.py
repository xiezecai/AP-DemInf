import json, csv
from pathlib import Path
import numpy as np
import h5py
from scipy.stats import spearmanr
ROOT=Path('DIdata/runs/pause_diagnostic_seed1')

def segments(mask):
    edges=np.diff(np.r_[False,mask,False].astype(int))
    return [(int(a),int(b)) for a,b in zip(np.where(edges==1)[0],np.where(edges==-1)[0]) if b-a>=10]

def rho(a,b):
    if np.std(a)==0 or np.std(b)==0:return None
    return float(spearmanr(a,b).statistic)

reports={}
for task in ('can','square'):
    data=np.load(ROOT/task/'frames.npz')
    assert np.isfinite(data['score']).all()
    rows=[]; candidates=[]; metrics={}; frame_means={}
    with h5py.File('DIdata/'+task+'/mh/low_dim.hdf5') as h:
        ids=sorted(int(x.decode().split('_')[-1]) for x in h['mask/train'][:])
        assert set(ids)==set(data['ep_idx'].tolist())
        for ep in ids:
            g=h['data/demo_'+str(ep)]; n=len(g['actions'])
            pos=g['obs/robot0_eef_pos'][:]; quat=g['obs/robot0_eef_quat'][:]
            quat=quat/np.linalg.norm(quat,axis=1,keepdims=True)
            dp=np.r_[np.nan,np.linalg.norm(np.diff(pos,axis=0),axis=1)]
            dr=np.r_[np.nan,2*np.arccos(np.clip(np.abs(np.sum(quat[1:]*quat[:-1],axis=1)),0,1))]
            dg=np.r_[np.nan,np.max(np.abs(np.diff(g['obs/robot0_gripper_qpos'][:],axis=0)),axis=1)]
            # Object vector contains relative poses too: diagnostic proxy, not a contact label.
            do=np.r_[np.nan,np.max(np.abs(np.diff(g['obs/object'][:],axis=0)),axis=1)]
            metrics[ep]=np.stack([dp,dr,dg,do],axis=1)
            ix=data['ep_idx']==ep; t=data['step_idx'][ix].astype(int); v=data['score'][ix]
            assert (t>=0).all() and (t<n).all()
            count=np.bincount(t,minlength=n); sums=np.bincount(t,weights=v,minlength=n)
            frame_means[ep]=(np.divide(sums,count,out=np.full(n,np.nan),where=count>0),count)
    # Thresholds from training motion distributions only; no policy-success tuning.
    pooled=np.concatenate(list(metrics.values()))
    thresholds=np.nanquantile(pooled,[.1,.2,.3],axis=0)
    task_reports=[]
    for q,thr in zip((10,20,30),thresholds):
        current=[]
        for ep in ids:
            v,count=frame_means[ep]; valid=np.isfinite(v)
            runs=segments(np.all(metrics[ep]<=thr,axis=1))
            pause=np.zeros(len(v),bool); weights=np.ones(len(v))
            for a,b in runs:
                pause[a:b]=True; weights[a:b]=min(1,10/(b-a))
                if q==20:candidates.append(dict(episode=ep,start=a,end=b,length=b-a))
            ix=data['ep_idx']==ep
            base=float(data['score'][ix].mean())
            # Frame-mean reference isolates unequal sampling counts from pause weighting.
            mean=float(v[valid].mean())
            row=dict(episode=ep,quantile=q,length=len(v),coverage=float(valid.mean()),min_count=int(count.min()),max_count=int(count.max()),quality=float(data['quality_score'][ix][0]),original=base,frame_mean=mean,pause_ratio=float(pause.mean()),longest_pause=max([b-a for a,b in runs],default=0),capped=float(np.average(v[valid],weights=weights[valid])),uniform_stride4=float(np.nanmean(v[::4])))
            for factor in (2,4):
                w=np.where(pause,factor,1)
                row['repeat'+str(factor)]=float(np.average(v[valid],weights=w[valid]))
            current.append(row);rows.append(row)
        def top(key):return set(x['episode'] for x in sorted(current,key=lambda x:(-x[key],x['episode']))[:len(ids)//2])
        reference=top('frame_mean')
        result=dict(quantile=q,thresholds=thr.tolist(),episodes_with_pause=sum(x['longest_pause']>0 for x in current),median_pause_ratio=float(np.median([x['pause_ratio'] for x in current])),original_vs_frame_mean_exchanges=len(top('original')-reference),score_pause_spearman=rho([x['original'] for x in current],[x['pause_ratio'] for x in current]),within_quality={str(label):rho([x['original'] for x in current if x['quality']==label],[x['pause_ratio'] for x in current if x['quality']==label]) for label in (1,2,3)},alternatives={})
        for key in ('original','frame_mean','capped','uniform_stride4','repeat2','repeat4'):
            chosen=top(key)
            result['alternatives'][key]=dict(exchanged_vs_frame_mean=len(chosen-reference),selected_quality_mean=float(np.mean([x['quality'] for x in current if x['episode'] in chosen])),rank_rho=rho([x['frame_mean'] for x in current],[x[key] for x in current]))
        task_reports.append(result)
    with (ROOT/task/'trajectory_diagnostics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (ROOT/task/'candidate_segments.json').write_text(json.dumps(sorted(candidates,key=lambda x:-x['length']),indent=2))
    reports[task]=dict(episodes=len(ids),minimum_frame_coverage=min(x['coverage'] for x in rows),settings=task_reports)
(ROOT/'diagnostic_summary.json').write_text(json.dumps(reports,indent=2))
print(json.dumps(reports,indent=2))
