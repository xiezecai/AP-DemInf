"""Verify downloaded datasets and summarize the completed local baseline."""
import csv
import hashlib
import json
import pickle
from pathlib import Path
import h5py
import numpy as np
from scipy.stats import pearsonr

root = Path('DIdata')
out = root / 'runs/can_baseline'
report = {'datasets': {}, 'seed': 1, 'steps_per_vae': 50000, 'training_batch_size': 256,
          'scoring_batch_size': 1024, 'scope': 'state VAE + action VAE + KSG; no policy rollout evaluation'}
for task in ('can', 'square'):
    path = root / task / 'mh/low_dim.hdf5'
    with h5py.File(path) as f:
        report['datasets'][task] = {
            'episodes': len(f['data']), 'train': len(f['mask/train']), 'val': len(f['mask/valid']),
            'bytes': path.stat().st_size, 'sha256': hashlib.file_digest(path.open('rb'), 'sha256').hexdigest(),
            'url': f'https://downloads.cs.stanford.edu/downloads/rt_benchmark/{task}/mh/low_dim.hdf5'}
        if task == 'can':
            expected = {int(d.decode().split('_')[-1]) for d in f['mask/train'][:]}
with (out / 'scores/can_mh.pkl').open('rb') as f:
    scores = pickle.load(f)
assert set(scores['ep_idx']) == expected
keys = sorted(expected)
values = np.array([scores['ep_idx'][k] for k in keys])
labels = np.array([scores['quality_by_ep_idx'][k] for k in keys])
assert np.isfinite(values).all()
report['scored_episodes'] = len(keys)
report['pearson_r'] = float(pearsonr(labels, values).statistic)
report['episode_mean_scores_by_label'] = {str(int(k)): float(values[labels == k].mean()) for k in np.unique(labels)}
for name in ('state', 'action'):
    assert (out / name / '50000').is_dir()
    with (out / name / 'val.csv').open() as f:
        report[name + '_final_metrics'] = list(csv.DictReader(f))[-1]
(out / 'summary.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
