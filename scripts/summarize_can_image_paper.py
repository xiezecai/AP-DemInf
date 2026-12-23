"""Validate final checkpoints and episode score coverage for the one-seed run."""
import json
import pickle
from pathlib import Path
import h5py
import numpy as np
from scipy.stats import pearsonr

root = Path('DIdata/runs/can_image_paper_seed1')
result = json.loads((root / 'run_manifest.json').read_text())
for name in ('observation', 'action'):
    cfg = json.loads((root / name / 'config.json').read_text())
    assert cfg['steps'] == 100000 and cfg['dataloader']['batch_size'] == 256 and cfg['seed'] == 1
    assert cfg['dataloader']['augment_kwargs']['scale_range'] == [0.9, 0.95]
    assert (root / name / '100000').is_dir()
with h5py.File('DIdata/can/mh/image.hdf5') as f:
    expected = {int(d.decode().split('_')[-1]) for d in f['mask/train'][:]}
with (root / 'scores/can_mh.pkl').open('rb') as f:
    scores = pickle.load(f)
assert set(scores['ep_idx']) == expected
keys = sorted(expected)
values = np.asarray([scores['ep_idx'][k] for k in keys])
labels = np.asarray([scores['quality_by_ep_idx'][k] for k in keys])
assert np.isfinite(values).all()
result['scored_episodes'] = len(keys)
result['pearson_r'] = float(pearsonr(labels, values).statistic)
result['scores_by_quality_label'] = {str(int(k)): float(values[labels == k].mean()) for k in np.unique(labels)}
(root / 'summary.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
