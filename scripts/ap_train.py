"""Run single-frame Can and the Square 2x2 controlled comparison sequentially."""
import fcntl
import json
import os
import pickle
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np

runs = Path("DIdata/runs")
out = runs / "ap_suite_v1"
phase = sys.argv[1]
manifest = json.loads((out/"manifest.json").read_text())
def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str))
    tmp.replace(path)


def status(stage):
    line = f"{datetime.now().astimezone().isoformat()} {stage}"
    print(line, flush=True)
    (out/"status.txt").write_text(line)


def run(stage, script, *args):
    status(group + " " + stage)
    with (folder/(stage+".log")).open("a") as log:
        subprocess.run([sys.executable, "-u", "scripts/"+script, *args],
                       stdout=log, stderr=log, check=True)


def train(name, config, steps):
    if not (folder/name/str(steps)/"default").is_dir():
        run(name, "train.py", "--config=configs/"+config+".py:"+group, "--path="+str(folder),
            "--name="+name, "--include_timestamp=False", "--resume")


def select():
    with h5py.File(runs.parent/task/"mh/low_dim.hdf5") as f:
        ids = sorted(int(x.decode().split("_")[-1]) for x in f["mask/train"][:])
    with (folder/"scores"/(task+"_mh.pkl")).open("rb") as f:
        scores = pickle.load(f)
    s = scores["ep_idx"]
    assert len(ids)==270 and set(ids)==set(s) and np.isfinite(list(s.values())).all()
    keep = sorted(ids, key=lambda i: (-float(s[i]), i))[:135]
    labels = scores["quality_by_ep_idx"]
    save(folder/"selection.json", dict(selected=keep, retained=len(keep),
         quality_mean=float(np.mean([labels[i] for i in keep])),
         pearson=float(np.corrcoef([s[i] for i in ids], [labels[i] for i in ids])[0,1])))
    with (folder/"selection.pkl").open("wb") as f:
        pickle.dump({"ep_idx": {i:int(i in keep) for i in ids}}, f)


def collect(path):
    d = json.loads((path/"eval_results.json").read_text())
    assert d["checkpoint"]==100000 and d["seed"]==seed and d["horizon"]==400
    assert [t["episode"] for t in d["trials"]]==list(range(200))
    wins = sum(int(t["success"]) for t in d["trials"])
    return dict(successes=wins, episodes=200, rate=wins/200)



if phase == '0_seed1':
    groups = ['1_'+g for g in manifest['seed1']]
elif phase == '3_seeds':
    groups = [f'{s}_{g}' for s in manifest['training_seeds'] for g in manifest['seed1']]
else:
    groups = ['1_can_1_w'+str(v).replace('.','p') for v in manifest['lambdas'] if v!=1]

summary = {}
for model_id in groups:
    seedstr, task, history, variant = model_id.split('_')
    seed = int(seedstr)
    os.environ.update(TEMPORAL_H=history, TEMPORAL_K='1')
    if phase == '4_lambda':
        action = out/'1_can_1_action/vae/50000'
    else:
        group = f'{seed}_{task}_1_action'
        folder = out/group
        folder.mkdir(exist_ok=True)
        train('vae','quality/ap_suite',50000)
        action = folder/'vae/50000'
    assert action.is_dir()
    group = model_id
    folder = out/group
    folder.mkdir(exist_ok=True)
    train('vae','quality/ap_suite',50000)
    if not (folder/'selection.pkl').exists():
        run('scoring','score_can_temporal.py','--estimator=ksg',f'--seed={seed}','--full_dataset',
            '--batch_size=1024','--obs_ckpt='+str(folder/'vae/50000'),
            '--action_ckpt='+str(action),'--path='+str(folder/'scores'))
        select()
    train('policy','bc/ap_suite',100000)
    result = folder/'eval_results.json'
    if not result.exists() or json.loads(result.read_text())['episodes'] != 200:
        run('eval200','ap_eval.py','--task='+task,'--root='+str(folder),'--episodes=200')
    summary[group] = collect(folder)
    save(out/(phase+'_results.json'),summary)
    if phase == '4_lambda' and not (folder/'probe/results.json').exists():
        run('probe','ap_probe.py',task,history,str(folder/'vae/50000'),str(folder/'probe'))
