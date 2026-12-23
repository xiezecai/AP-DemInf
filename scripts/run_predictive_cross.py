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
out = runs / "predictive_cross_seed1"
out.mkdir(parents=True,exist_ok=True)
lock = (out / "run.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
os.environ.update(PYTHONPATH=".", JAX_PLATFORMS="cuda", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                  TF_NUM_INTEROP_THREADS="2", TF_NUM_INTRAOP_THREADS="2", OPENBLAS_NUM_THREADS="1",
                  WANDB_MODE="offline", MUJOCO_PY_FORCE_CPU="1",
                  LD_LIBRARY_PATH=os.path.expanduser("~/.mujoco/mujoco210/bin") + ":/usr/lib/wsl/lib:" + os.getenv("LD_LIBRARY_PATH", ""))
os.environ.pop("WANDB_API_KEY", None)
groups = ["can_1_aux", "square_1_base", "square_1_aux", "square_4_base", "square_4_aux"]
actions = {"can": runs/"can_temporal_seed1/vae_a1/50000", "square": runs/"square_state_seed1/vae_a/50000"}
refs = {"can_1_base": runs/"can_temporal_seed1/h1k1", "can_4_base": runs/"can_temporal_seed1/h4k1",
        "can_4_aux": runs/"can_predictive_seed1/aux12"}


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
    assert d["checkpoint"]==100000 and d["seed"]==1 and d["horizon"]==400
    assert [t["episode"] for t in d["trials"]]==list(range(200))
    wins = sum(int(t["success"]) for t in d["trials"])
    return dict(successes=wins, episodes=200, rate=wins/200)


save(out/"manifest.json", dict(groups=groups, reused_can=refs, action_vae=actions,
     seed=1, reset_seed="10000 + episode index", episodes=200, horizon=400,
     vae_steps=50000, bc_steps=100000, batch=256, beta=0.05, latent=12, aux_weight=1,
     ksg_k=[5,6,7], passes=4, scoring_batch=1024, retain=135, bc_history=1, action_window=1))
try:
    summary = {k:collect(v) for k,v in refs.items()}
    for group in groups:
        task, history, variant = group.split("_")
        folder = out/group
        folder.mkdir(exist_ok=True)
        os.environ.update(TEMPORAL_H=history, TEMPORAL_K="1")
        assert actions[task].is_dir()
        train("vae", "quality/vae_cross", 50000)
        if not (folder/"selection.pkl").exists():
            run("scoring", "score_can_temporal.py", "--estimator=ksg", "--seed=1", "--full_dataset",
                "--batch_size=1024", "--obs_ckpt="+str(folder/"vae/50000"),
                "--action_ckpt="+str(actions[task]), "--path="+str(folder/"scores"))
            select()
        train("policy", "bc/cross_filter", 100000)
        result = folder/"eval_results.json"
        if not result.exists() or json.loads(result.read_text())["episodes"] != 200:
            run("eval200", "eval_can_temporal.py", "--task="+task, "--root="+str(folder), "--episodes=200")
        summary[group] = collect(folder)
        save(out/"summary.json", summary)
    status("COMPLETE")
except Exception:
    status("FAILED " + (out/"status.txt").read_text())
    raise
