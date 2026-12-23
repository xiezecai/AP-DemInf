"""Summarize fixed-seed comparisons after the two new rollouts."""
import json
import pickle
from pathlib import Path
import numpy as np

root = Path("DIdata/runs/can_predictive_seed1")
base = root.parent / "can_temporal_seed1"
groups = {"h4k1":base/"h4k1", "h1k1":base/"h1k1", "aux12":root/"aux12", "wide24":root/"wide24"}
summary = {}
for name, path in groups.items():
    trials = json.loads((path/"eval_results.json").read_text())["trials"]
    assert [t["episode"] for t in trials] == list(range(200))
    wins = np.array([int(t["success"]) for t in trials])
    selected = json.loads((path/"selection.json").read_text())
    keep = set(selected["selected"])
    assert len(keep)==135
    with (path/"scores/can_mh.pkl").open("rb") as f:
        scores = pickle.load(f)
    ids = sorted(scores["ep_idx"])
    assert len(ids)==270
    r = np.corrcoef([[scores[k][i] for i in ids] for k in ("ep_idx","quality_by_ep_idx")])[0,1]
    if name=="h4k1":
        original, original_ids = wins, keep
    delta = wins-original
    bootstrap = np.random.default_rng(1).choice(delta,(10000,200)).mean(1)
    summary[name] = dict(successes=int(wins.sum()), rate=float(wins.mean()), pearson=float(r),
                         quality=selected["quality_mean"], replaced_vs_h4=len(keep-original_ids),
                         delta_vs_h4=float(delta.mean()), paired_bootstrap95_vs_h4=np.quantile(bootstrap,[.025,.975]).tolist())
(root/"summary.json").write_text(json.dumps(summary,indent=2))
print(summary)
