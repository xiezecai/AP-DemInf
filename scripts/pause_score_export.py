"""Export original normalized KSG frame contributions with stable trajectory/time keys."""
import sys, os
from pathlib import Path
import numpy as np
import tensorflow as tf
sys.path.insert(0,str(Path(__file__).resolve().parent/'quality'))
import quality_estimators as qe
import estimate_quality as eq
from absl import app
from openx.data.datasets.robomimic import robomimic_dataset_transform
from openx.utils.spec import ModuleSpec

def indexed_transform(ep):
    ep=robomimic_dataset_transform(ep)
    ep['step_idx']=tf.range(tf.shape(ep['action']['desired_delta']['EE_POS'])[0],dtype=tf.int32)
    return ep

original_loader=qe.make_dataloader
original_aggregate=qe._aggregate_stats

def loader(**kw):
    for ds in kw['datasets'].values():
        ds['transform']=ModuleSpec.create(indexed_transform)
    return original_loader(**kw)

def aggregate(scores, attrs):
    destination=Path(os.environ['FRAME_OUTPUT'])
    destination.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(destination,score=scores,**attrs)
    return original_aggregate(scores,attrs)

qe.AGGREGATION_KEYS.append('step_idx')
qe.make_dataloader=loader
qe._aggregate_stats=aggregate
if __name__=='__main__': app.run(eq.main)
