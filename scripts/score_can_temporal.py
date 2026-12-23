import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'quality'))
import quality_estimators as qe
import estimate_quality as eq
from absl import app
original=qe.make_dataloader

def loader(**kwargs):
    kwargs['n_obs']=int(os.environ['TEMPORAL_H'])
    kwargs['n_action']=int(os.environ['TEMPORAL_K'])
    kwargs['temporal_masks']=True
    return original(**kwargs)
qe.make_dataloader=loader
if __name__=='__main__':app.run(eq.main)
