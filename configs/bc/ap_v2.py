from configs.bc.can_state_full import get_config as original
from openx.data.filters import filter_by_scores
from openx.utils.spec import ModuleSpec

def get_config(config_str):
    seed,task,h,v=config_str.split('_')
    assert task=='can'
    c=original('1')
    c.seed=int(seed)
    path=f'DIdata/runs/ap_suite_v2/{config_str}/selection.pkl'
    # Membership is binary. The 80th percentile lies strictly between 0 and 1 for 54 of 270.
    c.dataloader.datasets.can_mh.train_filter=ModuleSpec.create(
        filter_by_scores,path,'ep_idx',percentile=80 if v.endswith('p20') else 50)
    return c
