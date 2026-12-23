from configs.bc.can_state_full import get_config as base
from openx.data.filters import filter_by_scores
from openx.utils.spec import ModuleSpec

def get_config(config_str='aux12'):
    assert config_str in ('aux12','wide24')
    c=base('1')
    path='DIdata/runs/can_predictive_seed1/'+config_str+'/selection.pkl'
    c.dataloader.datasets.can_mh.train_filter=ModuleSpec.create(filter_by_scores,path,'ep_idx',percentile=50)
    return c
