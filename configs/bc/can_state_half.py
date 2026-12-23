from configs.bc.can_state_full import get_config as base
from openx.data.filters import filter_by_scores
from openx.utils.spec import ModuleSpec

def get_config(config_str='deminf'):
    assert config_str in ('deminf', 'random')
    c = base('1')
    path = 'DIdata/runs/can_state_bc_half_seed1/' + config_str + '_selection.pkl'
    c.dataloader.datasets.can_mh.train_filter = ModuleSpec.create(filter_by_scores, path, 'ep_idx', percentile=50)
    return c
