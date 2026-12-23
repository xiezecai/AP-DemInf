"""Keep v1 settings and change only the state history dimension."""
from configs.quality.ap_suite import get_config as original

def get_config(config_str):
    seed,task,h,v=config_str.split('_')
    assert task=='can' and h in ('2','4','8')
    c=original(f'{seed}_can_4_{v}')
    c.dataloader.n_obs=int(h)
    return c
