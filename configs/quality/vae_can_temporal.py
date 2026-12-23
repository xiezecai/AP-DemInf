from configs.quality.vae_can_local import get_config as base
from openx.algs.temporal_vae import TemporalVAE

def get_config(config_str='s,4'):
    kind,window=config_str.split(','); window=int(window)
    assert kind in ('s','a') and window in (1,4)
    c=base(kind+',1')
    c.alg.module=TemporalVAE.__module__;c.alg.name='TemporalVAE'
    c.dataloader.n_obs=window if kind=='s' else 1
    c.dataloader.n_action=window if kind=='a' else 1
    c.dataloader.temporal_masks=True
    c.dataloader.cache=False;c.dataloader.shuffle_size=10000
    c.save_freq=5000;c.max_checkpoints=2
    return c
