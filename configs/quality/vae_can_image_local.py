"""Original image architecture; small-batch local functional run, not paper reproduction."""
from configs.quality.vae_robomimic_image import get_config as original_config

def get_config(config_str='s,1'):
    config = original_config('can/mh,' + config_str)
    config.dataloader.datasets.can_mh.path = 'DIdata/rlds_image/can/mh/robo_mimic/1.0.0'
    config.dataloader.num_parallel_reads = 1
    config.dataloader.num_parallel_calls = 1
    config.dataloader.prefetch = 1
    config.dataloader.restrict_memory = True
    config.dataloader.cache = False
    config.dataloader.shuffle_size = 256
    config.dataloader.batch_size = 4
    config.steps = 1000
    config.log_freq = 100
    config.val_freq = 500
    config.val_steps = 10
    config.save_freq = 1000
    return config
