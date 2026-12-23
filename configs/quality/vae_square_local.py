"""Original Square state VAE parameters with local paths and bounded input workers."""
from configs.quality.vae_robomimic_state import get_config as original_config

def get_config(config_str='s,1'):
    config = original_config('square/mh,' + config_str)
    config.dataloader.datasets.square_mh.path = 'DIdata/rlds_state/square/mh/robo_mimic/1.0.0'
    config.dataloader.num_parallel_reads = 2
    config.dataloader.num_parallel_calls = 2
    config.dataloader.prefetch = 2
    config.dataloader.restrict_memory = True
    return config
