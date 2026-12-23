"""Single State BC policy, all Square MH training demonstrations, seed 1."""
from configs.quality.bc_robomimic_state import get_config as base_config

def get_config(config_str='1'):
    c = base_config('square/mh,' + config_str)
    c.alg.kwargs.action_head.kwargs.ensemble_size = 1
    c.dataloader.datasets.square_mh.path = 'DIdata/rlds_state/square/mh/robo_mimic/1.0.0'
    c.dataloader.num_parallel_reads = 2
    c.dataloader.num_parallel_calls = 2
    c.dataloader.prefetch = 2
    c.dataloader.restrict_memory = True
    c.dataloader.cache = False
    c.dataloader.shuffle_size = 10000
    c.steps = 100000
    c.save_freq = 5000
    c.max_checkpoints = 2
    return c
