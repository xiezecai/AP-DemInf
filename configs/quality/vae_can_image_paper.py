"""Can MH, seed 1: original VAE, paper augmentation and logical batch/step budget."""
from configs.quality.vae_robomimic_image import get_config as original_config

def get_config(config_str='s,1'):
    config = original_config('can/mh,' + config_str)
    config.dataloader.datasets.can_mh.path = 'DIdata/rlds_image/can/mh/robo_mimic/1.0.0'
    config.dataloader.num_parallel_reads = 1
    config.dataloader.num_parallel_calls = 2
    config.dataloader.prefetch = 1
    config.dataloader.restrict_memory = True
    config.dataloader.cache = False
    # Shuffle encoded frames before decoding, retaining the original 100k buffer.
    config.dataloader.shuffle_size = 100000
    config.train_microbatch_size = 16 if config_str.startswith('s,') else 256
    if config_str.startswith('a,'):
        # The action-only VAE never consumes camera pixels; avoid redundant decoding.
        del config.structure.observation['image']
    config.save_freq = 1000  # More frequent recovery points on a laptop.
    config.log_freq = 10
    config.max_checkpoints = 2
    return config
