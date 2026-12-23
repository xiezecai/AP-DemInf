"""Measure the original image model on a synthetic batch before downloading finishes."""
import os
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
import time
import jax
import numpy as np
import optax
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')
from configs.quality.vae_can_image_local import get_config
from openx.utils.spec import recursively_instantiate

cfg = get_config()
b = cfg.dataloader.batch_size
batch = {'observation': {'state': np.zeros((b, 1, 8), np.float32),
    'image': {'agent': np.zeros((b, 1, 84, 84, 3), np.float32)}},
    'action': np.zeros((b, 1, 7), np.float32), 'mask': np.ones((b, 1), np.float32)}
alg = recursively_instantiate(cfg.alg.to_dict())
rng = jax.random.PRNGKey(1)
state = alg.init(batch, optax.adam(1e-4), rng)
step = jax.jit(alg.train_step, donate_argnums=0)
for i in range(4):
    start = time.monotonic()
    state, info = step(state, batch, jax.random.fold_in(rng, i))
    loss = float(info['loss'])
    assert np.isfinite(loss)
    print(i, loss, time.monotonic() - start, jax.devices(), flush=True)
