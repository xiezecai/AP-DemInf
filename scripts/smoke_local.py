"""Synthetic VAE training and KSG smoke check, not paper metrics."""
import os
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
import json
from pathlib import Path
import jax
import numpy as np
import optax
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')
from configs.quality.vae_robomimic_state import get_config
from openx.utils.spec import recursively_instantiate
from scripts.quality.quality_estimators import ksg_estimator

rng = jax.random.PRNGKey(0)
x = np.random.default_rng(0).normal(size=(32, 1, 13)).astype('float32')
batch = {'observation': {'state': x}, 'action': x[:, :, :7] * 0.5, 'mask': np.ones((32, 1), dtype='float32')}
models, states, losses = [], [], {}
for kind in ('s', 'a'):
    cfg = get_config('square/mh,' + kind + ',0')
    alg = recursively_instantiate(cfg.alg.to_dict())
    state = alg.init(batch, optax.adam(1e-3), rng)
    step = jax.jit(alg.train_step)
    history = []
    for i in range(20):
        state, info = step(state, batch, jax.random.fold_in(rng, i))
        history.append(float(info['loss']))
    assert np.isfinite(history).all()
    models.append(alg)
    states.append(state)
    losses[kind] = {'first': history[0], 'last': history[-1]}
scores = np.asarray(ksg_estimator(batch, rng, np.arange(5, 8), models[0], states[0], models[1], states[1]))
assert scores.shape == (32,) and np.isfinite(scores).all()
result = {'synthetic_data': True, 'devices': [str(d) for d in jax.devices()], 'steps_per_vae': 20, 'losses': losses, 'scores': scores.tolist()}
Path('/tmp/openx-smoke-result.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
