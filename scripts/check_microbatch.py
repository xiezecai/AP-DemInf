"""Check that accumulation averages gradients and applies Adam once per logical batch."""
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState
from openx.utils.microbatch import accumulated_train_step, microbatch_val_step

def loss(params, batch, rng, train):
    value = jnp.mean((batch['x'] @ params['w'] - batch['y']) ** 2)
    return value, {'loss': value}

rng = jax.random.PRNGKey(1)
batch = {'x': jax.random.normal(rng, (16, 3)), 'y': jnp.arange(16, dtype=jnp.float32)}
state = TrainState.create(apply_fn=loss, params={'w': jnp.array([1., 2., 3.])}, tx=optax.adam(1e-4))
grads, metrics = jax.grad(loss, has_aux=True)(state.params, batch, rng, True)
expected = state.apply_gradients(grads=grads)
for micro in (1, 4, 8, 16):
    actual, info = jax.jit(lambda s: accumulated_train_step(s, batch, rng, microbatch_size=micro))(state)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        np.testing.assert_allclose(a, b, atol=2e-6, rtol=2e-6)
    np.testing.assert_allclose(info['loss'], metrics['loss'], rtol=2e-6)
    val = microbatch_val_step(state, batch, rng, microbatch_size=micro)
    np.testing.assert_allclose(val['loss'], metrics['loss'], rtol=2e-6)
    assert int(actual.step) == 1
print('PASS: microbatches 1/4/8/16 match full-batch gradients, Adam state, metrics, and one update.')
