"""Average per-example losses before a single optimizer update.

Use only with additive losses and batch-independent model layers (e.g. GroupNorm).
The caller supplies a full logical batch; activations exist for one microbatch.
"""
import jax
import jax.numpy as jnp


def split_batch(batch, microbatch_size):
    size = jax.tree.leaves(batch)[0].shape[0]
    if size % microbatch_size:
        raise ValueError('Logical batch must be divisible by microbatch_size')
    return jax.tree.map(lambda x: x.reshape((size // microbatch_size, microbatch_size) + x.shape[1:]), batch)


def accumulated_train_step(state, batch, rng, *, microbatch_size):
    batches = split_batch(batch, microbatch_size)
    count = jax.tree.leaves(batches)[0].shape[0]
    keys = jax.random.split(rng, count)
    grad_fn = jax.grad(state.apply_fn, has_aux=True)
    first_batch = jax.tree.map(lambda x: x[0], batches)
    grads, metrics = grad_fn(state.params, first_batch, keys[0], train=True)

    def accumulate(carry, inputs):
        grad_sum, metric_sum = carry
        b, key = inputs
        grad, metric = grad_fn(state.params, b, key, train=True)
        return (jax.tree.map(jnp.add, grad_sum, grad), jax.tree.map(jnp.add, metric_sum, metric)), None

    (grads, metrics), _ = jax.lax.scan(
        accumulate, (grads, metrics), (jax.tree.map(lambda x: x[1:], batches), keys[1:]))
    grads = jax.tree.map(lambda x: x / count, grads)
    metrics = jax.tree.map(lambda x: x / count, metrics)
    return state.apply_gradients(grads=grads), metrics


def microbatch_val_step(state, batch, rng, *, microbatch_size):
    batches = split_batch(batch, microbatch_size)
    count = jax.tree.leaves(batches)[0].shape[0]
    keys = jax.random.split(rng, count)
    metrics = jax.lax.map(lambda inputs: state.apply_fn(state.params, inputs[0], inputs[1], train=False)[1],
                         (batches, keys))
    return jax.tree.map(lambda x: jnp.mean(x, axis=0), metrics)
