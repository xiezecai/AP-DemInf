"""Chunk image encoding only; keep the original KSG neighborhood batch intact."""
import sys
from pathlib import Path
import jax
sys.path.insert(0, str(Path(__file__).resolve().parent / 'quality'))
import quality_estimators
import estimate_quality
from absl import app

original_load = quality_estimators.load_checkpoint

class ChunkedEncoder:
    def __init__(self, alg):
        self.alg = alg

    def predict(self, state, batch, rng):
        n = jax.tree.leaves(batch)[0].shape[0]
        assert n % 4 == 0
        chunks = jax.tree.map(lambda x: x.reshape((n // 4, 4) + x.shape[1:]), batch)
        encoded = jax.lax.map(lambda b: self.alg.predict(state, b, rng), chunks)
        return encoded.reshape((n,) + encoded.shape[2:])

def load_chunked(*args, **kwargs):
    alg, state, config, stats = original_load(*args, **kwargs)
    return ChunkedEncoder(alg), state, config, stats

quality_estimators.load_checkpoint = load_chunked
if __name__ == '__main__':
    app.run(estimate_quality.main)
