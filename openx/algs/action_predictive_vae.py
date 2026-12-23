"""Predict the demonstrated action from the state posterior mean during training."""
import jax
import jax.numpy as jnp
from flax import linen as nn

from .beta_vae import BetaVaeModel
from .temporal_vae import TemporalVAE, masked_reconstruction


class PredictiveModel(BetaVaeModel):
    @nn.compact
    def __call__(self, batch, train=True):
        reconstruction, mean, logvar = super().__call__(batch, train=train)
        hidden = nn.relu(nn.Dense(128, name="aux_hidden")(mean))
        action = nn.Dense(7, name="aux_action")(hidden)
        return reconstruction, mean, logvar, action[:, None, :]


class ActionPredictiveVAE(TemporalVAE):
    def __init__(self, *args, aux_weight=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.model = PredictiveModel(self.model.encoder, self.model.decoder)
        self.aux_weight = aux_weight

    def _loss(self, params, batch, rng, train=True):
        p, d = jax.random.split(rng)
        rec, mean, logvar, action = self.model.apply(
            params, batch, rngs=dict(params=p, dropout=d), train=train
        )
        kl = .5 * jnp.mean(jnp.sum(jnp.exp(logvar) + mean**2 - 1 - logvar, axis=-1))
        recon = masked_reconstruction(
            rec["observation"]["state"], batch["observation"]["state"], batch["obs_mask"]
        )
        aux = masked_reconstruction(action, batch["action"], batch["mask"])
        loss = recon + self.beta * kl + self.aux_weight * aux
        return loss, dict(loss=loss, kl_loss=kl, state_recon=recon, action_sse=aux)
