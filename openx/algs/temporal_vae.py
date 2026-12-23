"""Temporal ablation: sum feature error, average over valid time per sample."""
import flax
import jax
import jax.numpy as jnp
from .beta_vae import BetaVAE

def masked_reconstruction(pred, target, mask):
    error = jnp.sum(jnp.square(pred-target), axis=-1)
    return jnp.mean(jnp.sum(error*mask, axis=-1) / jnp.maximum(jnp.sum(mask, axis=-1), 1))

class TemporalVAE(BetaVAE):
    def _loss(self, params, batch, rng, train=True):
        p, d = jax.random.split(rng)
        reconstructed, mean, logvar = self.model.apply(params, batch, rngs=dict(params=p, dropout=d), train=train)
        kl = jnp.mean(.5*jnp.sum(-logvar-1+jnp.exp(logvar)+mean**2,axis=-1))
        target = flax.traverse_util.flatten_dict(batch, sep='.')
        pred = flax.traverse_util.flatten_dict(reconstructed, sep='.')
        terms = {}
        for key,value in pred.items():
            mask = batch['mask'] if key=='action' else batch['obs_mask']
            terms[key] = masked_reconstruction(value,target[key],mask)
            if self.weights is not None: terms[key] *= self.weights[key]
        recon = sum(terms.values())
        loss = recon+self.beta*kl
        return loss, dict(loss=loss, kl_loss=kl, **{'recon_loss/total':recon}, **{'recon_loss/'+k:v for k,v in terms.items()})
