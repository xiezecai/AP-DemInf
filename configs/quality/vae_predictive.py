from configs.quality.vae_can_temporal import get_config as base
from openx.algs.action_predictive_vae import ActionPredictiveVAE


def get_config(config_str="aux12"):
    assert config_str in ("aux12", "wide24")
    c = base("s,4")
    if config_str == "wide24":
        c.alg.kwargs.z_dim = 24
    else:
        c.alg.module = ActionPredictiveVAE.__module__
        c.alg.name = ActionPredictiveVAE.__name__
        c.alg.kwargs.aux_weight = 1.0
    return c
