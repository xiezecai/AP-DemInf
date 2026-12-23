from configs.quality.vae_can_temporal import get_config as temporal
from openx.algs.action_predictive_vae import ActionPredictiveVAE


def get_config(config_str):
    task, history, variant = config_str.split("_")
    assert task in ("can", "square") and variant in ("base", "aux")
    c = temporal("s," + history)
    if task == "square":
        ds = c.dataloader.datasets.can_mh
        ds.path = ds.path.replace("/can/", "/square/")
        c.dataloader.datasets = {"square_mh": ds}
    if variant == "aux":
        c.alg.module = ActionPredictiveVAE.__module__
        c.alg.name = ActionPredictiveVAE.__name__
        c.alg.kwargs.aux_weight = 1.0
    return c
