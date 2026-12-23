from configs.bc.cross_filter import get_config as original
from openx.data.filters import filter_by_scores
from openx.utils.spec import ModuleSpec


def get_config(config_str):
    seed, group = config_str.split("_",1)
    task = group.split("_")[0]
    c = original(group)
    c.seed = int(seed)
    path = f"DIdata/runs/ap_suite_v1/{config_str}/selection.pkl"
    c.dataloader.datasets[task+"_mh"].train_filter = ModuleSpec.create(
        filter_by_scores, path, "ep_idx", percentile=50)
    return c
