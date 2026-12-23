from configs.bc.can_state_full import get_config as can
from configs.bc.square_state_full import get_config as square
from openx.data.filters import filter_by_scores
from openx.utils.spec import ModuleSpec


def get_config(config_str):
    task = config_str.split("_")[0]
    c = {"can": can, "square": square}[task]("1")
    path = f"DIdata/runs/predictive_cross_seed1/{config_str}/selection.pkl"
    c.dataloader.datasets[task + "_mh"].train_filter = ModuleSpec.create(
        filter_by_scores, path, "ep_idx", percentile=50)
    return c
