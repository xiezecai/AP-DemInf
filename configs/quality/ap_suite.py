from configs.quality.vae_cross import get_config as state_config
from configs.quality.vae_can_temporal import get_config as action_config
from configs.quality.vae_square_local import get_config as square_action


def get_config(config_str):
    seed, task, history, variant = config_str.split("_")
    if variant == "action":
        c = action_config("a,1") if task == "can" else square_action("a,"+seed)
    else:
        c = state_config(f"{task}_{history}_" + ("base" if variant=="base" else "aux"))
        if variant.startswith("w"):
            c.alg.kwargs.aux_weight = float(variant[1:].replace("p", "."))
    c.seed = int(seed)
    return c
