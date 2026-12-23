import tensorflow as tf

def mask_history(ep, n_obs):
    n = tf.shape(ep['action'])[0]
    mask = tf.range(n)[:, None] + tf.range(1-n_obs, 1)[None, :] >= 0
    ep['obs_mask'] = mask
    ep['observation']['state'] = tf.where(mask[..., None], ep['observation']['state'], 0)
    return ep
