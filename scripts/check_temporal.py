import time,json
import numpy as np,tensorflow as tf,jax,optax
from openx.data.transforms import chunk
from openx.data.temporal import mask_history
from openx.algs.temporal_vae import masked_reconstruction
from openx.utils.spec import recursively_instantiate
from openx.data.dataloader import make_dataloader
from configs.quality.vae_can_temporal import get_config

tf.config.set_visible_devices([], 'GPU')
ep=dict(observation={'state':tf.reshape(tf.range(6,dtype=tf.float32),(6,1))},action=tf.reshape(tf.range(6,dtype=tf.float32),(6,1)))
x=mask_history(chunk(ep,4,4),4)
np.testing.assert_array_equal(x['obs_mask'][0],[False,False,False,True])
np.testing.assert_array_equal(x['observation']['state'][3,:,0],[0,1,2,3])
np.testing.assert_array_equal(x['mask'][4],[True,False,False,False])
np.testing.assert_array_equal(x['action'][4,:,0],[4,0,0,0])
# Time duplication must not multiply reconstruction, and padding must have no effect.
pred=np.zeros((2,4,3),np.float32);target=np.ones_like(pred)
assert float(masked_reconstruction(pred,target,np.ones((2,4))))==3
mask=np.array([[1,0,0,0],[1,1,0,0]])
target[:,2:]=999
assert float(masked_reconstruction(pred,target,mask))==3
reports=[]
for kind in ('s','a'):
 for window in (1,4):
    c=get_config(f'{kind},{window}')
    ds,_,_,_=make_dataloader(**c.dataloader.to_dict(),structure=c.structure.to_dict())
    batch=jax.tree.map(lambda x:np.asarray(x),next(iter(ds)))
    assert batch['observation']['state'].shape[1]==c.dataloader.n_obs
    assert batch['action'].shape[1]==c.dataloader.n_action
    alg=recursively_instantiate(c.alg.to_dict());state=alg.init(batch,optax.adam(1e-4),jax.random.key(1))
    if window==1:
        from openx.algs.beta_vae import BetaVAE
        old=BetaVAE._loss(alg,state.params,batch,jax.random.key(2))[0]
        new=alg._loss(state.params,batch,jax.random.key(2))[0]
        np.testing.assert_allclose(old,new,rtol=1e-6)
    step=jax.jit(alg.train_step)
    start=time.time()
    for i in range(20):state,info=step(state,batch,jax.random.key(i))
    loss=float(info['loss']);assert np.isfinite(loss)
    report=dict(kind=kind,window=window,loss=loss,seconds=time.time()-start,parameters=sum(x.size for x in jax.tree.leaves(state.params)))
    reports.append(report);print(report,flush=True)
print('PASS boundary masks, H1/K1 loss equivalence, and all four GPU probes',flush=True)
