"""Sequential closed-loop evaluation of the selected State BC checkpoint."""
import argparse
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
import jax
from openx.utils.evaluate import load_checkpoint
from openx.envs.robomimic import RobomimicEnv
from openx.envs.wrappers import wrap_env

p = argparse.ArgumentParser()
p.add_argument('--episodes', type=int, default=200)
p.add_argument('--task', default='can', choices=['can','square'])
p.add_argument('--root', default='DIdata/runs/can_state_bc_full_seed1')
p.add_argument('--output', default='eval_results.json')
args = p.parse_args()
root = Path(args.root)
tf.config.set_visible_devices([], 'GPU')
np.random.seed(1)
alg, state, stats, config = load_checkpoint(str(root/'policy'), 100000)
env = wrap_env(RobomimicEnv(f'DIdata/{args.task}/mh/low_dim.hdf5', use_image_obs=False, horizon=400),
    config.structure.to_dict(), stats[args.task + '_mh'], n_obs=1, n_action=1, exec_horizon=1)
predict = jax.jit(alg.predict)
rng = jax.random.key(1)
results = []
output = root / args.output
if output.exists():
    prior=json.loads(output.read_text())
    assert prior['seed']==int(config.seed) and prior['checkpoint']==100000 and prior['horizon']==400
    results=prior['trials']
    assert [v['episode'] for v in results]==list(range(len(results)))
    advance=jax.jit(lambda k:jax.random.split(k)[0])
    for _ in range(sum(v['length'] for v in results)):
        rng=advance(rng)
for ep in range(len(results),args.episodes):
    np.random.seed(10000+ep)
    obs, _ = env.reset()
    success, reward_sum = False, 0.0
    for step in range(400):
        rng, key = jax.random.split(rng)
        batch = {'observation': jax.tree.map(lambda x: np.asarray(x, dtype=np.float32)[None], obs)}
        action = np.asarray(predict(state, batch, key))[0]
        assert np.isfinite(action).all()
        obs, reward, done, trunc, info = env.step(action)
        reward_sum += float(reward)
        success = success or bool(info.get('success', False))
        if done or trunc:
            break
    results.append(dict(episode=ep, success=success, length=step+1, reward=reward_sum))
    report = dict(checkpoint=100000, seed=int(config.seed), horizon=400, episodes=len(results),
                  success_rate=float(np.mean([r['success'] for r in results])), trials=results)
    output = root / args.output
    temporary = output.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2))
    temporary.replace(output)
    print(f'Episode {ep+1}/{args.episodes}: success={success}, running rate={report["success_rate"]:.3f}', flush=True)
env.close()
