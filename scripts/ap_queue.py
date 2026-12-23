import os,sys,json,subprocess,fcntl,time
from pathlib import Path
from datetime import datetime

r=Path('DIdata/runs')
o=r/'ap_suite_v1'
o.mkdir(parents=True,exist_ok=True)
lock=(o/'queue.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
os.environ.update(PYTHONPATH='.',JAX_PLATFORMS='cuda',XLA_PYTHON_CLIENT_PREALLOCATE='false',
 TF_NUM_INTEROP_THREADS='2',TF_NUM_INTRAOP_THREADS='2',OPENBLAS_NUM_THREADS='1',WANDB_MODE='offline',
 LD_LIBRARY_PATH=os.path.expanduser("~/.mujoco/mujoco210/bin") + ":/usr/lib/wsl/lib:" + os.getenv("LD_LIBRARY_PATH", ""),MUJOCO_PY_FORCE_CPU='1',MPLBACKEND='Agg')
os.environ.pop('WANDB_API_KEY',None)
def status(s):
    line=datetime.now().astimezone().isoformat()+' '+s
    print(line,flush=True)
    (o/'status.txt').write_text(line)
def run(tag,script,*args,cpu=False):
    status(tag)
    with (o/(tag+'.log')).open('a') as log:
        subprocess.run([sys.executable,'-u','scripts/'+script,*map(str,args)],stdout=log,stderr=log,
                       env=dict(os.environ,JAX_PLATFORMS='cpu' if cpu else 'cuda'),check=True)
try:
    m=json.loads(Path('results/ap_suite_v1/manifest.json').read_text())
    m['seed1']={g:str(o/('1_'+g)) for g in m['seed1']}
    m['encoders']={g:str(Path(p)/'vae/50000') for g,p in m['seed1'].items()}
    (o/'manifest.json').write_text(json.dumps(m,indent=2))
    run('0_seed1','ap_train.py','0_seed1')
    for group,path in m['encoders'].items():
        task,h,_=group.split('_')
        dest=o/'probes'/group
        if not (dest/'results.json').exists():
            run('1_probe_'+group,'ap_probe.py',task,h,path,dest,cpu=True)
    run('2_square','ap_analysis.py','square',cpu=True)
    for phase in ('3_seeds','4_lambda'):
        run(phase,'ap_train.py',phase)
    run('5_statistics','ap_analysis.py','summary',cpu=True)
    status('COMPLETE')
except Exception:
    status('FAILED '+(o/'status.txt').read_text())
    raise
