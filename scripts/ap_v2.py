import os,sys,json,subprocess,time,traceback,itertools
from datetime import datetime
from pathlib import Path
runs=Path('DIdata/runs')
old=runs/'ap_suite_v1'
out=runs/'ap_suite_v2'
m=json.loads((old/'manifest.json').read_text())
def status(msg):
    line=datetime.now().astimezone().isoformat()+' '+msg
    print(line,flush=True)
    (out/'status.txt').write_text(line)
def run(path,stage,script,*args,cpu=False):
    path.mkdir(parents=True,exist_ok=True)
    status(str(path.relative_to(out))+' '+stage)
    with (path/(stage+'.log')).open('a') as log:
        subprocess.run([sys.executable,'-u','scripts/'+script,*map(str,args)],stdout=log,stderr=log,check=True,
                       env=dict(os.environ,JAX_PLATFORMS='cpu' if cpu else 'cuda'))
def probe(tag,model,skip=3):
    seed,t,h,v=tag.split('_')
    dest=out/f'probes{skip}'/tag
    if not (dest/'results.json').exists():
        run(dest,'probe','ap_probe_v2.py',t,h,model,dest,skip,cpu=True)
    d=json.loads((dest/'results.json').read_text())
    assert len(d)==3 and all(len(v['per_episode'])==30 for v in d.values())
def prev(seed,key):
    return Path(m['seed1'][key]) if seed==1 else old/f'{seed}_{key}'
for seed,key in itertools.product((2,3),m['seed1']):
    probe(f'{seed}_{key}',prev(seed,key)/'vae/50000')
exec(compile(Path('scripts/ap_v2_jobs.py').read_text(),'scripts/ap_v2_jobs.py','exec'))
