"""Detach a reproducible, resumable one-seed run using a source snapshot."""
import json
import shutil
import subprocess
from pathlib import Path

repo = Path(__file__).resolve().parents[1]
out = Path('DIdata/runs/can_image_paper_seed1')
source = out / 'source'
out.mkdir(parents=True, exist_ok=True)
if not source.exists():
    source.mkdir()
    for folder in ('openx', 'configs', 'scripts'):
        shutil.copytree(repo / folder, source / folder, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (out / 'source.diff').write_bytes(subprocess.check_output(['git', 'diff'], cwd=repo))
    (out / 'environment.txt').write_bytes(subprocess.check_output(
        ['python', '-m', 'pip', 'freeze']))
    (out / 'run_manifest.json').write_text(json.dumps({
        'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
        'seed': 1, 'logical_batch_size': 256, 'optimizer_updates_per_vae': 100000,
        'image_microbatch_size': 16, 'gradient_accumulation_factor': 16,
        'augmentation': [0.9, 0.95], 'architecture': 'unchanged author implementation',
        'score_batch': 1024, 'score_passes': 4, 'discard_fraction': 0,
        'resume_note': 'optimizer and model RNG restored; TF input stream restarts, so resumed runs are not bitwise identical',
        'scope': 'Can MH image DemInf scoring; policy training and rollout evaluation not included',
    }, indent=2))
with (out / 'background.log').open('a') as log:
    p = subprocess.Popen(['bash', str(source / 'scripts/run_can_image_paper.sh')],
        cwd=source, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
(out / 'launcher.pid').write_text(str(p.pid))
print('Background process:', p.pid, 'output:', out)
