"""Detach the authorized image job from the current terminal."""
import subprocess
from pathlib import Path

repo = Path(__file__).resolve().parents[1]
with Path('DIdata/image-background.log').open('a') as log:
    process = subprocess.Popen(
        ['bash', str(repo / 'scripts/background_can_image.sh')],
        cwd=repo, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
        start_new_session=True,
    )
print(process.pid)
