"""Download official MH image datasets using validated, resumable HTTP ranges."""
import concurrent.futures
import json
import time
from pathlib import Path
import requests

ROOT = Path('DIdata')

def download(task):
    url = f'https://downloads.cs.stanford.edu/downloads/rt_benchmark/{task}/mh/image.hdf5'
    path = ROOT / task / 'mh/image.hdf5'
    # Verified against the official server's Content-Length; range replies are checked too.
    total = {'can': 5426502864, 'square': 6959859145}[task]
    parts = path.with_suffix('.parts')
    parts.mkdir(exist_ok=True)
    manifest = parts / 'manifest.json'
    if manifest.exists():
        start = json.loads(manifest.read_text())['prefix']
    else:
        start = path.stat().st_size if path.exists() else 0
        manifest.write_text(json.dumps({'prefix': start, 'total': total, 'url': url}))
    if path.exists() and path.stat().st_size == total:
        return
    assert path.stat().st_size == start
    chunk = (total - start + 7) // 8
    def fetch(index):
        first = start + index * chunk
        last = min(total, first + chunk) - 1
        target = parts / str(index)
        for attempt in range(30):
            size = target.stat().st_size if target.exists() else 0
            if size == last - first + 1:
                return
            try:
                with requests.get(url, headers={'Range': f'bytes={first + size}-{last}'}, stream=True, timeout=(30, 90)) as r:
                    r.raise_for_status()
                    assert r.status_code == 206
                    assert r.headers['Content-Range'] == f'bytes {first + size}-{last}/{total}'
                    with target.open('ab') as f:
                        for data in r.iter_content(1024 * 1024):
                            f.write(data)
            except Exception as error:
                print(task, 'part', index, 'retry', attempt + 1, str(error), flush=True)
                if attempt == 29:
                    raise
                time.sleep(min(120, 10 * (attempt + 1)))
        assert target.stat().st_size == last - first + 1
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(fetch, i) for i in range(8)]
        while not all(f.done() for f in futures):
            done = start + sum(p.stat().st_size for p in parts.iterdir() if p.name.isdigit())
            print(task, round(100 * done / total, 1), '%', done, '/', total, flush=True)
            time.sleep(20)
        for f in futures:
            f.result()
    # Keep original partial and ranged parts until the assembled file is verified.
    import shutil
    assembled = path.with_suffix('.assembled')
    with assembled.open('wb') as out:
        with path.open('rb') as src:
            shutil.copyfileobj(src, out, 1024 * 1024)
        for i in range(8):
            with (parts / str(i)).open('rb') as src:
                shutil.copyfileobj(src, out, 1024 * 1024)
    assert assembled.stat().st_size == total
    import h5py
    with h5py.File(assembled) as f:
        assert len(f['data']) == 300
        for demo in f['data'].values():
            assert demo['obs/agentview_image'].shape[1:] == (84, 84, 3)
    assembled.replace(path)
    print(task, 'download verified', flush=True)

if __name__ == '__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(download, ('can', 'square')))
