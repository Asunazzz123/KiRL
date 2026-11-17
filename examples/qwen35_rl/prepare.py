"""Download checksum-verified ModelScope weights and original GSM8K data."""
import argparse
import concurrent.futures
import hashlib
import json
import shutil
import os
import time
from pathlib import Path
import requests


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-dir', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    out, target = Path(a.output), Path(a.model_dir)
    out.mkdir(parents=True, exist_ok=True)
    target.mkdir(parents=True, exist_ok=True)
    repo = 'Qwen/Qwen3.5-4B-Base'
    base = 'https://www.modelscope.cn'
    response = requests.get(f'{base}/api/v1/models/{repo}/repo/files',
                            params={'Revision': 'master', 'Recursive': 'true'}, timeout=30)
    response.raise_for_status()
    files = [f for f in response.json()['Data']['Files'] if f['Type'] == 'blob'
             and Path(f['Path']).suffix in ('.json', '.safetensors', '.model', '.txt', '.jinja')]
    needed = sum(max(0, f['Size'] - ((target / f['Path']).stat().st_blocks * 512
                 if (target / f['Path']).exists() else 0)) for f in files)
    if shutil.disk_usage(target).free < needed + 3 * 1024**3:
        raise RuntimeError('Model disk must have model size plus 3 GiB headroom')
    def download(f):
        path = target / f['Path']
        path.parent.mkdir(parents=True, exist_ok=True)
        expected = f['Sha256']
        if path.suffix == '.safetensors':
            block = 16 * 1024**2
            progress = target / '.download-progress' / f['Path']
            progress.mkdir(parents=True, exist_ok=True)
            old_size = path.stat().st_size if path.exists() else 0
            if not list(progress.iterdir()) and old_size < f['Size']:
                for i in range(old_size // block):
                    (progress / str(i)).touch()
            fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
            os.ftruncate(fd, f['Size'])
            url = f"{base}/models/{repo}/resolve/{f['Revision']}/{f['Path']}"
            def fetch(i):
                marker = progress / str(i)
                if marker.exists():
                    return
                start, end = i * block, min((i+1) * block, f['Size']) - 1
                for attempt in range(5):
                    try:
                        with requests.get(url, headers={'Range': f'bytes={start}-{end}'},
                                          stream=True, timeout=(30, 60)) as r:
                            r.raise_for_status()
                            if r.status_code != 206 or not r.headers.get('Content-Range', '').startswith(f'bytes {start}-'):
                                raise RuntimeError('Source did not honor the requested range')
                            pos = start
                            for chunk in r.iter_content(1024**2):
                                if pos + len(chunk) > end + 1:
                                    raise RuntimeError('Oversized range response')
                                os.pwrite(fd, chunk, pos)
                                pos += len(chunk)
                            if pos != end + 1:
                                raise RuntimeError('Incomplete range')
                        marker.touch()
                        return
                    except Exception:
                        if attempt == 4:
                            raise
                        time.sleep(2 ** attempt)
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=8) as lanes:
                    list(lanes.map(fetch, range((f['Size'] + block - 1) // block)))
            finally:
                os.close(fd)
        elif not path.exists() or path.stat().st_size != f['Size']:
            print('DOWNLOAD', f['Path'], f['Size'], flush=True)
            url = f"{base}/models/{repo}/resolve/{f['Revision']}/{f['Path']}"
            with requests.get(url, stream=True, timeout=(30, 180)) as r:
                r.raise_for_status()
                with path.open('wb') as stream:
                    for chunk in r.iter_content(8 * 1024**2):
                        stream.write(chunk)
        digest = hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()
        if path.stat().st_size != f['Size'] or digest != expected:
            raise RuntimeError(f'Checksum mismatch: {path}')
        print('VERIFIED', f['Path'], digest, flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download, files))
    url = 'https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl'
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    rows = [json.loads(line) for line in r.text.splitlines() if line][:128]
    (out / 'train.json').write_text(json.dumps(rows, ensure_ascii=False))
    (out / 'model-manifest.json').write_text(json.dumps(
        {'model': repo, 'source': base, 'files': files, 'dataset_source': url,
         'dataset_sha256': hashlib.sha256(r.content).hexdigest()}, indent=2))
    print('PREPARE_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
