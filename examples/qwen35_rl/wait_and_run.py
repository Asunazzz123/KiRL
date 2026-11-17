"""Start the authorized run only after verified preparation and vLLM installation."""
import json
import os
import subprocess
import time
from pathlib import Path

root = Path(os.environ.get('KIRL_PROJECT', '/root/autodl-tmp/KiRL'))
output = Path(os.environ.get('KIRL_RUN', '/root/autodl-tmp/qwen35-4b'))
output.mkdir(parents=True, exist_ok=True)
status = output / 'launch-status.json'
deadline = time.monotonic() + 10800
while time.monotonic() < deadline:
    prepared = (output / 'model-manifest.json').exists() and (output / 'train.json').exists()
    # uv installs dist-info with the environment; import-check only after that.
    metadata = list((root / '.venv-rollout/lib').glob('python*/site-packages/vllm-*.dist-info'))
    ready = False
    if metadata:
        check = subprocess.run([str(root / '.venv-rollout/bin/python'), '-c',
            'import torch,vllm; print(torch.__version__,vllm.__version__)'],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90)
        ready = check.returncode == 0
        (output / 'rollout-import.log').write_text(check.stdout)
    status.write_text(json.dumps({'state': 'waiting', 'model_prepared': prepared,
                                  'vllm_ready': ready, 'time': time.time()}))
    if prepared and ready:
        status.write_text(json.dumps({'state': 'running', 'time': time.time()}))
        train_python = root / '.venv-gpu/bin/python'
        for name, python in [('trainer', train_python), ('rollout', root / '.venv-rollout/bin/python')]:
            freeze = subprocess.run(['/root/.local/bin/uv', 'pip', 'freeze', '--python', str(python)],
                                    capture_output=True, text=True, check=True)
            (output / f'{name}-environment.txt').write_text(freeze.stdout)
        subprocess.run([str(train_python), str(root / 'examples/qwen35_rl/supervise.py')], check=True)
        status.write_text(json.dumps({'state': 'finished', 'time': time.time(),
                                      'result': json.loads((output / 'exit.json').read_text())}))
        break
    time.sleep(30)
else:
    status.write_text(json.dumps({'state': 'preparation_timeout', 'time': time.time()}))
    raise TimeoutError('Preparation did not complete within three hours')
