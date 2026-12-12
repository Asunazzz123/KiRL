"""Run the experiment with bounded storage and cgroup-memory monitoring."""
import json
import os
import signal
import shutil
import subprocess
import time
from pathlib import Path

root = Path(os.environ.get('KIRL_PROJECT', '/root/autodl-tmp/KiRL'))
output = Path(os.environ.get('KIRL_RUN', '/root/autodl-tmp/qwen35-4b'))
output.mkdir(parents=True, exist_ok=True)
log = (output / 'training.log').open('w')
process = subprocess.Popen(['bash', str(root / 'examples/qwen35_rl/run.sh')],
                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
(output / 'training.pid').write_text(str(process.pid))
reason = None
try:
    while process.poll() is None:
        memory = int(Path('/sys/fs/cgroup/memory.current').read_text())
        system_free = shutil.disk_usage('/').free
        data_free = shutil.disk_usage('/root/autodl-tmp').free
        record = dict(time=time.time(), memory_bytes=memory,
                      system_free_bytes=system_free, data_free_bytes=data_free)
        with (output / 'resources.jsonl').open('a') as f:
            f.write(json.dumps(record) + '\n')
        if memory > 220 * 1024**3 or system_free < 3 * 1024**3 or data_free < 6 * 1024**3:
            reason = 'Resource budget exceeded: ' + str(record)
            os.killpg(process.pid, signal.SIGTERM)
            break
        time.sleep(15)
    try:
        code = process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        code = process.wait()
    (output / 'exit.json').write_text(json.dumps({'exit_code': code, 'reason': reason}, indent=2))
finally:
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
    log.close()
