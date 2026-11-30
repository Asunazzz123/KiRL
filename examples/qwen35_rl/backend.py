"""GenerationBackend with explicit acknowledgement after every weight transfer."""
import json
import os
import signal
import subprocess
import time
from dataclasses import asdict
from multiprocessing.connection import Client
from pathlib import Path

import torch
from kirl.engine.inference.base import GenerationBackend, GenerationOutput


class IsolatedVLLMBackend(GenerationBackend):
    def __init__(self, model, output, python, rank):
        self.rank, self.version = rank, 0
        self.output = Path(output)
        self.socket = str(self.output / f'worker-{rank}.sock')
        Path(self.socket).unlink(missing_ok=True)
        self.weight_file = Path('/dev/shm') / f'kirl-{os.getpid()}-weight.pt'
        env = os.environ.copy()
        for key in list(env):
            if key.startswith(('TORCHELASTIC_', 'TORCH_NCCL_')) or key in (
                    'RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE', 'GROUP_RANK',
                    'ROLE_RANK', 'ROLE_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT'):
                env.pop(key, None)
        env['CUDA_VISIBLE_DEVICES'] = str(rank)
        env['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
        # Only trusted, local model-update callbacks use this private worker.
        env['VLLM_ALLOW_INSECURE_SERIALIZATION'] = '1'
        # Calling a venv interpreter does not put its CLI tools on PATH.
        env['PATH'] = str(Path(python).absolute().parent) + os.pathsep + env.get('PATH', '')
        self.log = (self.output / f'vllm-rank{rank}.log').open('w')
        self.process = subprocess.Popen([python, str(Path(__file__).with_name('worker.py')),
            '--model', model, '--socket', self.socket], env=env, stdout=self.log,
            stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + 900
        while not Path(self.socket).exists():
            if self.process.poll() is not None:
                self.close()
                raise RuntimeError(f'vLLM exited: see {self.log.name}')
            if time.monotonic() > deadline:
                self.close()
                raise TimeoutError('vLLM startup exceeded 900s')
            time.sleep(1)
        self.conn = Client(self.socket, family='AF_UNIX')
        self._receive(900)

    def _receive(self, timeout=300):
        if not self.conn.poll(timeout):
            raise TimeoutError(f'vLLM response exceeded {timeout}s')
        result = self.conn.recv()
        if isinstance(result, dict) and 'error' in result:
            raise RuntimeError(result['error'])
        return result

    def _call(self, cmd, payload=None):
        self.conn.send((cmd, payload))
        return self._receive()

    def generate(self, prompt_token_ids, config):
        if getattr(self, "probe", None) is None:
            rows = self._call('generate', (prompt_token_ids, asdict(config)))
        else:
            with self.probe.stage("vllm.generate_rpc"):
                rows = self._call('generate', (prompt_token_ids, asdict(config)))
        with (self.output / f'rollouts-rank{self.rank}.jsonl').open('a') as f:
            for row in rows:
                f.write(json.dumps({'policy_version': self.version, **row}) + '\n')
        return [GenerationOutput(**row) for row in rows]

    def update_weight(self, named_params):
        self._call('begin_update')
        count = 0
        for name, tensor in named_params:
            # At most one full tensor is resident in shared-memory storage.
            torch.save((name, tensor.detach().cpu()), self.weight_file)
            try:
                loaded = self._call('weight', str(self.weight_file))
                if not any(loaded) and not name.startswith('model.visual.'):
                    raise RuntimeError(f'vLLM did not accept policy parameter {name}')
            finally:
                self.weight_file.unlink(missing_ok=True)
            count += 1
        self._call('end_update')
        self.version += 1
        with (self.output / f'sync-rank{self.rank}.jsonl').open('a') as f:
            f.write(json.dumps({'policy_version': self.version, 'parameters': count,
                                'acknowledged': True}) + '\n')

    def close(self):
        if getattr(self, 'process', None) is not None:
            if self.process.poll() is None:
                try:
                    if hasattr(self, 'conn'):
                        self._call('close')
                    self.process.wait(timeout=20)
                except Exception:
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait()
            self.log.close()
            # EngineCore may outlive a worker which failed during initialization.
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        self.weight_file.unlink(missing_ok=True)
        Path(self.socket).unlink(missing_ok=True)
