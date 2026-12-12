"""Exercise scheduler refill, training ownership and the real Unix socket protocol."""

import os
import socket
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from multiprocessing.connection import Client, Listener
from tempfile import TemporaryDirectory
from threading import Event

import pytest
import torch.distributed as dist

from kirl.config import resolve_train_config
from kirl.engine.inference.base import GenerationConfig, GenerationOutput
from kirl.engine.inference.vllm_ipc import VLLMIPCBackend
from kirl.engine.inference.vllm_ipc_worker import _serve, _serve_slots
from kirl.profiler import NullProbe
from kirl.rollout.scheduler import SlotManager, WorkerBatch, schedule

CONFIG = GenerationConfig(num_return_sequences=4, max_new_tokens=8, seed=11, return_logprobs=True)


def batch(address, prompts, slots=2):
    return WorkerBatch(address, slots, 3, CONFIG, prompts, socket.gethostname())


class DecodeEngine:
    """One completion per simulated decode step, newest request first."""

    def __init__(self, slow=None, fast=None):
        self.active = []
        self.seen = []
        self.slow = slow
        self.fast = fast

    def submit_slot(self, job, config):
        self.active.append(job)
        self.seen.append(job.index)
        assert len(self.active) <= 2
        if self.fast and len(self.seen) > 2:
            self.fast.set()

    def step_slots(self, config):
        if self.slow:
            assert self.slow.wait(5)
        job = self.active.pop()
        return [(job.index, GenerationOutput(0, (job.tokens[0], job.sample_index),
                                            log_probs=(-0.1, -0.2)))]


@pytest.fixture
def short_dir():
    # macOS has a 104-byte limit on Unix socket paths.
    with TemporaryDirectory(dir="/tmp") as directory:
        yield directory


def test_refill_before_slowest_request_and_restore_order(short_dir):
    filled = Event()
    engines = [DecodeEngine(slow=filled), DecodeEngine(fast=filled)]
    batches = [batch(os.path.join(short_dir, str(i)), [[i], [i+10]]) for i in range(2)]

    def worker(item, engine, ready):
        with Listener(item.address) as listener:
            ready.set()
            with listener.accept() as peer:
                _serve_slots(peer, engine, CONFIG)

    with ThreadPoolExecutor(2) as pool:
        ready = [Event(), Event()]
        workers = [pool.submit(worker, *args) for args in zip(batches, engines, ready)]
        assert all(event.wait(5) for event in ready)
        results = schedule(batches, 5, NullProbe())
        for future in workers:
            future.result()
    assert sorted(engines[0].seen + engines[1].seen) == list(range(16))
    for rank, rows in enumerate(results):
        assert [(row.prompt_index, row.completion_token_ids) for row in rows] == [
            (i, (prompt, sample)) for i, prompt in enumerate([rank, rank+10]) for sample in range(4)
        ]
        assert all(row.log_probs == (-0.1, -0.2) for row in rows)


def test_slot_contracts():
    item = batch("local", [[1]])
    with pytest.raises(ValueError, match="version"):
        SlotManager([item, replace(item, version=4)])
    with pytest.raises(ValueError, match="one host"):
        SlotManager([item, replace(item, host="another-node")])
    slots = SlotManager([item])
    jobs = slots.acquire(0)
    assert [job.seed for job in jobs] == [11, 12]
    assert not slots.acquire(0)
    result = GenerationOutput(0, (1,), log_probs=(-0.1,))
    slots.complete(0, 0, result)
    with pytest.raises(RuntimeError, match="duplicate"):
        slots.complete(0, 0, result)
    assert len(slots.acquire(0)) == 1
    with pytest.raises(RuntimeError, match="log probabilities"):
        slots.complete(0, 1, replace(result, log_probs=None))


def test_slot_config_and_accumulation(tmp_path):
    from tests.test_grpo_pipeline import Backend, _config, _inputs, pipeline
    from tests.test_train_config import _config as raw_config

    cfg = raw_config(ipc={"slots_per_worker": 2})
    assert resolve_train_config(cfg, external_inputs=True).ipc_options["slots_per_worker"] == 2
    cfg["rollout"]["max_num_seqs"] = 1
    with pytest.raises(ValueError, match="slots_per_worker"):
        resolve_train_config(cfg, external_inputs=True)
    backend = Backend()
    backend.slots_per_worker = 2
    result = pipeline.train_grpo(_config(tmp_path, accumulation=2), **_inputs(), generation_backend=backend)
    assert result.global_step == 2 and result.policy_version == 3
    assert [v for v, _ in backend.generations] == [1, 2]


def test_control_and_data_channels(short_dir):
    """Also runnable with torchrun --nproc-per-node=N -m pytest -q ... -k control_and_data."""
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        dist.init_process_group("gloo")
    rank = dist.get_rank() if distributed else 0
    backend = object.__new__(VLLMIPCBackend)
    backend.slots_per_worker = 2
    backend.slot_group = None
    backend.probe = NullProbe()
    backend.version = 0
    backend.rpc_timeout = 10
    backend._process = None
    backend._work_dir = TemporaryDirectory()
    address = os.path.join(short_dir, "ipc.sock")
    engine = DecodeEngine()

    def serve(listener):
        with listener.accept() as conn:
            _serve(conn, engine, (), listener)

    try:
        with Listener(address) as listener, ThreadPoolExecutor(1) as pool:
            worker = pool.submit(serve, listener)
            backend._conn = Client(address)
            try:
                for _ in range(2):
                    rows = backend.generate([[rank], [rank+10]], CONFIG)
                    assert [row.completion_token_ids for row in rows] == [
                        (token, i) for token in (rank, rank+10) for i in range(4)
                    ]
                backend._call("close")
                worker.result(timeout=5)
            finally:
                backend._abort()
    finally:
        if distributed:
            dist.destroy_process_group()
