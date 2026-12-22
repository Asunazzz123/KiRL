"""One synchronous policy round, with continuous refill on independent TP=1 workers."""

import random
import socket
import time
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass, replace
from multiprocessing.connection import Client, wait

import torch.distributed as dist

from ..engine.inference.base import GenerationConfig, GenerationOutput


@dataclass(frozen=True)
class WorkerBatch:
    address: str
    capacity: int
    version: int
    config: GenerationConfig
    prompts: list[list[int]]
    host: str


@dataclass(frozen=True)
class Request:
    # The global request index also determines the sample's RNG stream.
    index: int
    owner: int
    prompt_index: int
    sample_index: int
    tokens: list[int]
    seed: int


class SlotManager:
    """Own request placement and restore owner/prompt/sample order on completion."""

    def __init__(self, batches: list[WorkerBatch]):
        first = batches[0]
        self.config = first.config
        self.capacity = []
        self.pending = deque()
        self.active = [{} for _ in batches]
        self.results = []
        self.completed = [0] * len(batches)
        self.tokens = [0] * len(batches)
        group_size = first.config.num_return_sequences
        seed = first.config.seed if first.config.seed is not None else random.getrandbits(63)
        for rank, batch in enumerate(batches):
            if batch.host != first.host:
                raise ValueError("Slot rollout requires all ranks on one host")
            if batch.version != first.version or batch.config != first.config:
                raise ValueError("All rollout workers must share policy version and generation config")
            if batch.capacity < 1 or group_size < 1:
                raise ValueError("Slot capacity and group size must be positive")
            self.capacity.append(batch.capacity)
            self.results.append([None] * (len(batch.prompts) * group_size))
            for prompt_index, prompt in enumerate(batch.prompts):
                for sample_index in range(group_size):
                    index = len(self.pending)
                    self.pending.append(Request(index, rank, prompt_index, sample_index, prompt,
                                                (seed + index) % (2**63)))

    def acquire(self, worker, limit=None):
        active = self.active[worker]
        count = self.capacity[worker] - len(active)
        if limit is not None:
            count = min(count, limit)
        jobs = []
        while self.pending and len(jobs) < count:
            job = self.pending.popleft()
            active[job.index] = job
            jobs.append(job)
        return jobs

    def complete(self, worker, index: int, output: GenerationOutput):
        if index not in self.active[worker]:
            raise RuntimeError(f"Unexpected or duplicate completion {index} from worker {worker}")
        size = len(output.completion_token_ids)
        if not 0 < size <= self.config.max_new_tokens:
            raise RuntimeError(f"Invalid completion length for request {index}")
        if self.config.return_logprobs and (output.log_probs is None or len(output.log_probs) != size):
            raise RuntimeError(f"Missing or misaligned log probabilities for request {index}")
        job = self.active[worker].pop(index)
        offset = job.prompt_index * self.config.num_return_sequences + job.sample_index
        self.results[job.owner][offset] = replace(output, prompt_index=job.prompt_index)
        self.completed[worker] += 1
        self.tokens[worker] += size


def schedule(batches, timeout, probe):
    """Rank zero drives all local worker sockets until the whole update drains."""
    slots = SlotManager(batches)
    # Stripe the initial fill across workers, even when the queue is short.
    initial = [[] for _ in batches]
    for _ in range(max(slots.capacity)):
        if not slots.pending:
            break
        for worker, jobs in enumerate(initial):
            jobs.extend(slots.acquire(worker, limit=1))

    started = time.monotonic()
    last_completion = [started] * len(batches)
    with ExitStack() as stack:
        peers = {}
        for worker, batch in enumerate(batches):
            peer = stack.enter_context(Client(batch.address, family="AF_UNIX"))
            peers[peer] = worker
            peer.send(initial[worker])
        deadlines = {peer: time.monotonic() + timeout for peer in peers}
        while peers:
            remaining = min(deadlines.values()) - time.monotonic()
            ready = wait(peers, timeout=max(0, remaining))
            expired = [worker for peer, worker in peers.items()
                       if peer not in ready and deadlines[peer] <= time.monotonic()]
            if expired:
                raise TimeoutError(f"Timed out waiting for slot workers {expired}")
            for peer in ready:
                worker = peers[peer]
                ok, completed = peer.recv()
                if not ok:
                    raise RuntimeError(f"Slot worker {worker} failed: {completed}")
                if completed is None:
                    if slots.active[worker] or slots.pending:
                        raise RuntimeError("Worker stopped before its requests completed")
                    del peers[peer], deadlines[peer]
                    continue
                if not completed:
                    raise RuntimeError("Empty slot completion message")
                last_completion[worker] = time.monotonic()
                for index, output in completed:
                    slots.complete(worker, index, output)
                peer.send(slots.acquire(worker))
                deadlines[peer] = time.monotonic() + timeout
    end = max(last_completion)
    for worker, count in enumerate(slots.completed):
        probe.metric("rollout.worker_elapsed_seconds", last_completion[worker] - started,
                     unit="s", labels={"worker": str(worker)})
        probe.metric("rollout.worker_tail_wait_seconds", end - last_completion[worker],
                     unit="s", labels={"worker": str(worker)})
        probe.metric("rollout.worker_completions", count, labels={"worker": str(worker)})
        probe.metric("rollout.worker_tokens", slots.tokens[worker], unit="tokens", labels={"worker": str(worker)})
    return slots.results


def generate_slots(backend, prompts, config):
    """Keep token exchange on the CPU. All training ranks enter once per update."""
    group = backend.slot_group
    rank = dist.get_rank(group) if group is not None else 0
    size = dist.get_world_size(group) if group is not None else 1
    try:
        address = backend._call("slots", (config, backend.version))
        local = WorkerBatch(address, backend.slots_per_worker, backend.version, config,
                            [list(prompt) for prompt in prompts], socket.gethostname())
    except Exception as exc:
        # Still enter the collectives so other ranks can abort their workers.
        local = f"Rank {rank} failed to start slot rollout: {exc}"
    batches = [None] * size if rank == 0 else None
    if size > 1:
        dist.gather_object(local, batches, dst=0, group=group)
    else:
        batches = [local]
    results = None
    if rank == 0:
        try:
            for batch in batches:
                if isinstance(batch, str):
                    raise RuntimeError(batch)
            results = schedule(batches, backend.rpc_timeout, backend.probe)
        except Exception as exc:
            results = [f"Slot rollout failed: {type(exc).__name__}: {exc}"] * size
    if size > 1:
        received = [None]
        dist.scatter_object_list(received, results, src=0, group=group)
        result = received[0]
    else:
        result = results[0]
    if isinstance(result, str):
        raise RuntimeError(result)
    return result
