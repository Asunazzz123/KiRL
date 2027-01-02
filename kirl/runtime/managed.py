"""Single-host CPU controller. This entry point deliberately needs only the standard library."""

import json
import select
import socket
import sys
import time
from contextlib import ExitStack, suppress
from dataclasses import asdict

from .controller import ROUND_ACTIONS, RLController, RLState


def send(sock, **message):
    sock.sendall(json.dumps(message, allow_nan=False).encode() + b"\n")


def receive(stream):
    line = stream.readline()
    if not line:
        raise ConnectionError("CPU controller channel closed unexpectedly")
    return json.loads(line)


def unanimous(values, name):
    first = values[0]
    if any(value != first for value in values[1:]):
        raise RuntimeError(f"Training ranks disagree on {name}: {values}")
    return first


class WorkerGroup:
    """Dispatch one command to every rank before waiting for any response."""

    def __init__(self, peers, timeout):
        self.peers = peers
        self.timeout = timeout

    def call(self, op, **kwargs):
        pending = {sock: rank for rank, (sock, _) in self.peers.items()}
        for sock in pending:
            send(sock, op=op, **kwargs)
        replies = [None] * len(pending)
        deadline = time.monotonic() + self.timeout
        while pending:
            ready, _, _ = select.select(list(pending), [], [], max(0, deadline - time.monotonic()))
            if not ready:
                raise TimeoutError(f"Timed out in {op} waiting for ranks {sorted(pending.values())}")
            for sock in ready:
                rank = pending.pop(sock)
                _, stream = self.peers[rank]
                response = receive(stream)
                if "error" in response:
                    raise RuntimeError(f"Rank {rank} failed during {op}: {response['error']}")
                if response.get("op") != op:
                    raise RuntimeError(f"Rank {rank} did not acknowledge {op}")
                replies[rank] = response["result"]
        return replies

    def start(self):
        return any(self.call("start"))

    def prepare_window(self, state):
        # on_epoch_begin may request a stop on just one rank.
        windows = self.call("prepare", state=asdict(state))
        unanimous([item["length"] for item in windows], "accumulation window length")
        return not any(item["stop"] for item in windows)

    def collect(self):
        # sample_count already accounts for all DP ranks. Never sum it again.
        counts = unanimous(self.call("collect"), "microbatch sample counts")
        if not counts or any(type(n) is not int or n <= 0 for n in counts):
            raise ValueError("Invalid per-microbatch completion counts")
        return sum(counts)

    def update(self):
        return unanimous(self.call("update"), "optimizer skip")

    def publish(self):
        self.call("publish")

    def commit(self, state):
        requests = self.call("commit", state=asdict(state))
        # Logging, evaluation and checkpointing may all enter collectives.
        # Query again after each action so even a rank-only callback is safe.
        for action in ROUND_ACTIONS:
            if any(request[action] for request in requests):
                requests = self.call(action)
        return any(request["stop"] for request in requests)

    def end(self):
        self.call("end")


def run(listener, size, timeout):
    """Rendezvous once, then run exactly one controller until every engine has ended."""
    peers = {}
    with ExitStack() as stack:
        try:
            hellos = []
            listener.settimeout(timeout)
            for _ in range(size):
                sock, _ = listener.accept()
                stack.enter_context(sock)
                sock.settimeout(timeout)
                stream = stack.enter_context(sock.makefile("rb"))
                hello = receive(stream)
                rank = hello.pop("rank")
                if rank in peers or not 0 <= rank < size:
                    raise RuntimeError(f"Invalid or duplicate training rank {rank}")
                peers[rank] = (sock, stream)
                hellos.append(hello)
            listener.close()
            settings = unanimous(hellos, "initial state or training layout")
            controller = RLController(RLState(**settings["state"]))
            controller.fit_group(WorkerGroup(peers, timeout), settings["max_rounds"])
            # A worker must not continue into export until its peers have finished.
            for sock, _ in peers.values():
                send(sock, op="done")
        except Exception as exc:
            for sock, _ in peers.values():
                with suppress(OSError):
                    send(sock, op="abort", error=f"{type(exc).__name__}: {exc}")
            raise


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as server:
        run(server, int(sys.argv[2]), float(sys.argv[3]))
