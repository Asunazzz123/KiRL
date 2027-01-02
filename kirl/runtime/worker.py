"""Rank-local training engine for the single-host managed controller."""

import os
import socket
import subprocess
import sys
from collections import deque
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from ..engine.checkpoint import run_on_main
from .controller import ROUND_ACTIONS, ControllerSnapshot, RLState
from .managed import receive, send


@contextmanager
def _connection(runtime):
    """Rank zero starts the CPU process. Every training rank connects to it directly."""
    size = runtime.accelerator.num_processes
    timeout = runtime.args.ddp_timeout
    process = None

    def launch():
        nonlocal process
        if int(os.environ.get("LOCAL_WORLD_SIZE", size)) != size:
            raise ValueError("Managed controller requires all training ranks on one host")
        env = os.environ.copy()
        for key in (
            "RANK",
            "WORLD_SIZE",
            "LOCAL_RANK",
            "LOCAL_WORLD_SIZE",
            "GROUP_RANK",
            "ROLE_RANK",
            "ROLE_WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
        ):
            env.pop(key, None)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, (str(Path(__file__).resolve().parents[2]), env.get("PYTHONPATH")))
        )
        # Short private path also fits the macOS AF_UNIX address limit.
        directory = stack.enter_context(TemporaryDirectory(prefix="kirl-ctl-", dir="/tmp"))
        address = os.path.join(directory, "control.sock")
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(address)
            listener.listen(size)
            fd = listener.fileno()
            process = subprocess.Popen(
                [sys.executable, "-m", "kirl.runtime.managed", str(fd), str(size), str(timeout)],
                env=env,
                pass_fds=(fd,),
            )
        return address, process.pid

    with ExitStack() as stack:
        try:
            address, pid = run_on_main(runtime, launch)
            with socket.socket(socket.AF_UNIX) as sock:
                sock.settimeout(timeout)
                sock.connect(address)
                with sock.makefile("rb") as stream:
                    yield sock, stream, pid
            if process is not None and process.wait(timeout=10):
                raise RuntimeError(f"CPU controller exited with status {process.returncode}")
        finally:
            if process is not None and process.poll() is None:
                # Give the driver a chance to notify peers of an engine exception.
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def _acknowledge(sock, stream, op, result):
    try:
        send(sock, op=op, result=result)
    except BrokenPipeError:
        # A peer can fail while we are still computing. Read the queued abort
        # instead of reporting a secondary write error from the control socket.
        message = receive(stream)
        if message["op"] == "abort":
            raise RuntimeError(message["error"]) from None
        raise


def serve_training(runtime):
    """Run only the stages requested by the CPU controller. Tensors stay off its channel."""
    with _connection(runtime) as (sock, stream, pid), ExitStack() as iteration:
        runtime.controller = ControllerSnapshot(runtime.controller.state, pid)
        send(
            sock,
            rank=runtime.accelerator.process_index,
            state=asdict(runtime.controller.state),
            algorithm=runtime._name,
            # Reject divergent collective paths before evaluation, FSDP or slot generation.
            group_size=runtime.algo_config["group_size"],
            reference=bool(runtime.algo_config["beta"]),
            recompute=runtime.algo_config["recompute_old_log_probs"],
            normalization=runtime.algo_config["advantage_normalization"],
            slots=getattr(runtime._generation_backend, "slots_per_worker", None) is not None,
            max_rounds=runtime.max_rounds,
            loader_length=len(runtime.loader),
            cursor=runtime._cursor(runtime.state.global_step),
            publish_initial=runtime.publish_initial,
        )
        runtime.logger.info(
            "Training worker rank=%s connected to CPU RLController pid=%s",
            runtime.accelerator.process_index,
            pid,
            extra={"event": "controller.connected", "all_ranks": True},
        )
        windows = runtime.windows()
        while True:
            message = receive(stream)
            op = message["op"]
            if op == "abort":
                raise RuntimeError(message["error"])
            try:
                result = None
                if op == "start":
                    runtime.start()
                    result = runtime.control.should_training_stop
                elif op == "prepare":
                    state = RLState(**message["state"])
                    if state != runtime.controller.checkpoint():
                        raise RuntimeError("Controller and training worker have different committed states")
                    window = next(windows)
                    result = {"length": len(window), "stop": runtime.control.should_training_stop}
                elif op == "collect":
                    state = runtime.controller.state
                    runtime.controller = ControllerSnapshot(state, pid, "collecting")
                    iteration.enter_context(runtime.round_context(state))
                    runtime.begin_round()
                    pending = deque(runtime.collect(window, state))
                    if not pending or len(pending) != len(window):
                        raise RuntimeError("Expected one experience batch per microbatch")
                    result = [runtime.sample_count(batch) for batch in pending]
                elif op == "update":
                    runtime.controller = replace(runtime.controller, phase="training")
                    loss, result = runtime.update_window(pending)
                elif op == "publish":
                    runtime.controller = replace(runtime.controller, phase="publishing")
                    runtime.publisher.publish()
                elif op == "commit":
                    runtime.controller = ControllerSnapshot(RLState(**message["state"]), pid)
                    runtime.finish_round()
                    iteration.close()
                    epoch_end = runtime.account_round(loss)
                    result = runtime.round_requests(epoch_end)
                elif op in ROUND_ACTIONS:
                    runtime.perform_action(op, loss)
                    result = runtime.round_requests(epoch_end)
                elif op == "end":
                    output = runtime.end()
                    _acknowledge(sock, stream, op, None)
                    reply = receive(stream)
                    if reply["op"] != "done":
                        raise RuntimeError(reply.get("error", "CPU controller did not confirm shutdown"))
                    return output
                else:
                    raise RuntimeError(f"Unknown controller command {op!r}")
                _acknowledge(sock, stream, op, result)
            except Exception as exc:
                with suppress(OSError):
                    send(sock, error=f"{type(exc).__name__}: {exc}")
                raise
