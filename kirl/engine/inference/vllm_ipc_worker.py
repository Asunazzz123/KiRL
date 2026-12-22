# Stage 1: Reuse the develop CUDA IPC transport for rank-local rollout workers.
"""The receiving process for rank-local vLLM CUDA IPC."""

import json
import sys
import traceback
from functools import partial
from multiprocessing.connection import Listener

import torch

from .cuda_ipc import import_cuda_buffer
from .vllm_ipc import _gpu_uuid


@torch.no_grad()
def _load_chunk(model, handle, entries, allowed_missing_prefixes):
    device_index = torch.cuda.current_device()
    buffer = import_cuda_buffer(handle, device_index)
    for name, shape, offset, count in entries:
        tensor = buffer.narrow(0, offset, count).view(shape)
        loaded = model.load_weights([(name, tensor)])
        if not loaded and not name.startswith(allowed_missing_prefixes):
            raise RuntimeError(f"vLLM did not load policy parameter {name!r}.")
    # load_weights copies into model-owned tensors. Complete those reads
    # before acknowledging and dropping the worker's IPC buffer view.
    torch.cuda.current_stream(device_index).synchronize()
    return len(entries)


def _serve_slots(peer, engine, config):
    """Submit replacements immediately after a decode step frees any sequences."""
    active = set()
    while True:
        for job in peer.recv():
            engine.submit_slot(job, config)
            active.add(job.index)
        if not active:
            peer.send((True, None))
            return
        completed = []
        while not completed:
            completed = engine.step_slots(config)
        for index, _ in completed:
            active.remove(index)
        peer.send((True, completed))


def _serve(conn, engine, allowed_missing_prefixes, listener):
    version = 0
    pending_version = None
    chunks = count = 0
    while True:
        try:
            command, payload = conn.recv()
        except EOFError:
            return

        try:
            if command == "close":
                conn.send((True, None))
                return
            if command == "slots":
                config, required_version = payload
                if pending_version is not None or required_version != version:
                    raise RuntimeError(f"Slot policy version mismatch: {required_version} vs {version}")
                # The rank-local control connection stays reserved for weight updates.
                conn.send((True, listener.address))
                with listener.accept() as peer:
                    try:
                        _serve_slots(peer, engine, config)
                    except Exception:
                        peer.send((False, traceback.format_exc()))
                        return
                continue
            if command == "generate":
                prompts, config, required_version = payload
                if pending_version is not None or required_version != version:
                    raise RuntimeError(f"vLLM cannot generate with policy version {required_version}.")
                result = engine.generate(prompts, config)
            elif command == "begin":
                if pending_version is not None or payload != version + 1:
                    raise RuntimeError("Unexpected vLLM weight update version.")
                pending_version = payload
                chunks = count = 0
                result = pending_version
            elif command == "chunk":
                update_version, sequence, handle, entries = payload
                if update_version != pending_version or sequence != chunks + 1:
                    raise RuntimeError("Unexpected vLLM weight chunk sequence.")
                [loaded] = engine._engine.apply_model(
                    partial(_load_chunk, handle=handle, entries=entries,
                            allowed_missing_prefixes=allowed_missing_prefixes)
                )
                chunks += 1
                count += loaded
                result = (pending_version, chunks, loaded)
            elif command == "finish":
                if pending_version is None or payload != (pending_version, chunks, count) or not count:
                    raise RuntimeError("Cannot publish an incomplete vLLM weight update.")
                version, pending_version = pending_version, None
                result = (version, chunks, count)
            else:
                raise ValueError(f"Unknown vLLM CUDA IPC command {command!r}.")
            conn.send((True, result))
        except Exception:
            conn.send((False, traceback.format_exc()))
            return


def _execution_settings(llm):
    """Report vLLM's resolved settings. Individual batches can still fall back to eager."""
    config = getattr(llm.llm_engine, "vllm_config", None)
    compilation = getattr(config, "compilation_config", None)
    mode = getattr(compilation, "mode", None)
    graph = getattr(compilation, "cudagraph_mode", None)
    return {
        "event": "vllm.execution_settings",
        "enforce_eager": getattr(getattr(config, "model_config", None), "enforce_eager", None),
        "compile_mode": getattr(mode, "name", mode),
        "backend": getattr(compilation, "backend", None),
        "cudagraph_mode": getattr(graph, "name", graph),
        "capture_sizes": getattr(compilation, "cudagraph_capture_sizes", None),
    }


def main():
    # Stage 6: record the isolated worker runtime alongside its startup diagnostics.
    import vllm
    from .vllm_engine import vLLMEngine

    print(json.dumps({"python": sys.version, "torch": torch.__version__,
                      "vllm": vllm.__version__, "cuda": torch.version.cuda}), flush=True)
    socket_path, config, allowed_missing = sys.argv[1:]
    with Listener(socket_path, family="AF_UNIX") as listener, listener.accept() as conn:
        try:
            llm = vllm.LLM(**json.loads(config))
            print(json.dumps(_execution_settings(llm), default=str), flush=True)
            engine = vLLMEngine(llm)
            uuid = _gpu_uuid(torch.device("cuda", 0))
        except Exception:
            conn.send((False, traceback.format_exc()))
            return
        conn.send((True, uuid))
        _serve(conn, engine, tuple(json.loads(allowed_missing)), listener)


if __name__ == "__main__":
    main()
