"""Isolated single-GPU vLLM worker. Weights travel through bounded DRAM files."""
import argparse
import os
import traceback
from multiprocessing.connection import Listener
from pathlib import Path


def load_one(model, path):
    import torch
    name, tensor = torch.load(path, map_location='cpu', weights_only=True)
    loaded = model.load_weights([(name, tensor)])
    return list(loaded) if loaded is not None else []


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--socket', required=True)
    p.add_argument('--model', required=True)
    a = p.parse_args()
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, dtype='bfloat16', tensor_parallel_size=1,
              distributed_executor_backend='uni', gpu_memory_utilization=0.4,
              max_model_len=1024, max_num_seqs=4, max_num_batched_tokens=1024,
              enforce_eager=True, enable_sleep_mode=True, language_model_only=True,
              enable_prefix_caching=False, seed=42)
    llm.sleep(level=2)
    weights_ready = False
    os.umask(0o077)
    with Listener(a.socket, family='AF_UNIX') as listener:
        with listener.accept() as conn:
            conn.send({'ready': True})
            while True:
                cmd, payload = conn.recv()
                try:
                    if cmd == 'generate':
                        prompts, config = payload
                        if not weights_ready:
                            llm.wake_up(tags=['weights'])
                            llm.collective_rpc('reload_weights')
                        llm.wake_up()
                        params = SamplingParams(n=config['num_return_sequences'],
                            max_tokens=config['max_new_tokens'], temperature=config['temperature'],
                            top_p=config['top_p'], logprobs=0, seed=config.get('seed'))
                        rows = []
                        for i, result in enumerate(llm.generate(
                                [{'prompt_token_ids': ids} for ids in prompts], params, use_tqdm=False)):
                            for completion in result.outputs:
                                ids = completion.token_ids
                                rows.append(dict(prompt_index=i, completion_token_ids=tuple(ids),
                                    text=completion.text, finish_reason=completion.finish_reason,
                                    log_probs=tuple(lp[token].logprob for token, lp in zip(ids, completion.logprobs))))
                        llm.sleep(level=2)
                        weights_ready = False
                        conn.send(rows)
                    elif cmd == 'begin_update':
                        llm.wake_up(tags=['weights'])
                        conn.send(True)
                    elif cmd == 'weight':
                        result = llm.apply_model(lambda model: load_one(model, payload))
                        conn.send(result)
                    elif cmd == 'end_update':
                        # Keep new weights on GPU until the next rollout;
                        # level-2 sleep here would discard the synchronized policy.
                        weights_ready = True
                        conn.send(True)
                    elif cmd == 'close':
                        conn.send(True)
                        break
                    else:
                        raise ValueError(cmd)
                except Exception:
                    conn.send({'error': traceback.format_exc()})
                    break
    Path(a.socket).unlink(missing_ok=True)


if __name__ == '__main__':
    main()
