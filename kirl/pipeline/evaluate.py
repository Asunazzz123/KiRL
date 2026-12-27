"""GSM8K exact-answer evaluation over a loadable model export."""

import torch
from accelerate import PartialState

from ..reward.reward.gsm8k_reward import gsm8k_reward
from .models import load_model, load_tokenizer


@torch.inference_mode()
def evaluate_accuracy(source, dataset, *, dtype, generation, batch_size, limit, device):
    state = PartialState()
    tokenizer = load_tokenizer(source, "left")
    model = load_model(source, dtype).eval().to(device)
    count = min(len(dataset), limit)
    if not count:
        raise ValueError("Accuracy evaluation requires a nonempty evaluation split")
    indices = range(state.process_index, count, state.num_processes)
    correct = 0
    for start in range(0, len(indices), batch_size):
        rows = [dataset[i] for i in indices[start : start + batch_size]]
        inputs = tokenizer([r["prompt"] for r in rows], padding=True, return_tensors="pt").to(device)
        generated = model.generate(**inputs, use_cache=True, **generation)
        texts = tokenizer.batch_decode(generated[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)
        correct += int(sum(gsm8k_reward(texts, [r["solution"] for r in rows])))
    total = torch.tensor(correct, device=device)
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(total)
    return {"accuracy": total.item() / count, "correct": total.item(), "examples": count}
