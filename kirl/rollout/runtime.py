"""Generate grouped responses with optional scheduling across a whole window."""

from dataclasses import dataclass, replace

from ..engine.inference.base import GenerationBackend, GenerationConfig, GenerationOutput


@dataclass
class RolloutWindow:
    prompts: list[str]
    outputs: list[GenerationOutput] | None = None


class RolloutRuntime:
    def __init__(self, backend: GenerationBackend, config: GenerationConfig, tokenizer):
        self.backend = backend
        self.config = config
        self.tokenizer = tokenizer

    def window(self, batches):
        if getattr(self.backend, "slots_per_worker", None) is not None:
            return RolloutWindow([p for prompts, _ in batches for p in prompts])
        return None

    def _generate(self, prompts):
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=False)
        # EOS can double as padding. Only the attention mask distinguishes them.
        tokens = [ids[mask.bool()].tolist() for ids, mask in zip(enc["input_ids"], enc["attention_mask"])]
        return self.backend.generate(tokens, self.config)

    def generate(self, prompts, window: RolloutWindow | None, offset: int):
        if window is None:
            return self._generate(prompts)
        if window.outputs is None:
            window.outputs = self._generate(window.prompts)
        # SlotManager returns prompt-major order. Preserve microbatch-local padding.
        size = self.config.num_return_sequences
        return [
            replace(out, prompt_index=out.prompt_index - offset)
            for out in window.outputs[offset * size : (offset + len(prompts)) * size]
        ]
