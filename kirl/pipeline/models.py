"""Load the training policy and the matching generation model from one source."""

import os

from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def load_model(source, dtype):
    config = AutoConfig.from_pretrained(source)
    if config.model_type in {"qwen3_5", "qwen3_5_moe"}:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(
            source,
            dtype=dtype,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        )
        model.config.text_config.use_cache = False
        for name, parameter in model.named_parameters():
            if name.startswith("model.visual."):
                parameter.requires_grad_(False)
        backend = os.environ.get("KIRL_QWEN35_OPS", "hf")
        if backend != "hf":
            from ..ops import configure_qwen35_ops

            configure_qwen35_ops(model, backend=backend)
    else:
        model = AutoModelForCausalLM.from_pretrained(source, dtype=dtype)
    model.config.use_cache = False
    return model


def load_tokenizer(source, padding_side):
    tokenizer = AutoTokenizer.from_pretrained(source, padding_side=padding_side)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer
