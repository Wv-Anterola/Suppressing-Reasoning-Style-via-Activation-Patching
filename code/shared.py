from __future__ import annotations

from typing import Optional

import torch as t
from transformer_lens import HookedTransformer


def load_model(model_name: str, device: str, dtype: t.dtype, *, detail: Optional[str] = None):
    print(f"Loading {model_name}...")
    model = HookedTransformer.from_pretrained(
        model_name,
        device=device,
        dtype=dtype,
    )
    model.eval()
    tokenizer = getattr(model, "tokenizer", None)
    if tokenizer is None:
        raise RuntimeError("Model tokenizer not available.")
    if detail == "layers":
        print(f"Loaded model ({model.cfg.n_layers} layers)")
    elif detail == "heads":
        print(f"Loaded model ({model.cfg.n_heads} heads per layer)")
    else:
        print("Loaded model")
    return model, tokenizer


def tokenize_prompt(tokenizer, prompt: str):
    if hasattr(tokenizer, "apply_chat_template"):
        messages = [{"role": "user", "content": prompt}]
        try:
            tokens = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt",
            )
        except TypeError:
            ids = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
            )
            tokens = t.tensor([ids], dtype=t.long)
    else:
        tokens = tokenizer(prompt, return_tensors="pt")["input_ids"]
    return tokens


def safe_softmax(logits: t.Tensor) -> t.Tensor:
    logits = t.nan_to_num(logits, nan=-1e9, posinf=1e9, neginf=-1e9)
    logits = t.clamp(logits, min=-1e4, max=1e4)
    logits = logits - logits.max(dim=-1, keepdim=True).values
    exp = t.exp(logits)
    denom = exp.sum(dim=-1, keepdim=True)
    return exp / t.clamp(denom, min=1e-9)


def sample_next_token(logits: t.Tensor, top_p: float) -> t.Tensor:
    probs = safe_softmax(logits)
    if top_p >= 1.0:
        return t.multinomial(probs, num_samples=1)
    sorted_probs, sorted_indices = t.sort(probs, descending=True)
    cumulative = t.cumsum(sorted_probs, dim=-1)
    sorted_probs[cumulative > top_p] = 0
    denom = sorted_probs.sum(dim=-1, keepdim=True)
    if (denom == 0).any():
        return t.argmax(probs, dim=-1, keepdim=True)
    sorted_probs = sorted_probs / denom
    sampled = t.multinomial(sorted_probs, num_samples=1)
    return sorted_indices.gather(-1, sampled)


def manual_generate(
    model,
    input_ids: t.Tensor,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
    eos_token_id: Optional[int] = None,
    fwd_hooks=None,
    max_patch_steps: Optional[int] = None,
) -> t.Tensor:
    tokens = input_ids.clone()
    finished = t.zeros(tokens.shape[0], dtype=t.bool, device=tokens.device)
    for step in range(max_new_tokens):
        use_hooks = bool(fwd_hooks) and (max_patch_steps is None or step < max_patch_steps)
        if use_hooks:
            logits = model.run_with_hooks(tokens, fwd_hooks=fwd_hooks)
        else:
            logits = model(tokens)
        next_logits = logits[:, -1, :] / max(temperature, 1e-6)
        if do_sample:
            next_token = sample_next_token(next_logits, top_p)
        else:
            next_token = t.argmax(next_logits, dim=-1, keepdim=True)
        tokens = t.cat([tokens, next_token], dim=1)
        if eos_token_id is not None:
            finished |= next_token.squeeze(-1).eq(eos_token_id)
            if t.all(finished):
                break
    return tokens


def generate_tokens(
    model,
    input_ids: t.Tensor,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
    eos_token_id: Optional[int] = None,
    fwd_hooks=None,
    max_patch_steps: Optional[int] = None,
) -> t.Tensor:
    if fwd_hooks:
        return manual_generate(
            model,
            input_ids,
            max_new_tokens,
            do_sample,
            temperature,
            top_p,
            eos_token_id,
            fwd_hooks,
            max_patch_steps,
        )
    try:
        output = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            return_type="tokens",
        )
        if isinstance(output, list):
            output = output[0]
        if isinstance(output, str):
            raise TypeError("generate returned string")
        return output
    except TypeError:
        return manual_generate(
            model,
            input_ids,
            max_new_tokens,
            do_sample,
            temperature,
            top_p,
            eos_token_id,
            [],
        )


def decode_response(tokenizer, output_ids, prompt_len):
    gen_ids = output_ids[0, prompt_len:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return text, int(gen_ids.numel())


def count_generated_tokens(output_ids, prompt_len):
    return int(output_ids.shape[1] - prompt_len)


def compute_patch_span(prompt_len, patch_mode):
    if patch_mode == "prompt_all":
        return 0, prompt_len
    if patch_mode.startswith("prompt_tail_"):
        tail = int(patch_mode.split("_")[-1])
        return max(0, prompt_len - tail), prompt_len
    if patch_mode.startswith("prompt_head_"):
        head = int(patch_mode.split("_")[-1])
        return 0, min(prompt_len, head)
    return 0, prompt_len


def patch_layer_hook(layer, source_by_layer, alpha, patch_start, patch_end):
    def hook_fn(activations, hook):
        seq_len = min(activations.shape[1], source_by_layer[layer].shape[1])
        end = min(seq_len, patch_end)
        start = min(patch_start, end)
        if start >= end:
            return activations
        if alpha >= 1.0:
            activations[:, start:end, :] = source_by_layer[layer][:, start:end, :]
        else:
            activations[:, start:end, :] = (
                (1.0 - alpha) * activations[:, start:end, :]
                + alpha * source_by_layer[layer][:, start:end, :]
            )
        return activations

    return hook_fn


def get_head_outputs(model, tokens, layers):
    with t.no_grad():
        _, cache = model.run_with_cache(tokens)
    outputs = {}
    for layer in layers:
        hook_name = f"blocks.{layer}.attn.hook_z"
        outputs[layer] = cache[hook_name].clone()
    return outputs


def patch_head_hook(layer, head, source_attn):
    def hook_fn(attn_output, hook):
        seq_len = min(attn_output.shape[1], source_attn[layer].shape[1])
        attn_output[:, :seq_len, head, :] = source_attn[layer][:, :seq_len, head, :]
        return attn_output

    return hook_fn
