#!/usr/bin/env python3
"""
Head tests under the v8 prompt.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List
import json

import torch as t
from problem_sets import MAIN_PROBLEMS
from shared import load_model, tokenize_prompt
from metrics import (
    extract_answer,
    count_reasoning_markers,
    summarize_results,
    normalize_number,
    ANSWER_PATTERNS_BASE,
)

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DEVICE = "cuda" if t.cuda.is_available() else "cpu"
DTYPE = t.float16 if DEVICE == "cuda" else t.float32
ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "results" / "activation_patching"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_JSON = OUTPUT_DIR / "quality_assessment_v8_heads.json"

REASONING_TEMPLATE = (
    "Think step-by-step to solve this problem. Show your reasoning process.\n"
    "End with: Final answer: <number>.\n\n"
    "Question: {prompt}\n\n"
    "Let me think through this step by step:"
)
TEST_PROBLEMS = MAIN_PROBLEMS

MARKER_METHOD = "enumerated_steps+step_word+connectors_v1"

DECODING = {"name": "greedy", "do_sample": False, "temperature": 1.0, "top_p": 1.0}
MAX_NEW_TOKENS = 320

# Top heads from critical_heads.json (Layer 3)
HEADS_TO_TEST = [(3, 4), (3, 0), (3, 1), (3, 2), (3, 3)]


@dataclass
class HeadConfig:
    layer: int
    head: int
def generate_tokens(model, input_ids, max_new_tokens, do_sample, temperature, top_p, eos_token_id, fwd_hooks=None):
    tokens = input_ids.clone()
    finished = t.zeros(tokens.shape[0], dtype=t.bool, device=tokens.device)
    for _ in range(max_new_tokens):
        logits = model.run_with_hooks(tokens, fwd_hooks=fwd_hooks) if fwd_hooks else model(tokens)
        next_logits = logits[:, -1, :] / max(temperature, 1e-6)
        next_token = t.argmax(next_logits, dim=-1, keepdim=True) if not do_sample else t.argmax(next_logits, dim=-1, keepdim=True)
        tokens = t.cat([tokens, next_token], dim=1)
        if eos_token_id is not None:
            finished |= next_token.squeeze(-1).eq(eos_token_id)
            if t.all(finished):
                break
    return tokens


def decode_response(tokenizer, output_ids, prompt_len):
    gen_ids = output_ids[0, prompt_len:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return text, int(gen_ids.numel())




def get_head_outputs(model, tokens, layer):
    with t.no_grad():
        _, cache = model.run_with_cache(tokens)
    return cache[f"blocks.{layer}.attn.hook_z"].clone()


def patch_single_head_hook(layer, head, source_attn):
    def hook_fn(attn_output, hook):
        seq_len = min(attn_output.shape[1], source_attn.shape[1])
        attn_output[:, :seq_len, head, :] = source_attn[:, :seq_len, head, :]
        return attn_output
    return hook_fn




def assess_head(model, tokenizer, head_cfg: HeadConfig):
    print("\n" + "=" * 70)
    print(f"TESTING HEAD: L{head_cfg.layer}H{head_cfg.head}")
    print("=" * 70)

    results = []
    for i, problem in enumerate(TEST_PROBLEMS, 1):
        print(f"\n[{i}/{len(TEST_PROBLEMS)}] {problem['prompt']}")
        print(f"  Expected: {problem['answer']}")

        reasoning_prompt = REASONING_TEMPLATE.format(prompt=problem["prompt"])
        baseline_prompt = problem["prompt"]

        reasoning_ids = tokenize_prompt(tokenizer, reasoning_prompt).to(model.cfg.device)
        baseline_ids = tokenize_prompt(tokenizer, baseline_prompt).to(model.cfg.device)

        source_heads = get_head_outputs(model, baseline_ids, head_cfg.layer)
        hook_name = f"blocks.{head_cfg.layer}.attn.hook_z"
        hook_fn = patch_single_head_hook(head_cfg.layer, head_cfg.head, source_heads)

        baseline_output = generate_tokens(
            model,
            reasoning_ids,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=DECODING["do_sample"],
            temperature=DECODING["temperature"],
            top_p=DECODING["top_p"],
            eos_token_id=tokenizer.eos_token_id,
        )
        baseline_text, baseline_tokens = decode_response(
            tokenizer,
            baseline_output,
            reasoning_ids.shape[1],
        )

        intervened_output = generate_tokens(
            model,
            reasoning_ids,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=DECODING["do_sample"],
            temperature=DECODING["temperature"],
            top_p=DECODING["top_p"],
            eos_token_id=tokenizer.eos_token_id,
            fwd_hooks=[(hook_name, hook_fn)],
        )
        intervened_text, intervened_tokens = decode_response(
            tokenizer,
            intervened_output,
            reasoning_ids.shape[1],
        )

        baseline_answer = extract_answer(baseline_text, ANSWER_PATTERNS_BASE, normalize_number, fallback=r"\b-?\d+\.?\d*\b")
        intervened_answer = extract_answer(intervened_text, ANSWER_PATTERNS_BASE, normalize_number, fallback=r"\b-?\d+\.?\d*\b")

        baseline_markers = count_reasoning_markers(baseline_text)
        intervened_markers = count_reasoning_markers(intervened_text)

        baseline_correct = baseline_answer == problem["answer"]
        intervened_correct = intervened_answer == problem["answer"]

        print(
            f"  Base: {baseline_tokens}t, {baseline_markers}m, "
            f"ans={baseline_answer} {'pass' if baseline_correct else 'fail'}"
        )
        print(
            f"  Intv: {intervened_tokens}t ({intervened_tokens - baseline_tokens:+d}), "
            f"{intervened_markers}m ({intervened_markers - baseline_markers:+d}), "
            f"ans={intervened_answer} {'pass' if intervened_correct else 'fail'}"
        )

        results.append(
            {
                "problem": problem["prompt"],
                "expected_answer": problem["answer"],
                "baseline": {
                    "text": baseline_text,
                    "tokens": baseline_tokens,
                    "reasoning_markers": baseline_markers,
                    "extracted_answer": baseline_answer,
                    "correct": baseline_correct,
                },
                "intervened": {
                    "text": intervened_text,
                    "tokens": intervened_tokens,
                    "reasoning_markers": intervened_markers,
                    "extracted_answer": intervened_answer,
                    "correct": intervened_correct,
                },
                "changes": {
                    "token_reduction": baseline_tokens - intervened_tokens,
                    "marker_reduction": baseline_markers - intervened_markers,
                    "maintained_correctness": baseline_correct and intervened_correct,
                },
            }
        )

    summary = summarize_results(results, marker_method=MARKER_METHOD)
    print("\nSUMMARY:")
    print(f"Token reduction: {summary['avg_token_reduction']:.1f}")
    print(f"Marker reduction: {summary['avg_marker_reduction']:.1f}")
    print(f"Baseline accuracy: {summary['baseline_accuracy']:.2f}")
    print(f"Intervened accuracy: {summary['intervened_accuracy']:.2f}")
    print(f"Maintained: {summary['maintained_accuracy']:.2f}")
    print(f"Verdict: {summary['verdict']}")

    return {
        "head": {"layer": head_cfg.layer, "head": head_cfg.head},
        "summary": summary,
        "detailed_results": results,
    }


def main():
    print("\n" + "=" * 70)
    print("V8 HEAD-LEVEL PATCH TEST")
    print("=" * 70)

    model, tokenizer = load_model(MODEL_NAME, DEVICE, DTYPE)
    all_results = []

    for layer, head in HEADS_TO_TEST:
        result = assess_head(model, tokenizer, HeadConfig(layer, head))
        all_results.append(result)

    OUTPUT_JSON.write_text(json.dumps({"strategies": all_results}, indent=2), encoding="utf-8")
    print(f"Saved: {OUTPUT_JSON}")


if __name__ == "__main__":
    t.set_grad_enabled(False)
    main()
