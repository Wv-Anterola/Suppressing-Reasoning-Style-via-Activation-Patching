# Making a language model skip the step-by-step

Ask `Qwen2.5-1.5B-Instruct` a small arithmetic question and tell it to think step by step, and it writes a long answer. This project copies part of the model's internal state from the plain question into the step-by-step version, a method called activation patching. The replies get much shorter and the answers stay right.

A later check shows that most of this has a simple cause: the copy overwrites the instruction to think step by step. The model is not being switched out of a reasoning mode. It mostly no longer sees the request.

![Reply length and reasoning words before and after patching](results/activation_patching/figures/quality_comparison.png)

## What came out

| 25 arithmetic questions | Step by step | Patched at layers 2, 3 and 6 |
|---|---|---|
| Average reply length in tokens | 173.6 | 94.9 |
| Different reasoning words used, of 13 | 5.6 | 2.4 |
| Right answers | 23 | 25 |

Two more right answers out of 25 is too few to say that patching helps accuracy.

- **One layer is enough.** Patching layer 2, 3 or 6 alone cuts 77, 77 and 70 tokens. All three together cut 80 in the same run.
- **Early layers matter most.** On five prompts, patching any tested layer from 0 to 10 cut 69 to 92 tokens. Layer 14 cut 32, and layers 18 and later cut 8 to 12.
- **No single attention head does it.** The best head tested, head 4 in layer 3, cut 4 tokens.
- **Harder questions shrink less.** On 12 harder questions the replies went from 193 to 142 tokens, with all 12 right both ways.

## The check that explains it

The first runs never compared patching with simply deleting the instruction. A second run did, on 500 questions with the same model:

| 500 questions | Average tokens | Right |
|---|---|---|
| Step-by-step prompt | 193 | 94% |
| Instruction deleted, nothing patched | 152 | 92% |
| Patched from the plain question, one layer | 138 to 149 | 91% to 93% |
| Patched from a different question | 163 to 193 | 42% to 45% |

Deleting the instruction gives most of the shortening. Patching adds a little more. Patching from a different question makes the model answer that other question up to 27% of the time, so the copy carries the question itself and not just a style.

## What this does not show

- It is one small model on short arithmetic questions.
- The layers and the prompt wording were picked by trying many settings on the same 25 questions. The 500-question run is the fairer estimate.
- An answer counts as right when the number read from the reply matches. Nobody graded the reasoning.
- Reasoning words are counted from a fixed list, so they measure wording and not thought.

## Run it

```bash
pip install -r requirements.txt
python code/quality_assessment_v8.py
```

This downloads the model and needs a graphics card to finish in reasonable time. The tests need neither, only `pytest`, `numpy` and `scipy`:

```bash
python -m pytest -q
```

They recompute every saved answer, word count and summary from the saved replies, and check the numbers on this page.

## Where things are

- `code/quality_assessment_v8.py` is the main run. Files ending in `v7`, `strategies`, `hook_result`, `prompt_tuned`, `baseline` and the two `quality_search` files are the earlier tries that led to it.
- `code/layer_sweep.py`, `quality_assessment_single_layers.py`, `quality_assessment_heads.py` and `quality_assessment_hardset.py` make the results in the list above.
- `code/prompt_activation_compare.py`, `attention_category_analysis.py`, `generation_phase_analysis.py` and `logit_lens_probe.py` look inside the model.
- `code/shared.py` and `metrics.py` hold the code the scripts have in common.
- `results/activation_patching/` has the saved replies and figures. `results/controls.csv` has the 500-question run; its code is not in this repository yet.
