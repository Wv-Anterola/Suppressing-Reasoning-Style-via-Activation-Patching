"""The numbers in README.md, checked against results/."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "activation_patching"
README = (ROOT / "README.md").read_text(encoding="utf-8")


def load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8-sig"))


def mean(rows, side, key):
    return sum(r[side][key] for r in rows) / len(rows)


def cut(strategies):
    return {name: s["summary"]["avg_token_reduction"] for name, s in strategies.items()}


def test_main_table():
    rows = load("quality_assessment_v8.json")["detailed_results"]
    right = [sum(r[side]["correct"] for r in rows) for side in ("baseline", "intervened")]
    tokens = [mean(rows, side, "tokens") for side in ("baseline", "intervened")]
    words = [mean(rows, side, "reasoning_markers") for side in ("baseline", "intervened")]
    assert len(rows) == 25
    assert f"| {tokens[0]:.1f} | {tokens[1]:.1f} |" in README
    assert f"| {words[0]:.1f} | {words[1]:.1f} |" in README
    assert f"| {right[0]} | {right[1]} |" in README


def test_single_layers():
    c = cut({s["config"]["name"]: s for s in load("quality_assessment_v8_single_layers.json")["strategies"]})
    assert f"cuts {c['layer_2']:.0f}, {c['layer_3']:.0f} and {c['layer_6']:.0f} tokens" in README
    assert f"together cut {c['layers_6_2_3']:.0f} in" in README


def test_layer_sweep():
    rows = load("exp2_suppress_reasoning.json")
    c = {int(l): -sum(r["layer_results"][l]["token_change"] for r in rows) / len(rows) for l in rows[0]["layer_results"]}
    early = [v for l, v in c.items() if l <= 10]
    late = [v for l, v in c.items() if l >= 18]
    assert len(rows) == 5
    assert f"cut {min(early):.0f} to {max(early):.0f} tokens" in README
    assert f"Layer 14 cut {c[14]:.0f}, and layers 18 and later cut {min(late):.0f} to {max(late):.0f}" in README


def test_best_head():
    best = max(load("quality_assessment_v8_heads.json")["strategies"], key=lambda s: s["summary"]["avg_token_reduction"])
    assert best["head"] == {"layer": 3, "head": 4}
    assert f"cut {best['summary']['avg_token_reduction']:.0f} tokens" in README


def test_harder_questions():
    rows = load("quality_assessment_v8_hardset.json")["detailed_results"]
    assert len(rows) == 12 and all(r[side]["correct"] for r in rows for side in ("baseline", "intervened"))
    assert f"from {mean(rows, 'baseline', 'tokens'):.0f} to {mean(rows, 'intervened', 'tokens'):.0f} tokens" in README


def test_controls():
    with open(ROOT / "results" / "controls.csv", newline="") as f:
        rows = list(csv.DictReader(f))

    def values(prompt, key, patched):
        return [float(r[key]) for r in rows if r["prompt"] == prompt and bool(r["layer"]) == patched]

    assert all(r["replies"] == "500" for r in rows)
    for prompt in ("steps", "no instruction"):
        (tokens,), (right,) = values(prompt, "tokens", False), values(prompt, "right", False)
        assert f"| {tokens:.0f} | {right:.0%} |" in README
    for prompt in ("plain", "other question"):
        tokens, right = values(prompt, "tokens", True), values(prompt, "right", True)
        assert f"| {min(tokens):.0f} to {max(tokens):.0f} | {min(right):.0%} to {max(right):.0%} |" in README
    assert f"up to {max(values('other question', 'answers the other question', True)):.0%} of the time" in README
