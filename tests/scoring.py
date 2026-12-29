"""How each script read its answers and counted its markers."""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

import metrics  # noqa: E402

_BY_FILE = {
    "quality_assessment_baseline.py": {
        "markers": "presence",
        "marker_list": "REASONING_MARKERS",
        "patterns": "",
        "normalize": "",
        "fallback": r"\b\d+\.?\d*\b",
    },
    "quality_assessment_strategies.py": {
        "markers": "presence",
        "marker_list": "REASONING_MARKERS",
        "patterns": "",
        "normalize": "",
        "fallback": r"\b\d+\.?\d*\b",
    },
    "quality_assessment_hook_result.py": {
        "markers": "presence",
        "marker_list": "REASONING_MARKERS",
        "patterns": "",
        "normalize": "",
        "fallback": r"\b\d+\.?\d*\b",
    },
    "quality_search_grid.py": {
        "markers": "presence",
        "marker_list": "REASONING_MARKERS",
        "patterns": "",
        "normalize": "",
        "fallback": r"\b\d+\.?\d*\b",
    },
    "quality_search_targeted.py": {
        "markers": "presence",
        "marker_list": "REASONING_MARKERS",
        "patterns": "base",
        "normalize": "",
        "fallback": r"\b-?\d+\.?\d*\b",
    },
    "quality_assessment_prompt_tuned.py": {
        "markers": "presence",
        "marker_list": "prompt_tuned",
        "patterns": "long",
        "normalize": "v6",
        "fallback": r"-?\d+\.?\d*",
    },
    "quality_assessment_v7.py": {
        "markers": "new",
        "marker_list": "",
        "patterns": "base",
        "normalize": "number",
        "fallback": r"\b-?\d+\.?\d*\b",
    },
    "quality_assessment_v8.py": {
        "markers": "new",
        "marker_list": "",
        "patterns": "base",
        "normalize": "number",
        "fallback": r"\b-?\d+\.?\d*\b",
    },
    "quality_assessment_hardset.py": {
        "markers": "new",
        "marker_list": "",
        "patterns": "base",
        "normalize": "number",
        "fallback": r"\b-?\d+\.?\d*\b",
    },
    "quality_assessment_heads.py": {
        "markers": "new",
        "marker_list": "",
        "patterns": "base",
        "normalize": "number",
        "fallback": r"\b-?\d+\.?\d*\b",
    },
    "quality_assessment_single_layers.py": {
        "markers": "new",
        "marker_list": "",
        "patterns": "base",
        "normalize": "number",
        "fallback": r"\b-?\d+\.?\d*\b",
    },
}

_MARKER_LISTS = {
    "REASONING_MARKERS": metrics.REASONING_MARKERS,
    "prompt_tuned": metrics.MARKERS_WITH_FINAL_ANSWER,
}
_PATTERNS = {"base": metrics.ANSWER_PATTERNS_BASE, "long": metrics.ANSWER_PATTERNS_LONG}
_NORMALIZE = {"v6": metrics.normalize_v6, "number": metrics.normalize_number}


def _check(name):
    if name not in _BY_FILE:
        raise AssertionError(f"unknown scoring source {name!r}")
    return _BY_FILE[name]


def answer(name, text):
    cfg = _check(name)
    patterns = _PATTERNS.get(cfg["patterns"], ())
    normalize = _NORMALIZE.get(cfg["normalize"])
    return metrics.extract_answer(text, patterns, normalize, cfg["fallback"])


def markers(name, text):
    cfg = _check(name)
    if cfg["markers"] == "presence":
        return metrics.count_markers_presence(text, _MARKER_LISTS[cfg["marker_list"]])
    return metrics.count_reasoning_markers(text)
