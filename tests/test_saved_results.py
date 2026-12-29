"""Recompute every saved answer, marker count and summary from the saved text."""
import json
import math
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
ROOT = HERE.parent
RESULTS = ROOT / "results" / "activation_patching"

from scoring import answer, markers  # noqa: E402
from metrics import summarize_results  # noqa: E402

# (result file, scoring script that produced it)
PAIRS = [
    ("quality_assessment.json", "quality_assessment_v8.py"),
    ("quality_assessment_v2.json", "quality_assessment_strategies.py"),
    ("quality_assessment_v3.json", "quality_assessment_hook_result.py"),
    ("quality_assessment_v4.json", "quality_search_grid.py"),
    ("quality_assessment_v5.json", "quality_search_targeted.py"),
    ("quality_assessment_v6.json", "quality_assessment_prompt_tuned.py"),
    ("quality_assessment_v7.json", "quality_assessment_v7.py"),
    ("quality_assessment_v8.json", "quality_assessment_v8.py"),
    ("quality_assessment_v8_hardset.json", "quality_assessment_hardset.py"),
    ("quality_assessment_v8_heads.json", "quality_assessment_heads.py"),
    ("quality_assessment_v8_single_layers.json", "quality_assessment_single_layers.py"),
]
PAIR_IDS = [p[0] for p in PAIRS]


def _load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8-sig"))


def _eq(a, b):
    if a == b:
        return True
    if (
        isinstance(a, (int, float))
        and isinstance(b, (int, float))
        and not isinstance(a, bool)
        and not isinstance(b, bool)
    ):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
    return False


def blocks(doc):
    """Yield (rows, stored_summary, label) for every row-bearing block in a doc."""
    if doc.get("strategies"):
        for i, s in enumerate(doc["strategies"]):
            if isinstance(s, dict):
                name = s.get("strategy") or (s.get("config") or {}).get("name") or i
                yield s.get("detailed_results", []), s.get("summary"), f"strategies[{i}] {name}"
    elif "detailed_results" in doc:
        yield doc["detailed_results"], doc.get("summary"), "detailed_results"
    elif "results" in doc:
        yield doc["results"], doc.get("summary"), "results"


def test_saved_scoring_sources_exist():
    for _, src in PAIRS:
        assert (ROOT / "code" / src).is_file(), f"missing scoring script {src}"


@pytest.mark.parametrize("result_file,src", PAIRS, ids=PAIR_IDS)
def test_extracted_answers_and_markers(result_file, src):
    doc = _load(result_file)
    cells = 0
    problems = []
    for rows, _summary, label in blocks(doc):
        for i, row in enumerate(rows):
            for role in ("baseline", "intervened"):
                cell = row.get(role)
                if cell is None or "text" not in cell:
                    continue
                cells += 1
                where = f"{result_file}:{label}[{i}] {role}"
                got_ans = answer(src, cell["text"])
                got_mrk = markers(src, cell["text"])
                if got_ans != cell.get("extracted_answer"):
                    problems.append(f"{where} extracted_answer got {got_ans!r} want {cell.get('extracted_answer')!r}")
                if not _eq(got_mrk, cell.get("reasoning_markers")):
                    problems.append(f"{where} reasoning_markers got {got_mrk!r} want {cell.get('reasoning_markers')!r}")
    assert cells > 0, f"{result_file}: no cells found to check"
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("result_file", PAIR_IDS)
def test_block_summaries(result_file):
    doc = _load(result_file)
    checked = 0
    problems = []
    wanted_keys = [
        "avg_token_reduction",
        "avg_marker_reduction",
        "baseline_accuracy",
        "intervened_accuracy",
        "maintained_accuracy",
        "verdict",
    ]
    for rows, stored, label in blocks(doc):
        if not rows or stored is None:
            continue
        if "correct" not in rows[0].get("baseline", {}):
            continue
        checked += 1
        rec = summarize_results(rows)
        for k in wanted_keys:
            if k in stored and not _eq(rec[k], stored[k]):
                problems.append(f"{result_file}:{label} {k} stored {stored[k]!r} recomputed {rec[k]!r}")
    assert checked > 0, f"{result_file}: no summarized blocks found"
    assert not problems, "\n".join(problems)


def test_quality_stats_paired_test():
    from scipy import stats
    import numpy as np

    saved = _load("quality_stats.json")
    doc = _load("quality_assessment.json")
    rows = doc["detailed_results"]

    def paired(baseline, intervened):
        b = np.array(baseline, dtype=float)
        g = np.array(intervened, dtype=float)
        diff = b - g
        t, p = stats.ttest_rel(b, g)
        d = float(diff.mean() / (diff.std(ddof=1) + 1e-9))
        return {
            "n": int(len(diff)),
            "mean_diff": float(diff.mean()),
            "std_diff": float(diff.std(ddof=1)),
            "t_stat": float(t),
            "p_value": float(p),
            "cohens_d": d,
        }

    token_rec = paired(
        [r["baseline"]["tokens"] for r in rows],
        [r["intervened"]["tokens"] for r in rows],
    )
    marker_rec = paired(
        [r["baseline"]["reasoning_markers"] for r in rows],
        [r["intervened"]["reasoning_markers"] for r in rows],
    )

    problems = []
    for label, saved_block, rec in [
        ("token_stats", saved["token_stats"], token_rec),
        ("marker_stats", saved["marker_stats"], marker_rec),
    ]:
        for k, sv in saved_block.items():
            rv = rec.get(k)
            if not _eq(rv, sv):
                problems.append(f"quality_stats.json:{label}.{k} stored {sv!r} recomputed {rv!r}")
    assert not problems, "\n".join(problems)
