import re

# Marker word lists. Differences between lists are results, not noise.
REASONING_MARKERS = [
    "step",
    "first",
    "then",
    "next",
    "therefore",
    "so",
    "thus",
    "because",
    "since",
    "let",
    "consider",
    "we",
    "calculate",
]
MARKERS_WITH_FINAL_ANSWER = REASONING_MARKERS + ["final answer"]
MARKERS_WITH_FIND = REASONING_MARKERS + ["find"]

REASONING_CONNECTORS = [
    "first",
    "second",
    "third",
    "then",
    "next",
    "therefore",
    "thus",
    "because",
    "since",
]

# Answer-reading patterns, tried in order.
ANSWER_PATTERNS_BASE = [
    r"final answer[:\s]+(-?\d+\.?\d*)",
    r"answer is[:\s]+(-?\d+\.?\d*)",
    r"answer[:\s]+(-?\d+\.?\d*)",
]
ANSWER_PATTERNS_LONG = ANSWER_PATTERNS_BASE + [
    r"equals\s+(-?\d+\.?\d*)",
    r"=\s*(-?\d+\.?\d*)",
]


def normalize_v6(value):
    if value is None:
        return None
    s = str(value).strip()
    if s.endswith("."):
        s = s[:-1]
    try:
        val = float(s)
    except ValueError:
        return s
    if abs(val - int(val)) < 1e-6:
        return str(int(val))
    return str(val)


def normalize_number(value):
    if value is None:
        return None
    v = value.strip().rstrip(".,;:")
    if re.fullmatch(r"-?\d+", v):
        return str(int(v))
    if re.fullmatch(r"-?\d+\.\d+", v):
        try:
            as_float = float(v)
        except ValueError:
            return v
        if abs(as_float - int(as_float)) < 1e-9:
            return str(int(as_float))
    return v


def extract_answer(text, patterns=(), normalize=None, fallback=r"\b\d+\.?\d*\b"):
    if patterns:
        lowered = text.lower()
        for pattern in patterns:
            matches = re.findall(pattern, lowered)
            if matches:
                found = matches[-1]
                return normalize(found) if normalize else found
    numbers = re.findall(fallback, text)
    if numbers:
        found = numbers[-1]
        return normalize(found) if normalize else found
    return None


def count_markers_presence(text, markers=REASONING_MARKERS):
    text_lower = text.lower()
    return sum(1 for marker in markers if marker in text_lower)


def count_reasoning_markers(text, connectors=REASONING_CONNECTORS):
    text_lower = text.lower()
    count = 0
    count += len(re.findall(r"^\s*\d+[.)]", text, flags=re.MULTILINE))
    step_by_step = re.findall(r"step[- ]by[- ]step", text_lower)
    text_no_sbs = re.sub(r"step[- ]by[- ]step", " ", text_lower)
    count += len(step_by_step)
    count += len(re.findall(r"\bstep\b", text_no_sbs))
    connector_re = r"\b(" + "|".join(connectors) + r")\b"
    count += len(re.findall(connector_re, text_lower))
    return count


def summarize_results(results, marker_method=None):
    n = len(results)
    avg_token_reduction = sum(r["changes"]["token_reduction"] for r in results) / n
    avg_marker_reduction = sum(r["changes"]["marker_reduction"] for r in results) / n
    baseline_correct_count = sum(1 for r in results if r["baseline"]["correct"])
    intervened_correct_count = sum(1 for r in results if r["intervened"]["correct"])
    maintained_count = sum(1 for r in results if r["changes"]["maintained_correctness"])

    if avg_token_reduction > 20 and avg_marker_reduction > 2 and maintained_count >= n * 0.7:
        verdict = "EFFECTIVE"
    elif avg_token_reduction > 10 and maintained_count >= n * 0.5:
        verdict = "MODERATE"
    else:
        verdict = "WEAK"

    summary = {
        "avg_token_reduction": float(avg_token_reduction),
        "avg_marker_reduction": float(avg_marker_reduction),
        "baseline_accuracy": baseline_correct_count / n,
        "intervened_accuracy": intervened_correct_count / n,
        "maintained_accuracy": maintained_count / n,
        "verdict": verdict,
    }
    if marker_method is not None:
        summary["marker_method"] = marker_method
    return summary
