"""Conservative final-answer extraction and paired, all-example metrics."""

from collections import Counter
from fractions import Fraction
import re
from statistics import median

DECIMAL = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+"
NUMBER = re.compile(rf"([+-]?\s*(?:{DECIMAL}))(?:\s*/\s*([+-]?(?:{DECIMAL})))?")
CUE = re.compile(r"\b(?:final )?answer\s*(?:is|:)\s*", re.I)


def number(value):
    """Parse a single signed decimal, grouped integer or fraction exactly."""
    value = value.strip().replace("−", "-").replace("$", "").replace("£", "").replace("€", "")
    match = NUMBER.fullmatch(value.strip())
    if not match:
        raise ValueError(f"Invalid numeric answer {value!r}")
    numerator, denominator = match.groups(default="1")
    return Fraction(re.sub(r"[\s,]", "", numerator)) / Fraction(denominator.replace(",", ""))


def gold(solution):
    if "####" not in solution:
        raise ValueError("Missing GSM8K answer delimiter")
    return str(number(solution.rsplit("####", 1)[1]))


def extract(text):
    """Use a marked answer first, then an explicit conclusion or final equation."""
    text = text.strip().replace("−", "-").replace("**", "").replace("\\,", "")
    text = re.sub(r"\\(?:d?frac)\{([-+\d.,]+)\}\{([\d.,]+)\}", r"\1/\2", text)
    text = re.sub(r"\\boxed\{([^{}]+)\}", r"#### \1", text)
    if "####" in text:
        tail = text.rsplit("####", 1)[1].strip()
        method = "marked"
    elif CUE.search(text):
        tail = CUE.split(text)[-1].strip()
        method = "conclusion"
    elif text:
        tail = text.splitlines()[-1].rsplit("=", 1)[-1].strip()
        method = "last_line"
    else:
        return None, "unparsed"
    tail = CUE.sub("", tail).strip()
    if not tail:
        return None, "unparsed"
    tail = tail.splitlines()[0].strip()
    for symbol in ("\\(", "\\)", "\\[", "\\]", "\\$", "$", "£", "€", "`"):
        tail = tail.replace(symbol, "")
    tail = tail.strip().rstrip(".!").strip()
    # Accept a single number embedded in a short conclusion, including units.
    # Reject lists, incomplete equations, malformed commas and ambiguous ranges.
    matches = list(NUMBER.finditer(tail))
    if len(matches) == 1:
        match = matches[0]
        before, after = tail[:match.start()].strip(), tail[match.end():].strip()
        if (re.fullmatch(r"[a-zA-Z ',:()]*", before)
                and re.fullmatch(r"%?(?:[a-zA-Z][a-zA-Z /',()-]*)?", after)):
            try:
                return str(number(match[0])), method
            except (ValueError, ZeroDivisionError):
                pass
    return None, "unparsed"


def score(record, expected):
    if record["stop"] == "timeout":
        prediction, method = None, "timeout"
    elif record["stop"] == "limit" or record["context_truncated"]:
        prediction, method = None, "truncated"
    else:
        prediction, method = extract(record["text"])
    return {"answer": prediction, "method": method, "correct": prediction == expected}


def compare(left, right):
    if left.keys() != right.keys() or not left:
        raise ValueError("Paired scores need identical nonempty ID sets")
    counts = Counter(dict(both_correct=0, lost=0, gained=0, both_wrong=0,
                          valid_pairs=0, agree=0))
    for index, a in left.items():
        b = right[index]
        if a["correct"]:
            counts["both_correct" if b["correct"] else "lost"] += 1
        else:
            counts["gained" if b["correct"] else "both_wrong"] += 1
        if a["answer"] is not None and b["answer"] is not None:
            counts["valid_pairs"] += 1
            counts["agree"] += a["answer"] == b["answer"]
    return dict(counts, n=len(left))


def summarize(scores, timings, sessions):
    methods = Counter(row["method"] for row in scores.values())
    correct = sum(row["correct"] for row in scores.values())
    return {
        "n": len(scores), "correct": correct, "accuracy": correct / len(scores),
        "methods": dict(sorted(methods.items())),
        "timing_requests": len(timings),
        "prompt_tps": median(r["prompt_per_second"] for r in timings),
        "decode_tps": median(r["predicted_per_second"] for r in timings),
        "latency_ms": median(r["latency_ms"] for r in timings),
        "load_s": median(s["load_s"] for s in sessions),
        "peak_bytes": max(s["peak_bytes"] for s in sessions),
    }
