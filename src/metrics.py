import re
import math
from collections import Counter


ANSWER_RE = re.compile(r"Answer\s*:\s*(-?\d+)", re.IGNORECASE)
INT_RE = re.compile(r"-?\d+")


def parse_answer(text: str):
    if text is None:
        return None

    m = ANSWER_RE.search(text)
    if m:
        try:
            return int(m.group(1))
        except Exception:
            return None

    nums = INT_RE.findall(text)
    if nums:
        try:
            return int(nums[-1])
        except Exception:
            return None

    return None


def exact_match(pred, gold):
    return pred == gold


def majority_vote(parsed_answers, scores=None):
    """
    parsed_answers: list of parsed ints or None
    scores: optional list of float scores, same length
    Returns selected answer and winning count.
    """
    valid = [(i, a) for i, a in enumerate(parsed_answers) if a is not None]
    if not valid:
        return None, 0

    counts = Counter(a for _, a in valid)
    max_count = max(counts.values())
    tied = [ans for ans, c in counts.items() if c == max_count]

    if len(tied) == 1 or scores is None:
        return tied[0], max_count

    best_ans = None
    best_score = -float("inf")
    for ans in tied:
        idxs = [i for i, a in valid if a == ans]
        mean_score = sum(scores[i] for i in idxs) / len(idxs)
        if mean_score > best_score:
            best_score = mean_score
            best_ans = ans

    return best_ans, max_count


def safe_mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else float("nan")
