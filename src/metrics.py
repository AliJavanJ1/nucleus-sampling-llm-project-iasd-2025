import random
import re
from typing import Sequence

import numpy as np


def word_tokens(text: str) -> list[str]:
    """Split text into lowercase word and punctuation tokens."""
    return re.findall(r"\w+|[^\w\s]", (text or "").lower(), flags=re.UNICODE)


def has_repeated_suffix(
    text: str,
    min_ng: int = 2,
    max_ng: int = 20,
    min_rep: int = 3,
) -> bool:
    """Return True if text ends in an n-gram repeated at least `min_rep` times."""
    toks = word_tokens(text)
    length = len(toks)
    if length < min_ng * min_rep:
        return False

    max_ng = min(max_ng, length // min_rep)
    for n in range(min_ng, max_ng + 1):
        unit = toks[-n:]
        for r in range(min_rep, length // n + 1):
            if toks[-n * r :] == unit * r:
                return True
    return False


def distinct_trigrams(text: str) -> int:
    """Count unique lowercase word trigrams in `text`."""
    toks = word_tokens(text)
    if len(toks) < 3:
        return 0
    return len({tuple(toks[i : i + 3]) for i in range(len(toks) - 2)})


def approx_self_bleu(
    texts: Sequence[str],
    n_eval: int = 120,
    n_refs: int = 30,
    seed: int = 44,
) -> float:
    """Compute approximate Self-BLEU-4 (higher = less diverse)."""
    from sacrebleu.metrics import BLEU

    bleu = BLEU(effective_order=True)
    rng = random.Random(seed)
    n = len(texts)
    idxs = list(range(n))
    rng.shuffle(idxs)
    idxs = idxs[: min(n_eval, n)]

    scores = []
    for i in idxs:
        hyp = texts[i]
        pool = [texts[j] for j in range(n) if j != i]
        if not pool:
            continue
        refs = pool if len(pool) <= n_refs else rng.sample(pool, n_refs)
        scores.append(bleu.sentence_score(hyp, refs).score / 100.0)

    return float(np.mean(scores)) if scores else float("nan")
