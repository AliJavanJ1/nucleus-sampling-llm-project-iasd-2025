import math

import pytest

from src.metrics import (
    approx_self_bleu,
    distinct_trigrams,
    has_repeated_suffix,
    word_tokens,
)


def test_word_tokens_lowercases_and_separates_punctuation():
    assert word_tokens("Hello, World! It's 2025.") == [
        "hello",
        ",",
        "world",
        "!",
        "it",
        "'",
        "s",
        "2025",
        ".",
    ]
    assert word_tokens("") == []
    assert word_tokens(None) == []


def test_has_repeated_suffix_detects_degenerate_loops():
    # Exact 3x repetition of a 3-word phrase at the end
    assert has_repeated_suffix("The model said yes we can yes we can yes we can") is True
    # Exact 4x repetition of a bigram
    assert has_repeated_suffix("alpha beta gamma delta gamma delta gamma delta gamma delta") is True
    # Normal non-repeating prose
    assert has_repeated_suffix("The quick brown fox jumps over the lazy dog in the park.") is False
    # Only 2 repeats (< min_rep=3) should not trigger
    assert has_repeated_suffix("once upon a time once upon a time") is False
    # Very short text
    assert has_repeated_suffix("hi hi") is False


def test_distinct_trigrams_counts_unique_word_trigrams():
    assert distinct_trigrams("one two") == 0
    assert distinct_trigrams("one two three four") == 2
    # Repeated loop has far fewer distinct trigrams than same-length diverse text
    looping = "the cat sat " * 6
    diverse = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen"
    assert distinct_trigrams(looping) == 3
    assert distinct_trigrams(diverse) == 16


def test_approx_self_bleu_bounds_and_determinism():
    identical = ["The quick brown fox jumps over the lazy dog."] * 4
    score_identical = approx_self_bleu(identical, seed=44)
    assert score_identical == pytest.approx(1.0, abs=1e-3)

    diverse = [
        "Quantum mechanics describes nature at atomic length scales.",
        "Fresh sourdough bread requires flour, water, salt, and patience.",
        "Alpine glaciers retreated rapidly during the twentieth century.",
        "Jazz musicians improvise melodies over shifting harmonic progressions.",
    ]
    score_a = approx_self_bleu(diverse, seed=44)
    score_b = approx_self_bleu(diverse, seed=44)
    assert score_a == score_b
    assert 0.0 <= score_a < 0.2

    # Single sample has no references -> NaN
    assert math.isnan(approx_self_bleu(["only one sample"]))
