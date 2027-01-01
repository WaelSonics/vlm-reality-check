import pytest

from serving_check.compare import decide, mcnemar, newcombe, token_difference


def test_mcnemar_by_hand():
    # 1 lost and 5 gained: 2 * (1 + 6) / 2**6
    assert mcnemar(1, 5) == mcnemar(5, 1) == 14 / 64
    assert mcnemar(0, 0) == mcnemar(4, 4) == 1


def test_against_a_published_example():
    # https://statsdirect.co.uk/help/proportions/paired.htm : both 20, first only 12, second only 2
    assert mcnemar(12, 2) == pytest.approx(0.0129, abs=5e-5)
    low, high = newcombe(20, 2, 12, 16)
    assert (low, high) == (pytest.approx(0.056156, abs=1e-6), pytest.approx(0.329207, abs=1e-6))
    # Changing the two sides mirrors the interval.
    assert newcombe(20, 12, 2, 16) == (pytest.approx(-high), pytest.approx(-low))


@pytest.mark.parametrize(
    "counts, verdict, word",
    [
        ((150, 0, 0, 50), "SAME", "ruled out"),
        ((145, 8, 8, 39), "SAME", "ruled out"),
        ((130, 30, 3, 37), "WORSE", "13.5 points"),
        ((130, 3, 30, 37), "SAME", "ruled out"),  # the server reads better
        ((120, 30, 30, 20), "NOT DECIDED", "Draw more"),
        ((14, 0, 0, 6), "NOT DECIDED", "Draw more"),  # no difference, but only 20 questions
        ((196, 0, 0, 4), "NOT DECIDED", "Too easy"),
        ((20, 0, 0, 180), "NOT DECIDED", "Too hard"),
        ((98, 100, 0, 2), "WORSE", "50.0 points"),  # a clear loss counts on easy questions too
        ((7900, 200, 100, 1800), "SAME", "ruled out"),  # p < 0.01, but a loss of one point
    ],
)
def test_verdicts(counts, verdict, word):
    found, reason, _, _ = decide(*counts)
    assert found == verdict and word in reason


def test_prompt_tokens():
    def text(*pairs):
        return token_difference([({"prompt_tokens": a}, {"prompt_tokens": b}) for a, b in pairs])

    assert text((9, 9), (8, 8)) == "The same on every question."
    assert "+2 tokens on every question" in text((9, 11), (8, 10))
    assert "Different on 2 of 3" in text((900, 400), (800, 400), (5, 5))
    assert "Not known" in text((9, None))
