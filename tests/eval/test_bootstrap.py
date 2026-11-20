import pytest

from eval.metrics import (
    BOOTSTRAP_SEED,
    MetricsError,
    bootstrap_ci,
    bootstrap_paired_delta_ci,
    per_query_values,
)


def test_ci_brackets_the_mean():
    values = [0.1, 0.4, 0.5, 0.6, 0.9]

    ci = bootstrap_ci(values, resamples=2000)

    assert ci["mean"] == pytest.approx(0.5)
    assert ci["lower"] <= ci["mean"] <= ci["upper"]


def test_ci_is_reproducible_with_the_fixed_seed():
    """A reported interval must not move between runs of identical data (§9)."""
    values = [0.2, 0.4, 0.6, 0.8]

    first = bootstrap_ci(values, resamples=2000)
    second = bootstrap_ci(values, resamples=2000)

    assert first == second


def test_seed_is_actually_plumbed_through():
    """Enough distinct values that the quantiles are seed-sensitive; with only a handful of
    coarse values different seeds legitimately land on the same bounds."""
    values = [n / 97 for n in range(97)]

    default = bootstrap_ci(values, resamples=2000)
    shifted = bootstrap_ci(values, resamples=2000, seed=BOOTSTRAP_SEED + 1)

    assert (default["lower"], default["upper"]) != (shifted["lower"], shifted["upper"])
    assert default["mean"] == pytest.approx(shifted["mean"])


def test_identical_values_give_a_zero_width_interval():
    ci = bootstrap_ci([0.5] * 10, resamples=500)

    assert ci["lower"] == pytest.approx(0.5)
    assert ci["upper"] == pytest.approx(0.5)


def test_more_data_narrows_the_interval():
    narrow = bootstrap_ci([0.4, 0.5, 0.6] * 40, resamples=2000)
    wide = bootstrap_ci([0.4, 0.5, 0.6], resamples=2000)

    assert (narrow["upper"] - narrow["lower"]) < (wide["upper"] - wide["lower"])


def test_single_observation_is_flagged_degenerate():
    """One query cannot support an interval; say so rather than implying precision."""
    ci = bootstrap_ci([0.7])

    assert ci["degenerate"] is True
    assert ci["lower"] == ci["upper"] == pytest.approx(0.7)
    assert ci["n"] == 1


def test_empty_values_rejected():
    with pytest.raises(MetricsError, match="empty set"):
        bootstrap_ci([])


def test_invalid_confidence_rejected():
    with pytest.raises(MetricsError, match="confidence"):
        bootstrap_ci([0.1, 0.2], confidence=1.5)


def test_wider_confidence_gives_wider_interval():
    values = [0.1, 0.3, 0.5, 0.7, 0.9]

    ninety = bootstrap_ci(values, confidence=0.90, resamples=2000)
    ninety_nine = bootstrap_ci(values, confidence=0.99, resamples=2000)

    assert (ninety_nine["upper"] - ninety_nine["lower"]) >= (ninety["upper"] - ninety["lower"])


def test_paired_delta_detects_a_consistent_drop():
    typed = {f"i{n}": 0.8 for n in range(20)}
    asr = {f"i{n}": 0.5 for n in range(20)}

    delta = bootstrap_paired_delta_ci(typed, asr, resamples=2000)

    assert delta["mean"] == pytest.approx(-0.3)
    assert delta["upper"] < 0
    assert delta["excludes_zero"] is True


def test_paired_delta_reports_no_effect_when_noise_dominates():
    typed = {"i1": 0.5, "i2": 0.9, "i3": 0.1, "i4": 0.6}
    asr = {"i1": 0.9, "i2": 0.1, "i3": 0.6, "i4": 0.5}

    delta = bootstrap_paired_delta_ci(typed, asr, resamples=2000)

    assert delta["lower"] < 0 < delta["upper"]
    assert delta["excludes_zero"] is False


def test_paired_delta_requires_identical_query_sets():
    with pytest.raises(MetricsError, match="identical query sets"):
        bootstrap_paired_delta_ci({"i1": 0.5, "i2": 0.5}, {"i1": 0.4})


def test_paired_delta_requires_overlap():
    with pytest.raises(MetricsError, match="No shared queries"):
        bootstrap_paired_delta_ci({"i1": 0.5}, {"other": 0.5})


def test_paired_delta_is_reproducible():
    typed = {f"i{n}": n / 10 for n in range(10)}
    asr = {f"i{n}": (n / 10) - 0.1 for n in range(10)}

    assert bootstrap_paired_delta_ci(typed, asr, resamples=1000) == bootstrap_paired_delta_ci(
        typed, asr, resamples=1000
    )


def test_per_query_values_extracts_one_metric():
    per_query = {"i1": {"mrr": 1.0, "ndcg@10": 0.9}, "i2": {"mrr": 0.5, "ndcg@10": 0.4}}

    assert per_query_values(per_query, "mrr") == {"i1": 1.0, "i2": 0.5}
