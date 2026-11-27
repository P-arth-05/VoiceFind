import pytest

from eval.stability import macros, overlap, stability, table


def payload(typed: dict, spoken: dict) -> dict:
    return {
        "results": [
            {"condition": "bm25_only", "query_source": "typed", "rankings": typed},
            {"condition": "bm25_only", "query_source": "asr", "rankings": spoken},
        ]
    }


def test_overlap_counts_shared_documents_in_the_top_k():
    assert overlap(["a", "b", "c"], ["c", "x", "a"], depth=3) == pytest.approx(2 / 3)


def test_stability_separates_queries_with_asr_errors():
    typed = {"i1": ["a", "b"], "i2": ["c", "d"]}
    spoken = {"i1": ["a", "b"], "i2": ["d", "c"]}

    stats = stability(payload(typed, spoken), erroneous={"i2"})["bm25_only"]

    assert stats["identical"] == 0.5
    assert stats["top1"] == 0.5
    assert stats["err_queries"] == 1
    assert stats["err_top1"] == 0.0


def test_table_and_macros_render_valid_names():
    stats = stability(payload({"i1": ["a"]}, {"i1": ["a"]}), erroneous={"i1"})

    assert "tab:stability" in table(stats)
    names = [line.split("{\\")[1].split("}")[0] for line in macros(stats).splitlines()]
    assert names and all(name.isalpha() for name in names)
