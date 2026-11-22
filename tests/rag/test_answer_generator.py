from pathlib import Path

import pytest

from voicefind.common.types import Chunk
from voicefind.rag.answer_generator import (
    NO_ANSWER,
    SYSTEM_PROMPT,
    Answer,
    GroundedAnswerGenerator,
    LlamaCppBackend,
    NullAnswerGenerator,
    build_answer_generator,
    build_prompt,
)


def chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="doc1",
        text=text,
        chunk_index=0,
        start_offset=0,
        end_offset=len(text),
    )


PASSAGES = [
    chunk("c1", "Deadlock requires circular wait among processes."),
    chunk("c2", "Breaking any one condition prevents deadlock."),
]


class EchoBackend:
    """Records what it was asked and returns a canned answer."""

    model_name = "test/echo"

    def __init__(self, reply: str = "Deadlock needs circular wait [1]."):
        self.reply = reply
        self.calls: list[tuple[str, str, int]] = []

    def complete(self, system: str, user: str, max_tokens: int) -> str:
        self.calls.append((system, user, max_tokens))
        return self.reply


class ExplodingBackend:
    model_name = "test/exploding"

    def complete(self, system: str, user: str, max_tokens: int) -> str:
        raise RuntimeError("model crashed")


def test_null_generator_is_the_default_backend():
    generator = build_answer_generator("none")

    assert isinstance(generator, NullAnswerGenerator)
    answer = generator.generate("anything", PASSAGES)
    assert answer.text == ""
    assert answer.model_name == "none"


def test_unknown_backend_is_rejected_not_downgraded():
    with pytest.raises(ValueError, match="Unknown rag.backend"):
        build_answer_generator("mystery_cloud")


def test_llama_cpp_backend_requires_a_model_path():
    with pytest.raises(ValueError, match="requires rag.model_path"):
        build_answer_generator("llama_cpp")


def test_there_is_no_cloud_backend_option():
    """§14: sending passages to a cloud service is not reachable through configuration."""
    for name in ("cloud", "cloud_api", "openai", "anthropic", "http"):
        with pytest.raises(ValueError):
            build_answer_generator(name)


def test_generate_returns_answer_with_citations():
    generator = GroundedAnswerGenerator(EchoBackend())

    answer = generator.generate("what causes deadlock", PASSAGES)

    assert isinstance(answer, Answer)
    assert "circular wait" in answer.text
    assert answer.citations == ["c1", "c2"]
    assert answer.model_name == "test/echo"


def test_prompt_contains_only_the_supplied_passages():
    backend = EchoBackend()
    GroundedAnswerGenerator(backend).generate("what causes deadlock", PASSAGES)

    system, user, _ = backend.calls[0]

    assert system == SYSTEM_PROMPT
    assert "circular wait among processes" in user
    assert "[1]" in user and "[2]" in user
    assert "what causes deadlock" in user


def test_cited_answer_is_grounded():
    answer = GroundedAnswerGenerator(EchoBackend("Circular wait is required [2].")).generate("q", PASSAGES)

    assert answer.grounded is True


def test_uncited_answer_is_flagged_ungrounded():
    """Regression: the real 1.5B model answered from its own knowledge with no citations when
    retrieval found nothing relevant. That must not pass as an answer from the documents."""
    reply = "The four conditions for deadlock are mutual exclusion, hold and wait, no preemption."
    answer = GroundedAnswerGenerator(EchoBackend(reply)).generate("q", PASSAGES)

    assert answer.grounded is False
    assert answer.text == reply


def test_citation_to_a_passage_that_was_not_given_is_not_grounding():
    answer = GroundedAnswerGenerator(EchoBackend("Something [7].")).generate("q", PASSAGES)

    assert answer.grounded is False


def test_refusal_counts_as_grounded():
    answer = GroundedAnswerGenerator(EchoBackend(NO_ANSWER)).generate("q", PASSAGES)

    assert answer.is_refusal and answer.grounded


def test_list_numbering_that_looks_like_citations_is_not_grounding():
    """Regression from the real 1.5B model: asked about deadlock over unrelated passages, it
    replied with a general-knowledge list numbered "[1] ... [2] ..." — in-range markers, but
    vocabulary the passages don't contain."""
    unrelated = [
        chunk("c1", "White-box testing derives test cases from the program's control structure."),
        chunk("c2", "Condition testing exercises the logical conditions in a program module."),
        chunk("c3", "Plants adapt to drought with deep roots and thick waxy leaves."),
    ]
    reply = (
        "The four conditions for deadlock are: [1] Mutual exclusion: resources are held by one "
        "process. [2] Hold and wait: a process holds a resource while waiting. [3] No preemption: "
        "a resource cannot be forcibly released."
    )

    answer = GroundedAnswerGenerator(EchoBackend(reply)).generate("deadlock conditions", unrelated)

    assert answer.grounded is False


def test_lexical_support_measures_vocabulary_overlap():
    from voicefind.rag.answer_generator import lexical_support

    passages = ["Attention computes weights over keys and values using scaled dot products."]

    assert lexical_support("Attention computes weights over keys [1].", passages) == 1.0
    assert lexical_support("Deadlock requires mutual exclusion and preemption.", passages) == 0.0


def test_prompt_restates_the_citation_rule_last():
    """Small models follow the final instruction most reliably (measured ~3x faster, cites)."""
    prompt = build_prompt("what is attention", PASSAGES, 1200)

    assert prompt.rstrip().endswith(f'"{NO_ANSWER}"')
    assert "like [1] or [2]" in prompt


def test_cited_indexes_parses_single_and_grouped_markers():
    from voicefind.rag.answer_generator import cited_indexes

    assert cited_indexes("a [1] b [2, 3] c [10]") == {1, 2, 3, 10}
    assert cited_indexes("no markers, and [x] is not one") == set()


def test_assistant_name_sets_the_persona():
    backend = EchoBackend()
    GroundedAnswerGenerator(backend, assistant_name="Jarvis").generate("q", PASSAGES)

    system = backend.calls[0][0]
    assert system.startswith("You are Jarvis")


def test_persona_never_drops_the_grounding_rules():
    """A name changes the introduction only; every grounding rule must survive verbatim."""
    from voicefind.rag.answer_generator import system_prompt_for

    assert SYSTEM_PROMPT in system_prompt_for("Jarvis")
    assert system_prompt_for(None) == SYSTEM_PROMPT
    assert system_prompt_for("") == SYSTEM_PROMPT


def test_build_passes_assistant_name(tmp_path: Path):
    generator = build_answer_generator(
        "llama_cpp", str(tmp_path / "m.gguf"), assistant_name="Jarvis"
    )

    assert generator.system_prompt.startswith("You are Jarvis")


def test_prompt_instructs_refusal_when_unsupported():
    assert NO_ANSWER in SYSTEM_PROMPT
    assert "only the numbered excerpts" in SYSTEM_PROMPT


def test_passage_count_is_capped():
    backend = EchoBackend()
    many = [chunk(f"c{n}", f"passage {n}") for n in range(20)]

    answer = GroundedAnswerGenerator(backend, max_passages=3).generate("q", many)

    assert len(answer.citations) == 3
    assert "passage 3" not in backend.calls[0][1]


def test_long_passages_are_truncated_in_the_prompt():
    long_chunk = chunk("big", "x" * 5000)

    prompt = build_prompt("q", [long_chunk], context_chars=100)

    assert "..." in prompt
    assert len(prompt) < 500


def test_no_passages_yields_the_refusal():
    answer = GroundedAnswerGenerator(EchoBackend()).generate("what causes deadlock", [])

    assert answer.is_refusal
    assert answer.citations == []


def test_blank_query_yields_the_refusal():
    answer = GroundedAnswerGenerator(EchoBackend()).generate("   ", PASSAGES)

    assert answer.is_refusal


def test_backend_failure_degrades_to_no_answer_not_an_exception():
    """§1: answer generation is optional — its failure must not break the search path."""
    answer = GroundedAnswerGenerator(ExplodingBackend()).generate("q", PASSAGES)

    assert answer.text == ""
    assert answer.citations == []


def test_model_refusal_is_detected():
    answer = GroundedAnswerGenerator(EchoBackend(reply=NO_ANSWER)).generate("q", PASSAGES)

    assert answer.is_refusal


def test_llama_backend_never_runs_two_generations_at_once(tmp_path: Path):
    """Regression: overlapping generations on one llama.cpp model crashed the API process."""
    import threading
    import time

    state = {"active": 0, "max_active": 0}
    guard = threading.Lock()

    class FakeLlama:
        def create_chat_completion(self, **kwargs):
            with guard:
                state["active"] += 1
                state["max_active"] = max(state["max_active"], state["active"])
            time.sleep(0.05)
            with guard:
                state["active"] -= 1
            return {"choices": [{"message": {"content": "ok [1]"}}]}

    backend = LlamaCppBackend(tmp_path / "m.gguf")
    backend._llama = FakeLlama()

    workers = [threading.Thread(target=backend.complete, args=("s", "u", 10)) for _ in range(6)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()

    assert state["max_active"] == 1


def test_llama_backend_names_itself_after_the_model_file(tmp_path: Path):
    backend = LlamaCppBackend(tmp_path / "qwen2.5-3b-instruct-q4.gguf")

    assert backend.model_name == "qwen2.5-3b-instruct-q4.gguf"


def test_llama_backend_does_not_load_on_construction(tmp_path: Path):
    """No model load, no download, nothing at import/construct time."""
    backend = LlamaCppBackend(tmp_path / "absent.gguf")

    assert backend._llama is None


def test_llama_backend_missing_model_file_is_explicit(tmp_path: Path):
    backend = LlamaCppBackend(tmp_path / "absent.gguf")

    with pytest.raises(FileNotFoundError, match="never downloads one for you"):
        backend.complete("system", "user", 10)


def test_llama_cpp_runtime_is_importable():
    """The local inference runtime is installed and loadable; this does NOT exercise a model.
    No GGUF file ships with the project, so real generation stays unverified until one is
    supplied via rag.model_path."""
    import llama_cpp

    assert hasattr(llama_cpp, "Llama")
