"""Grounded answer generation (ARCHITECTURE.md §12, §14).

Backend decision (previously §18 item 1): **local GGUF inference via llama-cpp-python**. Nothing
leaves the machine — no network call, no cloud fallback. If the backend is absent or fails, the
answer is simply omitted; retrieval results are already complete without it (§1).

Grounding is enforced on both ends: the prompt restricts the model to the supplied passages, and
`Answer.citations` records exactly which chunks were in context, so a claim can always be traced
back to a passage the user can open.
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from voicefind.common.types import Chunk

logger = logging.getLogger(__name__)

NO_ANSWER = "I could not find an answer in your documents."

SYSTEM_PROMPT = (
    "You answer questions strictly from the user's own document excerpts. "
    "Use only the numbered excerpts provided. "
    "Cite the excerpts you used as [1], [2], and so on. "
    f'If the excerpts do not contain the answer, reply exactly: "{NO_ANSWER}" '
    "Never use outside knowledge and never speculate."
)


def system_prompt_for(assistant_name: str | None) -> str:
    """A persona name only changes how the assistant introduces itself; the grounding rules
    above are kept verbatim so a name can never loosen them."""
    if not assistant_name:
        return SYSTEM_PROMPT
    return f"You are {assistant_name}, a private assistant for the user's own files. {SYSTEM_PROMPT}"

DEFAULT_MAX_PASSAGES = 5
# Short answers: on CPU, generation time is dominated by output length.
DEFAULT_MAX_TOKENS = 200
DEFAULT_CONTEXT_CHARS = 1200


@dataclass
class Answer:
    text: str
    citations: list[str] = field(default_factory=list)
    model_name: str = ""
    grounded: bool = True

    @property
    def is_refusal(self) -> bool:
        return self.text.strip() == NO_ANSWER


class CompletionBackend(Protocol):
    """Minimal text-completion surface, so the generator is testable without a model and any
    local runtime can be substituted without touching prompt logic."""

    model_name: str

    def complete(self, system: str, user: str, max_tokens: int) -> str: ...


class AnswerGenerator(Protocol):
    def generate(self, query: str, passages: Sequence[Chunk]) -> Answer: ...


class NullAnswerGenerator:
    """The default. Keeps the query pipeline runnable before a model is configured (§12)."""

    model_name = "none"

    def generate(self, query: str, passages: Sequence[Chunk]) -> Answer:
        return Answer(text="", citations=[], model_name=self.model_name, grounded=True)


class GroundedAnswerGenerator:
    """Builds the grounded prompt and post-processes the result. Backend-agnostic."""

    def __init__(
        self,
        backend: CompletionBackend,
        max_passages: int = DEFAULT_MAX_PASSAGES,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        context_chars: int = DEFAULT_CONTEXT_CHARS,
        assistant_name: str | None = None,
    ) -> None:
        self.backend = backend
        self.max_passages = max_passages
        self.max_tokens = max_tokens
        self.context_chars = context_chars
        self.system_prompt = system_prompt_for(assistant_name)

    def generate(self, query: str, passages: Sequence[Chunk]) -> Answer:
        selected = list(passages)[: self.max_passages]
        if not query.strip() or not selected:
            return Answer(
                text=NO_ANSWER,
                citations=[],
                model_name=self.backend.model_name,
                grounded=True,
            )

        prompt = build_prompt(query, selected, self.context_chars)
        try:
            raw = self.backend.complete(self.system_prompt, prompt, self.max_tokens)
        except Exception as error:
            # An answer is optional; a failure must not take the search results down (§1).
            logger.warning("Answer generation failed (%s); returning results without an answer", type(error).__name__)
            return Answer(text="", citations=[], model_name=self.backend.model_name, grounded=True)

        text = raw.strip()
        return Answer(
            text=text,
            citations=[chunk.chunk_id for chunk in selected],
            model_name=self.backend.model_name,
            grounded=is_grounded(text, [chunk.text for chunk in selected]),
        )


_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def cited_indexes(text: str) -> set[int]:
    """1-based passage numbers referenced as [n] or [n, m] in an answer."""
    return {int(number) for group in _CITATION.findall(text) for number in group.split(",")}


# Measured on real Qwen2.5-1.5B output over this corpus: answers drawn from the passages reused
# 68-71% of their content words, a general-knowledge answer 5%. The threshold sits well clear
# of both.
MIN_LEXICAL_SUPPORT = 0.35

_STOPWORDS = frozenset(
    """the and that this these those with from which what when where while into about over
    under such than then there their they them were been being have does using used uses also
    each other more most many much very just only both either between your yours could would
    should will shall might must cannot""".split()
)
_WORD = re.compile(r"[a-z][a-z-]{3,}")


def _content_words(text: str) -> set[str]:
    words = set()
    for word in _WORD.findall(text.lower()):
        if word in _STOPWORDS:
            continue
        # Crude plural folding is enough here: this is an overlap heuristic, not linguistics.
        words.add(word[:-1] if word.endswith("s") and len(word) > 4 else word)
    return words


def lexical_support(answer: str, passages: Sequence[str]) -> float:
    """Share of the answer's content words that also occur in the passages."""
    answer_words = _content_words(_CITATION.sub(" ", answer))
    if not answer_words:
        return 1.0
    source_words = set().union(*(_content_words(passage) for passage in passages))
    return len(answer_words & source_words) / len(answer_words)


def is_grounded(text: str, passages: Sequence[str]) -> bool:
    """Grounded = the refusal, or an answer that cites a real passage AND draws its vocabulary
    from the passages.

    Both checks are needed. Small local models often ignore the excerpts and answer from their
    own training data, sometimes with no citations at all, and sometimes with list numbering like
    "[1] ... [2] ..." that merely looks like citations. Such an answer must not be presented as
    coming from the user's documents (§12).
    """
    if text.strip() == NO_ANSWER:
        return True
    cites_a_passage = any(1 <= index <= len(passages) for index in cited_indexes(text))
    return cites_a_passage and lexical_support(text, passages) >= MIN_LEXICAL_SUPPORT


def build_prompt(query: str, passages: Sequence[Chunk], context_chars: int) -> str:
    excerpts = []
    for number, chunk in enumerate(passages, start=1):
        text = chunk.text.strip()
        if len(text) > context_chars:
            text = text[:context_chars].rstrip() + "..."
        excerpts.append(f"[{number}] {text}")

    return "\n\n".join(
        [
            "Excerpts from the user's documents:",
            *excerpts,
            f"Question: {query}",
            # Small models follow the instruction nearest the end most reliably, so the format
            # rules are restated here. Measured: ~3x faster and far more consistent citing.
            "Answer in at most 3 short sentences, using only the excerpts above. End every "
            "sentence with the number of the excerpt it came from, like [1] or [2]. If the "
            f'excerpts do not answer the question, reply exactly: "{NO_ANSWER}"',
        ]
    )


class LlamaCppBackend:
    """Local GGUF inference. The model file is a path on this machine; nothing is downloaded at
    call time and no network is used."""

    def __init__(
        self,
        model_path: str | Path,
        context_size: int = 4096,
        threads: int | None = None,
        seed: int = 0,
    ) -> None:
        self.model_path = Path(model_path)
        self.model_name = self.model_path.name
        self.context_size = context_size
        self.threads = threads
        self.seed = seed
        self._llama = None
        # llama.cpp is not thread-safe. The API serves requests from a threadpool, and two
        # overlapping generations on one model corrupted its state and aborted the whole server
        # (GGML_ASSERT in ops.cpp, observed). Generations are serialized: a second request waits.
        self._lock = threading.Lock()

    def complete(self, system: str, user: str, max_tokens: int) -> str:
        with self._lock:
            response = self._ensure_model().create_chat_completion(
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                max_tokens=max_tokens,
                # Deterministic by default: a reported answer should be reproducible.
                temperature=0.0,
            )
        return response["choices"][0]["message"]["content"] or ""

    def _ensure_model(self):
        if self._llama is None:
            if not self.model_path.is_file():
                raise FileNotFoundError(
                    f"No GGUF model at {self.model_path}. Set rag.model_path to a local model "
                    "file; VoiceFind never downloads one for you."
                )
            from llama_cpp import Llama

            kwargs = {
                "model_path": str(self.model_path),
                "n_ctx": self.context_size,
                "seed": self.seed,
                "verbose": False,
            }
            if self.threads is not None:
                kwargs["n_threads"] = self.threads
            self._llama = Llama(**kwargs)
        return self._llama


def build_answer_generator(
    backend_name: str,
    model_path: str | None = None,
    max_passages: int = DEFAULT_MAX_PASSAGES,
    assistant_name: str | None = None,
) -> AnswerGenerator:
    """Config-driven selection (§12). Defaults to `none`; an unknown name is an error rather
    than a silent downgrade, and there is no cloud option here by design (§14)."""
    if backend_name in ("none", "", None):
        return NullAnswerGenerator()
    if backend_name == "llama_cpp":
        if not model_path:
            raise ValueError("rag.backend='llama_cpp' requires rag.model_path")
        return GroundedAnswerGenerator(
            LlamaCppBackend(model_path),
            max_passages=max_passages,
            assistant_name=assistant_name,
        )
    raise ValueError(
        f"Unknown rag.backend {backend_name!r}; supported: 'none', 'llama_cpp'"
    )
