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

DEFAULT_MAX_PASSAGES = 5
DEFAULT_MAX_TOKENS = 400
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
    ) -> None:
        self.backend = backend
        self.max_passages = max_passages
        self.max_tokens = max_tokens
        self.context_chars = context_chars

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
            raw = self.backend.complete(SYSTEM_PROMPT, prompt, self.max_tokens)
        except Exception as error:
            # An answer is optional; a failure must not take the search results down (§1).
            logger.warning("Answer generation failed (%s); returning results without an answer", type(error).__name__)
            return Answer(text="", citations=[], model_name=self.backend.model_name, grounded=True)

        return Answer(
            text=raw.strip(),
            citations=[chunk.chunk_id for chunk in selected],
            model_name=self.backend.model_name,
            grounded=True,
        )


def build_prompt(query: str, passages: Sequence[Chunk], context_chars: int) -> str:
    excerpts = []
    for number, chunk in enumerate(passages, start=1):
        text = chunk.text.strip()
        if len(text) > context_chars:
            text = text[:context_chars].rstrip() + "..."
        excerpts.append(f"[{number}] {text}")

    return "\n\n".join(["Excerpts from the user's documents:", *excerpts, f"Question: {query}"])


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

    def complete(self, system: str, user: str, max_tokens: int) -> str:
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
) -> AnswerGenerator:
    """Config-driven selection (§12). Defaults to `none`; an unknown name is an error rather
    than a silent downgrade, and there is no cloud option here by design (§14)."""
    if backend_name in ("none", "", None):
        return NullAnswerGenerator()
    if backend_name == "llama_cpp":
        if not model_path:
            raise ValueError("rag.backend='llama_cpp' requires rag.model_path")
        return GroundedAnswerGenerator(LlamaCppBackend(model_path), max_passages=max_passages)
    raise ValueError(
        f"Unknown rag.backend {backend_name!r}; supported: 'none', 'llama_cpp'"
    )
