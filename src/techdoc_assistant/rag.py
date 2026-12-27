"""RAG-пайплайн: индексация документов и ответы на вопросы со ссылками.

Схема работы::

    документы ──► чанки ──► эмбеддинги ──► VectorStore (+ BM25)
                                                   │
    вопрос ──► HybridRetriever ──► top-k чанков ──► промпт ──► LLM ──► Answer
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from techdoc_assistant.chunking import split_documents
from techdoc_assistant.config import Config
from techdoc_assistant.documents import Chunk, Document
from techdoc_assistant.embeddings import Embedder, OllamaEmbedder, SentenceTransformerEmbedder
from techdoc_assistant.llm import LLM, OllamaLLM
from techdoc_assistant.loaders import load_documents
from techdoc_assistant.ollama_client import OllamaClient
from techdoc_assistant.prompts import (
    NO_ANSWER_MARKER,
    VERIFICATION_SYSTEM_PROMPT,
    build_user_prompt,
    build_verification_prompt,
    get_system_prompt,
    is_refusal,
    verification_rejects,
)
from techdoc_assistant.retriever import Hit, HybridRetriever
from techdoc_assistant.vector_store import VectorStore

log = logging.getLogger(__name__)

_CITATION_RE = re.compile(r"\[(\d{1,3})\]")


@dataclass
class Citation:
    number: int
    chunk: Chunk

    @property
    def doc_id(self) -> str:
        return self.chunk.doc_id


@dataclass
class Answer:
    question: str
    text: str
    hits: list[Hit]
    citations: list[Citation] = field(default_factory=list)
    refused: bool = False  # итоговый отказ (с учётом верификатора)
    latency_s: float = 0.0
    raw_answer: str = ""  # ответ генератора ДО верификатора ("" — LLM не вызывалась)
    raw_refused: bool | None = None  # отказ в raw_answer по is_refusal
    verification_rejected: bool = False  # верификатор заменил ответ на маркер отказа
    verification_verdict: str = ""  # сырой текст вердикта верификатора ("" — верификатор не вызывался)
    llm_metrics: dict[str, Any] = field(default_factory=dict)  # счётчики Ollama вызова ответа
    verification_metrics: dict[str, Any] = field(default_factory=dict)  # счётчики Ollama верификатора

    @property
    def context_chunks(self) -> list[Chunk]:
        return [hit.chunk for hit in self.hits]

    @property
    def cited_doc_ids(self) -> list[str]:
        seen: list[str] = []
        for citation in self.citations:
            if citation.doc_id not in seen:
                seen.append(citation.doc_id)
        return seen

    def render(self) -> str:
        """Текст ответа плюс список источников со ссылками — для консоли и Markdown."""
        lines = [self.text.strip(), ""]
        if self.citations:
            lines.append("Источники:")
            for citation in self.citations:
                source = citation.chunk.source.replace("\\", "/")
                url = citation.chunk.link_url()
                lines.append(f"  [{citation.number}] {citation.chunk.label()} — [{source}]({url})")
        return "\n".join(lines).rstrip()


class IndexMismatchError(RuntimeError):
    """Индекс построен другим эмбеддером — векторы несовместимы."""


class RagPipeline:
    """Связывает загрузку, индексацию, поиск и генерацию."""

    def __init__(
        self,
        config: Config | None = None,
        *,
        embedder: Embedder | None = None,
        llm: LLM | None = None,
        store: VectorStore | None = None,
    ):
        self.config = config or Config()
        client: OllamaClient | None = None
        needs_ollama_embeddings = self.config.embeddings.provider == "ollama"
        if embedder is None and needs_ollama_embeddings or llm is None:
            client = OllamaClient(self.config.ollama)
        if embedder is not None:
            self.embedder = embedder
        elif needs_ollama_embeddings:
            self.embedder = OllamaEmbedder(client, self.config.embeddings)  # type: ignore[arg-type]
        else:
            self.embedder = SentenceTransformerEmbedder(self.config.embeddings)
        self.llm: LLM = llm or OllamaLLM(client, self.config.llm)  # type: ignore[arg-type]
        self.store = store or VectorStore(embedder_name=self.embedder.name)
        self.retriever = HybridRetriever(self.store, self.embedder, self.config.retrieval)

    # ------------------------------------------------------------- indexing
    def ingest_documents(self, documents: Iterable[Document]) -> int:
        """Разбить документы на чанки, посчитать эмбеддинги и добавить в индекс.

        Если документ с таким ``doc_id`` уже есть в индексе, его старые фрагменты
        заменяются новыми — повторная индексация не создаёт дублей.
        """
        docs = list(documents)
        doc_ids = {doc.doc_id for doc in docs}
        if self.store.chunks and doc_ids:
            removed = self.store.remove_by_doc_ids(doc_ids)
            if removed:
                log.info("Удалены старые фрагменты переиндексируемых документов: %d", removed)
        chunks = split_documents(docs, self.config.chunking)
        if not chunks:
            self.retriever.refresh()
            return 0
        started = time.perf_counter()
        # Индексируем текст вместе с названием документа и раздела: вопросы часто
        # содержат имя оборудования или раздела, которых нет в самом фрагменте.
        vectors = self.embedder.embed([c.index_text() for c in chunks])
        self.store.embedder_name = self.embedder.name
        self.store.add(chunks, vectors)
        self.retriever.refresh()
        log.info(
            "Проиндексировано %d фрагментов за %.1f с (бэкенд: %s)",
            len(chunks),
            time.perf_counter() - started,
            self.store.backend,
        )
        return len(chunks)

    def ingest_paths(self, paths: Iterable[str | Path]) -> int:
        documents = load_documents(paths)
        log.info("Загружено документов: %d", len(documents))
        return self.ingest_documents(documents)

    def save_index(self, directory: str | Path | None = None) -> Path:
        directory = Path(directory or self.config.index_dir)
        self.store.save(directory)
        meta_path = directory / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        meta["chunking"] = asdict(self.config.chunking)
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return directory

    def load_index(self, directory: str | Path | None = None) -> int:
        directory = Path(directory or self.config.index_dir)
        store = VectorStore.load(directory)
        if store.embedder_name and store.embedder_name != self.embedder.name:
            raise IndexMismatchError(
                f"Индекс в {directory} построен эмбеддером «{store.embedder_name}», "
                f"а сейчас используется «{self.embedder.name}». Переиндексируйте документы "
                "(`techdoc ingest …`) той же моделью или укажите другой каталог через --index-dir."
            )
        meta_path = directory / "meta.json"
        if meta_path.exists():
            saved_chunking = json.loads(meta_path.read_text(encoding="utf-8")).get("chunking")
            current_chunking = asdict(self.config.chunking)
            if saved_chunking and saved_chunking != current_chunking:
                log.warning(
                    "Индекс построен с параметрами разбиения %s, а в конфигурации сейчас %s. "
                    "Фрагменты индекса не изменятся; для чистого эксперимента переиндексируйте документы.",
                    saved_chunking,
                    current_chunking,
                )
        self.store = store
        self.retriever = HybridRetriever(self.store, self.embedder, self.config.retrieval)
        return len(self.store)

    # ---------------------------------------------------------------- query
    def retrieve(self, question: str, top_k: int | None = None) -> list[Hit]:
        return self.retriever.retrieve(question, top_k)

    def ask(self, question: str, top_k: int | None = None) -> Answer:
        started = time.perf_counter()
        question = question.strip()
        hits = self.retrieve(question, top_k) if question else []
        if not hits:
            return Answer(
                question=question,
                text=NO_ANSWER_MARKER,
                hits=[],
                refused=True,
                latency_s=time.perf_counter() - started,
                raw_answer="",
                raw_refused=None,
            )
        chunks = [hit.chunk for hit in hits]
        raw = self.llm.generate(
            get_system_prompt(self.config.answer.prompt_profile),
            build_user_prompt(question, chunks),
        )
        raw_answer = raw.strip()
        llm_metrics = dict(getattr(self.llm, "last_metrics", None) or {})
        raw_refused = is_refusal(raw_answer)
        text = raw_answer
        refused = raw_refused
        verification_rejected = False
        verification_verdict = ""
        verification_metrics: dict[str, Any] = {}
        if self.config.answer.verification and not refused:
            verdict = self.llm.generate(
                VERIFICATION_SYSTEM_PROMPT,
                build_verification_prompt(question, text, chunks),
            )
            verification_verdict = verdict.strip()
            verification_metrics = dict(getattr(self.llm, "last_metrics", None) or {})
            if verification_rejects(verdict):
                text = NO_ANSWER_MARKER
                refused = True
                verification_rejected = True
        citations = [] if refused else _extract_citations(text, chunks)
        return Answer(
            question=question,
            text=text,
            hits=hits,
            citations=citations,
            refused=refused,
            latency_s=time.perf_counter() - started,
            raw_answer=raw_answer,
            raw_refused=raw_refused,
            verification_rejected=verification_rejected,
            verification_verdict=verification_verdict,
            llm_metrics=llm_metrics,
            verification_metrics=verification_metrics,
        )


def _extract_citations(text: str, chunks: list[Chunk]) -> list[Citation]:
    citations: list[Citation] = []
    seen: set[int] = set()
    for match in _CITATION_RE.finditer(text):
        number = int(match.group(1))
        if number in seen or not (1 <= number <= len(chunks)):
            continue
        seen.add(number)
        citations.append(Citation(number=number, chunk=chunks[number - 1]))
    return citations
