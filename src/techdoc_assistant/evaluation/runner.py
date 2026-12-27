"""Прогон оценочного набора через пайплайн и сводный отчёт."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from techdoc_assistant.documents import Chunk
from techdoc_assistant.evaluation import metrics as m
from techdoc_assistant.evaluation.dataset import EvalSample
from techdoc_assistant.evaluation.judge import JudgeVerdict, LLMJudge
from techdoc_assistant.markdown_utils import truncate_markdown
from techdoc_assistant.rag import Answer, RagPipeline

log = logging.getLogger(__name__)


@dataclass
class SampleResult:
    sample_id: str
    question: str
    answer: str
    refused: bool
    retrieved_docs: list[str]
    retrieved_chunks: list[str]
    cited_docs: list[str]
    recall_at_k: float
    hit_rate: float
    mrr: float
    token_f1: float
    must_include_coverage: float
    citation_precision: float
    citation_recall: float
    refusal_correct: bool
    latency_s: float
    chunk_recall_at_k: float | None = None
    chunk_hit_rate: float | None = None
    chunk_mrr: float | None = None
    tags: list[str] = field(default_factory=list)
    answerable: bool = True
    judge: dict[str, Any] | None = None
    raw_answer: str = ""  # текст до верификатора (пусто, если LLM не вызывалась или старый отчёт)
    raw_refused: bool | None = None
    verification_rejected: bool = False
    verification_verdict: str = ""  # сырой вердикт верификатора (1.1.7+)
    llm_metrics: dict[str, Any] = field(default_factory=dict)  # счётчики Ollama ответа (1.1.7+)
    verification_metrics: dict[str, Any] = field(default_factory=dict)  # счётчики Ollama верификатора


@dataclass
class EvalReport:
    results: list[SampleResult]
    config: dict[str, Any] = field(default_factory=dict)
    started_at: float = field(default_factory=time.time)

    # ------------------------------------------------------------ aggregate
    def aggregate(self) -> dict[str, float]:
        """Сводные метрики. Ключи без единого наблюдения (нет ловушек, все отказы) опускаются."""
        answerable = [r for r in self.results if r.answerable]
        answered = [r for r in answerable if not r.refused]
        traps = [r for r in self.results if not r.answerable]
        judged = [r for r in self.results if r.judge and r.judge.get("parsed")]
        chunk_scored = [r for r in answerable if r.chunk_mrr is not None]

        summary: dict[str, float] = {"samples": float(len(self.results))}

        def put(key: str, values: list[float]) -> None:
            if values:
                summary[key] = m.mean(values)

        put("retrieval/recall@k", [r.recall_at_k for r in answerable])
        put("retrieval/hit_rate", [r.hit_rate for r in answerable])
        put("retrieval/mrr", [r.mrr for r in answerable])
        if chunk_scored:
            summary["retrieval/chunk_labeled_samples"] = float(len(chunk_scored))
        put(
            "retrieval/chunk_recall@k",
            [r.chunk_recall_at_k for r in answerable if r.chunk_recall_at_k is not None],
        )
        put(
            "retrieval/chunk_hit_rate",
            [r.chunk_hit_rate for r in answerable if r.chunk_hit_rate is not None],
        )
        put("retrieval/chunk_mrr", [r.chunk_mrr for r in chunk_scored if r.chunk_mrr is not None])
        put("answer/token_f1", [r.token_f1 for r in answerable])
        put("answer/must_include", [r.must_include_coverage for r in answerable])
        # citations/* считаются только среди ответов без отказа: у отказов ссылок нет.
        put("citations/precision", [r.citation_precision for r in answered])
        put("citations/recall", [r.citation_recall for r in answered])
        put("citations/answered_with_citation", [1.0 if r.cited_docs else 0.0 for r in answered])
        put("answer/answered_rate", [0.0 if r.refused else 1.0 for r in answerable])
        put("hallucination/false_refusal_rate", [1.0 if r.refused else 0.0 for r in answerable])
        put("hallucination/trap_refusal_rate", [1.0 if r.refused else 0.0 for r in traps])
        put("latency/mean_s", [r.latency_s for r in self.results])
        llm_called = [r for r in answerable if r.raw_answer]
        put("verification/rejected_rate", [1.0 if r.verification_rejected else 0.0 for r in llm_called])
        if judged:
            summary["judge/faithfulness"] = m.mean(r.judge["faithfulness"] for r in judged)  # type: ignore[index]
            summary["judge/completeness"] = m.mean(r.judge["completeness"] for r in judged)  # type: ignore[index]
            summary["judge/hallucination_rate"] = 1.0 - summary["judge/faithfulness"]
        return summary

    # -------------------------------------------------------------- export
    def to_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at,
            "config": self.config,
            "summary": self.aggregate(),
            "results": [asdict(r) for r in self.results],
        }

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def render_markdown(self) -> str:
        summary = self.aggregate()
        lines = ["## Сводка", "", "| Метрика | Значение |", "|---|---|"]
        for key, value in summary.items():
            shown = f"{int(value)}" if key == "samples" else f"{value:.3f}"
            lines.append(f"| `{key}` | {shown} |")
        lines += ["", "## По вопросам", "", "| id | recall@k | F1 | факты | цит. P | отказ | ответ |", "|---|---|---|---|---|---|---|"]
        for r in self.results:
            answer = truncate_markdown(r.answer.replace("\n", " "), 90).replace("|", "\\|")
            refused = "да" if r.refused else "нет"
            if r.answerable:
                cells = f"{r.recall_at_k:.2f} | {r.token_f1:.2f} | {r.must_include_coverage:.2f} | {r.citation_precision:.2f}"
            else:  # для вопросов-ловушек важен только факт отказа
                cells = "— | — | — | —"
                refused += " ✔" if r.refusal_correct else " ✘ (ловушка)"
            lines.append(f"| {r.sample_id} | {cells} | {refused} | {answer} |")
        return "\n".join(lines) + "\n"


def evaluate(
    pipeline: RagPipeline,
    samples: list[EvalSample],
    *,
    judge: LLMJudge | None = None,
    progress: Callable[[int, int, SampleResult], None] | None = None,
    judge_progress: Callable[[int, int, SampleResult], None] | None = None,
    before_judge: Callable[[], None] | None = None,
    checkpoint_path: str | Path | None = None,
    resume: bool = False,
) -> EvalReport:
    """Прогнать пайплайн по набору и посчитать метрики; судья — отдельным вторым проходом.

    Сначала генерируются ответы на ВСЕ вопросы, затем (если передан ``judge``)
    вызывается ``before_judge`` (через него CLI выгружает модель ответов и эмбеддер
    из памяти Ollama) и только потом судья оценивает сохранённые ответы. Это не даёт
    отвечающей модели и судье вытеснять друг друга из видеопамяти на каждом вопросе.

    При ``checkpoint_path`` состояние атомарно сохраняется после каждого ответа и
    каждой оценки судьи. ``resume=True`` подхватывает готовые строки (и позволяет
    прогнать сначала только ответы без судьи, а судью запустить позже тем же файлом
    с ``--resume``). Без ``resume=True`` существующий файл чекпоинта перезаписывается.
    """
    if resume and checkpoint_path is None:
        raise ValueError("resume=True требует указания checkpoint_path")
    ckpt = Path(checkpoint_path) if checkpoint_path is not None else None
    config_dict = pipeline.config.to_dict()
    total = len(samples)
    results_by_id: dict[str, SampleResult] = {}
    contexts_by_id: dict[str, list[Chunk]] = {}
    allowed_fields = {f.name for f in fields(SampleResult)}

    if resume and ckpt is not None and ckpt.is_file():
        saved = json.loads(ckpt.read_text(encoding="utf-8"))
        expected_items = [[s.id, s.question] for s in samples]
        if saved.get("items") != expected_items or saved.get("config") != config_dict:
            raise ValueError(
                "Чекпоинт относится к другому набору вопросов или другой конфигурации — "
                "используйте новый путь --checkpoint (или запустите без --resume)"
            )
        for row in saved.get("results", []):
            clean = {k: v for k, v in row.items() if k in allowed_fields}
            r = SampleResult(**clean)
            results_by_id[r.sample_id] = r
        for sid, chunks in (saved.get("contexts") or {}).items():
            contexts_by_id[sid] = [Chunk.from_dict(c) for c in chunks]
        log.info("Чекпоинт восстановлен: ответов %d из %d", len(results_by_id), total)

    # Проход 1: ответы и обычные метрики (без вызова судьи).
    for number, sample in enumerate(samples, start=1):
        if sample.id in results_by_id and sample.id in contexts_by_id:
            continue
        answer = pipeline.ask(sample.question)
        result = score_sample(sample, answer)
        results_by_id[sample.id] = result
        contexts_by_id[sample.id] = list(answer.context_chunks)
        if ckpt is not None:
            _write_checkpoint(ckpt, config_dict, samples, results_by_id, contexts_by_id)
        if progress is not None:
            progress(number, total, result)

    if judge is None:
        return EvalReport(results=[results_by_id[s.id] for s in samples], config=config_dict)

    # Перерыв между моделями: выгрузка ответчика и эмбеддера перед загрузкой судьи.
    if before_judge is not None:
        before_judge()

    # Проход 2: судья по сохранённым ответам и контекстам (ответчик уже не вызывается).
    for number, sample in enumerate(samples, start=1):
        result = results_by_id[sample.id]
        if result.judge is not None:
            continue
        verdict = judge.judge(
            sample.question,
            contexts_by_id.get(sample.id, []),
            sample.reference_answer,
            result.answer,
        )
        result.judge = _verdict_dict(verdict)
        if ckpt is not None:
            _write_checkpoint(ckpt, config_dict, samples, results_by_id, contexts_by_id)
        if judge_progress is not None:
            judge_progress(number, total, result)

    return EvalReport(results=[results_by_id[s.id] for s in samples], config=config_dict)


def _write_checkpoint(
    path: Path,
    config_dict: dict[str, Any],
    samples: list[EvalSample],
    results_by_id: dict[str, SampleResult],
    contexts_by_id: dict[str, list[Chunk]],
) -> None:
    payload = {
        "version": 1,
        "config": config_dict,
        "items": [[s.id, s.question] for s in samples],
        "results": [asdict(results_by_id[s.id]) for s in samples if s.id in results_by_id],
        "contexts": {sid: [c.to_dict() for c in chunks] for sid, chunks in contexts_by_id.items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def score_sample(sample: EvalSample, answer: Answer) -> SampleResult:
    ordered_ids = [hit.chunk.chunk_id for hit in answer.hits]
    ordered_texts = [hit.chunk.text for hit in answer.hits]
    retrieved = _unique(hit.chunk.doc_id for hit in answer.hits)
    retrieved_chunks = _unique(ordered_ids)
    cited = answer.cited_doc_ids
    refusal_correct = answer.refused if not sample.answerable else not answer.refused
    chunk_scores = (
        m.chunk_relevance_scores(ordered_ids, ordered_texts, sample.relevant_chunks)
        if sample.relevant_chunks
        else None
    )
    return SampleResult(
        sample_id=sample.id,
        question=sample.question,
        answer=answer.text,
        refused=answer.refused,
        retrieved_docs=retrieved,
        retrieved_chunks=retrieved_chunks,
        cited_docs=cited,
        recall_at_k=m.recall_at_k(retrieved, sample.relevant_docs),
        hit_rate=m.hit_rate(retrieved, sample.relevant_docs),
        mrr=m.mrr(retrieved, sample.relevant_docs),
        token_f1=m.token_f1(answer.text, sample.reference_answer),
        must_include_coverage=m.must_include_coverage(answer.text, sample.must_include),
        citation_precision=m.citation_precision(cited, sample.relevant_docs),
        citation_recall=m.citation_recall(cited, sample.relevant_docs),
        refusal_correct=refusal_correct,
        latency_s=answer.latency_s,
        chunk_recall_at_k=chunk_scores["recall"] if chunk_scores else None,
        chunk_hit_rate=chunk_scores["hit_rate"] if chunk_scores else None,
        chunk_mrr=chunk_scores["mrr"] if chunk_scores else None,
        tags=list(sample.tags),
        answerable=sample.answerable,
        raw_answer=answer.raw_answer,
        raw_refused=answer.raw_refused,
        verification_rejected=answer.verification_rejected,
        verification_verdict=answer.verification_verdict,
        llm_metrics=dict(answer.llm_metrics),
        verification_metrics=dict(answer.verification_metrics),
    )


def _verdict_dict(verdict: JudgeVerdict) -> dict[str, Any]:
    return {
        "faithfulness": verdict.faithfulness,
        "completeness": verdict.completeness,
        "unsupported_claims": verdict.unsupported_claims,
        "parsed": verdict.parsed,
    }


def _unique(items) -> list[str]:
    seen: list[str] = []
    for item in items:
        if item not in seen:
            seen.append(item)
    return seen
