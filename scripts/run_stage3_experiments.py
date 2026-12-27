"""Воспроизводимые эксперименты этапа 3: сетка поиска и кросс-энкодер."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from techdoc_assistant.baselines import ExtractiveLLM
from techdoc_assistant.config import Config
from techdoc_assistant.evaluation import metrics as m
from techdoc_assistant.evaluation.dataset import EvalSample, load_dataset
from techdoc_assistant.loaders import load_documents
from techdoc_assistant.rag import RagPipeline
from techdoc_assistant.retriever import Hit


def score_hits(hits: list[Hit], sample: EvalSample) -> dict[str, float]:
    docs = list(dict.fromkeys(hit.chunk.doc_id for hit in hits))
    result = {
        "recall": m.recall_at_k(docs, sample.relevant_docs),
        "hit_rate": m.hit_rate(docs, sample.relevant_docs),
        "mrr": m.mrr(docs, sample.relevant_docs),
    }
    if sample.relevant_chunks:
        chunk_scores = m.chunk_relevance_scores(
            [hit.chunk.chunk_id for hit in hits],
            [hit.chunk.text for hit in hits],
            sample.relevant_chunks,
        )
        result.update(
            chunk_recall=chunk_scores["recall"],
            chunk_hit_rate=chunk_scores["hit_rate"],
            chunk_mrr=chunk_scores["mrr"],
        )
    return result


def summarize(rows: list[dict[str, float]]) -> dict[str, float | int]:
    return {
        "samples": len(rows),
        **{key: m.mean(row[key] for row in rows if key in row) for key in rows[0]},
    }


def _answerable_samples(args: argparse.Namespace) -> list[EvalSample]:
    samples = [s for s in load_dataset(args.dataset) if s.answerable]
    split = getattr(args, "split", None)
    if split is not None:
        samples = [s for s in samples if s.split == split]
    if not samples:
        raise ValueError("После фильтров набор вопросов пуст")
    return samples


def run_grid(args: argparse.Namespace) -> dict:
    documents = load_documents([args.documents])
    samples = _answerable_samples(args)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for size in args.chunk_sizes:
        config = Config()
        config.chunking.chunk_size = size
        config.chunking.chunk_overlap = args.overlap
        config.chunking.min_chunk_size = 80
        config.embeddings.model = args.embedding_model
        config.embeddings.batch_size = args.batch_size
        config.retrieval.candidates = args.candidates
        config.retrieval.bm25_normalization = "token"
        # Индекс строится в памяти для каждого размера отдельно — на диск не сохраняется.
        config.index_dir = output / f"grid_index_{size}"
        pipeline = RagPipeline(config, llm=ExtractiveLLM())
        started = time.perf_counter()
        # Передаём исходные документы: нарезку делает ingest_documents ровно один раз
        # с config.chunking. (До 26.12.2026 сюда передавали готовые чанки — они
        # нарезались повторно с дефолтным chunk_size=900.)
        pipeline.ingest_documents(documents)
        indexing_s = time.perf_counter() - started
        for top_k in args.top_k:
            results = []
            query_s = 0.0
            for sample in samples:
                started = time.perf_counter()
                hits = pipeline.retrieve(sample.question, top_k=top_k)
                query_s += time.perf_counter() - started
                results.append(score_hits(hits, sample))
            row = {
                "chunk_size": size,
                "chunk_overlap": args.overlap,
                "top_k": top_k,
                "chunks": len(pipeline.store),
                "max_chunk_chars": max((len(c.text) for c in pipeline.store.chunks), default=0),
                "chunks_with_section": sum(1 for c in pipeline.store.chunks if c.section),
                "indexing_s": indexing_s,
                "mean_query_ms": 1000 * query_s / len(samples),
                **summarize(results),
            }
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    has_chunk_labels = any("chunk_mrr" in r for r in rows)
    if has_chunk_labels:
        # На корпусе из одного файла документные MRR/recall почти всегда равны 1.0 (потолок
        # одного документа), поэтому при наличии разметки фрагментов выбираем по chunk_mrr,
        # затем chunk_recall, затем документные mrr/recall и меньшее число чанков.
        best = max(
            rows,
            key=lambda r: (
                r.get("chunk_mrr", 0.0),
                r.get("chunk_recall", 0.0),
                r["mrr"],
                r["recall"],
                -r["chunks"],
            ),
        )
        criterion = "chunk_mrr, затем chunk_recall, затем mrr, recall и меньшее число чанков (размечены relevant_chunks)"
    else:
        best = max(rows, key=lambda r: (r["mrr"], r["recall"], r["hit_rate"], -r["chunks"]))
        criterion = "mrr, затем recall, hit_rate и меньшее число чанков (relevant_chunks не заданы)"
    report = {
        "created_at": time.time(),
        "documents": args.documents,
        "dataset": args.dataset,
        "split": getattr(args, "split", None),
        "answerable_samples": len(samples),
        "embedding_model": args.embedding_model,
        "candidates": args.candidates,
        "chunking": {"chunk_size_grid": list(args.chunk_sizes), "chunk_overlap": args.overlap, "min_chunk_size": 80},
        "selection_criterion": criterion,
        "note": (
            "Однодокументная разметка релевантных документов не различает качество фрагментов при потолке recall. "
            f"Критерий выбора: {criterion}. "
            "Сетка исправлена 26.12.2026 (ранее документы нарезались дважды с фактическим размером 900); "
            "параметры Config по умолчанию сетка автоматически не меняет."
        ),
        "best": best,
        "results": rows,
    }
    save(report, output / "chunk_grid")
    return report


def run_rerank(args: argparse.Namespace) -> dict:
    samples = _answerable_samples(args)
    config = Config()
    config.embeddings.model = args.embedding_model
    config.embeddings.batch_size = args.batch_size
    config.retrieval.candidates = args.candidates
    config.retrieval.top_k = args.top_k
    pipeline = RagPipeline(config, llm=ExtractiveLLM())
    pipeline.ingest_paths([args.documents])
    baseline = []
    for sample in samples:
        baseline.append(score_hits(pipeline.retrieve(sample.question), sample))
    config.retrieval.reranker_model = args.reranker_model
    config.retrieval.reranker_candidates = args.reranker_candidates
    config.retrieval.reranker_batch_size = args.reranker_batch_size
    reranked = []
    per_sample = []
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "reranker_checkpoint.json"
    signature = {
        "documents": args.documents,
        "dataset": args.dataset,
        "embedding_model": args.embedding_model,
        "reranker_model": args.reranker_model,
        "reranker_candidates": args.reranker_candidates,
    }
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        if saved["signature"] != signature:
            raise ValueError("Конфигурация checkpoint не совпадает; используйте новый каталог")
        per_sample = saved["results"]
        reranked = [row["reranked"] for row in per_sample]
        print(f"Восстановлено запросов: {len(per_sample)}", flush=True)
    for number, sample in enumerate(samples, 1):
        if number <= len(per_sample):
            continue
        started = time.perf_counter()
        hits = pipeline.retrieve(sample.question)
        scores = score_hits(hits, sample)
        scores["latency_s"] = time.perf_counter() - started
        reranked.append(scores)
        per_sample.append(
            {
                "id": sample.id,
                "baseline": baseline[number - 1],
                "reranked": scores,
                "top_chunks": [hit.chunk.chunk_id for hit in hits],
            }
        )
        checkpoint.write_text(
            json.dumps({"signature": signature, "results": per_sample}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"rerank {number}/{len(samples)} {sample.id}", flush=True)
    report = {
        "created_at": time.time(),
        "documents": args.documents,
        "dataset": args.dataset,
        "split": getattr(args, "split", None),
        "embedding_model": args.embedding_model,
        "reranker_model": args.reranker_model,
        "top_k": args.top_k,
        "candidates": args.candidates,
        "reranker_candidates": args.reranker_candidates,
        "chunks": len(pipeline.store.chunks),
        "baseline": summarize(baseline),
        "reranked": summarize(reranked),
        "mean_reranked_query_s": m.mean(r["latency_s"] for r in reranked),
        "results": per_sample,
    }
    save(report, Path(args.output_dir) / "reranker_comparison")
    return report


def save(report: dict, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = ["# Результаты эксперимента", "", "```json", json.dumps(report, ensure_ascii=False, indent=2), "```"]
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in (("grid", run_grid), ("rerank", run_rerank)):
        p = sub.add_parser(name)
        p.add_argument("documents")
        p.add_argument("dataset")
        p.add_argument("--output-dir", required=True)
        p.add_argument("--embedding-model", default="qwen3-embedding:0.6b")
        p.add_argument("--batch-size", type=int, default=8)
        p.add_argument("--candidates", type=int, default=20)
        p.add_argument("--split", choices=["dev", "holdout"], default=None, help="взять только этот split набора (до отбора answerable)")
        p.set_defaults(func=func)
        if name == "grid":
            p.add_argument("--chunk-sizes", type=int, nargs="+", default=[400, 700, 900, 1200])
            p.add_argument("--top-k", type=int, nargs="+", default=[1, 3, 5])
            p.add_argument("--overlap", type=int, default=150)
        else:
            p.add_argument("--reranker-model", default="BAAI/bge-reranker-v2-m3")
            p.add_argument("--reranker-candidates", type=int, default=20)
            p.add_argument("--reranker-batch-size", type=int, default=8)
            p.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
