"""Сравнения этапа 4: LLM, эмбеддинги и антигаллюцинационные режимы."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from techdoc_assistant.baselines import ExtractiveLLM
from techdoc_assistant.config import Config
from techdoc_assistant.evaluation import evaluate, load_dataset
from techdoc_assistant.rag import RagPipeline


def new_config(args: argparse.Namespace) -> Config:
    config = Config()
    config.embeddings.model = args.embedding_model
    config.embeddings.batch_size = args.batch_size
    config.chunking.chunk_size = args.chunk_size
    config.chunking.chunk_overlap = args.overlap
    config.retrieval.top_k = args.top_k
    config.retrieval.candidates = args.candidates
    config.retrieval.reranker_model = args.reranker_model
    config.llm.model = args.llm_model
    config.llm.temperature = 0.1
    return config


def progress(done: int, total: int, result) -> None:
    print(f"[{done}/{total}] {result.sample_id}: отказ={result.refused}, F1={result.token_f1:.3f}", flush=True)


def save(report, output: Path, name: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    report.save_json(output / f"{name}.json")
    (output / f"{name}.md").write_text(report.render_markdown(), encoding="utf-8")
    print(name, json.dumps(report.aggregate(), ensure_ascii=False), flush=True)


def run_models(args: argparse.Namespace) -> None:
    samples = load_dataset(args.dataset)
    config = new_config(args)
    pipeline = RagPipeline(config)
    pipeline.ingest_paths([args.documents])
    for model in args.models:
        pipeline.config.llm.model = model
        pipeline.llm.cfg.model = model
        report = evaluate(pipeline, samples, progress=progress)
        save(report, Path(args.output_dir), "model_" + safe_name(model))


def run_embeddings(args: argparse.Namespace) -> None:
    samples = load_dataset(args.dataset)
    for model in args.models:
        config = new_config(args)
        config.embeddings.model = model
        # Экстрактивный ответ устраняет влияние LLM на сравнение поиска.
        pipeline = RagPipeline(config, llm=ExtractiveLLM())
        pipeline.ingest_paths([args.documents])
        report = evaluate(pipeline, samples, progress=progress)
        save(report, Path(args.output_dir), "embedding_" + safe_name(model))


def run_anti(args: argparse.Namespace) -> None:
    samples = load_dataset(args.dataset)
    config = new_config(args)
    pipeline = RagPipeline(config)
    pipeline.ingest_paths([args.documents])
    for profile, verification in (("baseline", False), ("strict", False), ("strict", True)):
        pipeline.config.answer.prompt_profile = profile
        pipeline.config.answer.verification = verification
        name = f"anti_{profile}" + ("_verified" if verification else "")
        report = evaluate(pipeline, samples, progress=progress)
        save(report, Path(args.output_dir), name)


def safe_name(value: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in value).strip("_")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["models", "embeddings", "anti"])
    parser.add_argument("documents")
    parser.add_argument("dataset")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--embedding-model", default="qwen3-embedding:0.6b")
    parser.add_argument("--llm-model", default="qwen3.5:0.8b")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=900)
    parser.add_argument("--overlap", type=int, default=150)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidates", type=int, default=20)
    parser.add_argument("--reranker-model", default="")
    args = parser.parse_args()
    {"models": run_models, "embeddings": run_embeddings, "anti": run_anti}[args.mode](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
