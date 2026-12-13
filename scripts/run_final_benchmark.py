"""Финальный прогон бенчмарка с сохранением после каждого вопроса и resume."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from techdoc_assistant.config import Config
from techdoc_assistant.evaluation.dataset import load_dataset
from techdoc_assistant.evaluation.runner import EvalReport, SampleResult, score_sample
from techdoc_assistant.rag import RagPipeline


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("documents")
    parser.add_argument("dataset")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--limit", type=int, help="Оценить только первые N вопросов набора")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit должен быть положительным")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "checkpoint.json"
    config = Config.load(args.config)
    config_dict = config.to_dict()
    done = {}
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        if saved["config"] != config_dict:
            raise SystemExit("Конфигурация изменилась: используйте новый --output-dir")
        done = {row["sample_id"]: row for row in saved["results"]}
        print(f"Восстановлено ответов: {len(done)}", flush=True)
    pipeline = RagPipeline(config)
    try:
        pipeline.load_index()
    except FileNotFoundError:
        pipeline.ingest_paths([args.documents])
        pipeline.save_index()
    samples = load_dataset(args.dataset)
    if args.limit is not None:
        samples = samples[: args.limit]
    for number, sample in enumerate(samples, 1):
        if sample.id not in done:
            answer = pipeline.ask(sample.question)
            done[sample.id] = asdict(score_sample(sample, answer))
            checkpoint.write_text(
                json.dumps({"config": config_dict, "results": list(done.values())}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        print(f"[{number}/{len(samples)}] {sample.id}", flush=True)
    results = [SampleResult(**done[sample.id]) for sample in samples]
    report = EvalReport(results=results, config=config_dict)
    report.save_json(output / "final_report.json")
    (output / "final_report.md").write_text(report.render_markdown(), encoding="utf-8")
    print(json.dumps(report.aggregate(), ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
