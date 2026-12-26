"""Финальный прогон бенчмарка с сохранением после каждого вопроса и resume.

Отличия от первой версии (после аудита 26.12.2026):
* индекс всегда строится внутри ``--output-dir/index`` из указанного ``documents``
  (не подхватывается чужой индекс из ``storage/index_stage4_final``), его SHA-256
  исходного файла сохраняется в checkpoint и проверяется при возобновлении;
* запись checkpoint атомарная (через временный файл), поэтому Ctrl+C в момент записи
  не портит JSON;
* при resume принимаются только ответы на те же ``sample_id`` с тем же текстом
  ``question`` из текущего среза набора; итоговый список строго в порядке ``samples``;
* поддерживается ``--split dev|holdout`` (фильтруется ДО ``--limit``) для прогона
  только на одной части размеченного набора;
* дополнительно к ``final_report.json`` / ``final_report.md`` сохраняется
  ``results.json`` с sha256 набора и исходного документа.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

from techdoc_assistant.config import Config
from techdoc_assistant.evaluation.dataset import load_dataset
from techdoc_assistant.evaluation.runner import EvalReport, SampleResult, score_sample
from techdoc_assistant.rag import RagPipeline


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _norm_config(cfg: dict[str, Any]) -> dict[str, Any]:
    norm = json.loads(json.dumps(cfg, ensure_ascii=False, sort_keys=True, default=str))
    if isinstance(norm.get("index_dir"), str):
        norm["index_dir"] = norm["index_dir"].replace("\\", "/")
    return norm


def _write_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _row_to_result(row: dict[str, Any]) -> SampleResult:
    allowed = {f.name for f in fields(SampleResult)}
    return SampleResult(**{k: v for k, v in row.items() if k in allowed})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("documents")
    parser.add_argument("dataset")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--limit", type=int, help="Оценить только первые N вопросов выбранного среза")
    parser.add_argument(
        "--split",
        choices=["dev", "holdout"],
        default=None,
        help="Оценивать только записи с указанным полем split (фильтруется до --limit)",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit должен быть положительным")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "checkpoint.json"

    docs_path = Path(args.documents)
    dataset_path = Path(args.dataset)
    doc_sha = _sha256(docs_path)
    dataset_sha = _sha256(dataset_path)

    config = Config.load(args.config)
    config.index_dir = (output / "index").resolve()
    config_dict = config.to_dict()

    all_samples = load_dataset(dataset_path)
    samples = all_samples
    if args.split is not None:
        if not any(s.split for s in all_samples):
            parser.error("В наборе не заполнено поле split — фильтр --split неприменим")
        samples = [s for s in samples if s.split == args.split]
    if args.limit is not None:
        samples = samples[: args.limit]

    done: dict[str, dict[str, Any]] = {}
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        if _norm_config(saved.get("config", {})) != _norm_config(config_dict):
            raise SystemExit("Конфигурация изменилась: используйте новый --output-dir")
        if saved.get("document_sha256") != doc_sha:
            raise SystemExit("Исходный документ изменился (sha256 не совпадает): используйте новый --output-dir")
        allowed_ids = {s.id: s.question for s in samples}
        for row in saved.get("results", []):
            sid = row.get("sample_id")
            if sid in allowed_ids and row.get("question") == allowed_ids[sid]:
                done[sid] = row
        skipped = len(saved.get("results", [])) - len(done)
        if skipped:
            print(f"При resume отброшено строк чекпоинта вне текущего среза/с другим вопросом: {skipped}", flush=True)
        print(f"Восстановлено ответов: {len(done)}", flush=True)

    pipeline = RagPipeline(config)
    store_meta = output / "index" / "meta.json"
    index_ready = (output / "index" / "chunks.jsonl").is_file() and store_meta.is_file()
    if index_ready and checkpoint.exists():
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        if saved.get("index_document_sha256") != doc_sha:
            index_ready = False
    if index_ready:
        try:
            pipeline.load_index()
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"Существующий индекс не подошёл ({exc}); строим новый.", flush=True)
            index_ready = False
    if not index_ready:
        pipeline.ingest_paths([docs_path])
        pipeline.save_index()

    payload = {
        "config": config_dict,
        "document_sha256": doc_sha,
        "index_document_sha256": doc_sha,
        "dataset": str(dataset_path),
        "dataset_sha256": dataset_sha,
    }
    for number, sample in enumerate(samples, 1):
        if sample.id not in done:
            answer = pipeline.ask(sample.question)
            done[sample.id] = asdict(score_sample(sample, answer))
            _write_atomic(checkpoint, {**payload, "results": [done[s.id] for s in samples if s.id in done]})
        print(f"[{number}/{len(samples)}] {sample.id}", flush=True)

    results = [_row_to_result(done[sample.id]) for sample in samples if sample.id in done]
    report = EvalReport(results=results, config=config_dict)
    report.save_json(output / "final_report.json")
    (output / "final_report.md").write_text(report.render_markdown(), encoding="utf-8")
    (output / "results.json").write_text(
        json.dumps(
            {
                **payload,
                "count": len(results),
                "summary": report.aggregate(),
                "results": [asdict(r) for r in results],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(report.aggregate(), ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
