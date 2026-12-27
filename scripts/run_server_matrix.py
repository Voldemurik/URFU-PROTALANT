"""Серверная матрица «рабочая модель → судья» с двухпроходной оценкой и кэшем ответов.

По умолчанию прогоняет три связки владельца:
    qwen3.5:4b → qwen3.5:9b, qwen3.5:9b → qwen3.5:27b, qwen3.5:4b → qwen3.5:27b.

Порядок работы:
1. Сначала генерируются ответы для ВСЕХ уникальных рабочих моделей (каждая — один раз;
   ответы `4b` переиспользуются и для судьи `9b`, и для судьи `27b`).
2. Перед каждым судьёй модели ответов и эмбеддер выгружаются из памяти Ollama
   (`keep_alive: 0`), затем судья оценивает сохранённые ответы и контексты.
3. Все состояния пишутся атомарно в чекпоинты. Повторный запуск той же команды
   продолжает с места остановки (готовые ответы и вердикты не пересчитываются).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from techdoc_assistant.config import Config, LLMConfig
from techdoc_assistant.evaluation.dataset import load_dataset
from techdoc_assistant.evaluation.judge import LLMJudge
from techdoc_assistant.evaluation.runner import EvalReport, SampleResult, evaluate
from techdoc_assistant.llm import OllamaLLM
from techdoc_assistant.ollama_client import OllamaClient
from techdoc_assistant.rag import RagPipeline

DEFAULT_PAIRS = (
    "qwen3.5:4b=qwen3.5:9b",
    "qwen3.5:9b=qwen3.5:27b",
    "qwen3.5:4b=qwen3.5:27b",
)
DEFAULT_DOCUMENT = "data/test_docs/LinuxCNC_Getting_and_Running_10_pages.md"
DEFAULT_DATASET = "data/eval/holdout.jsonl"


def parse_pair(spec: str) -> tuple[str, str]:
    """Разобрать связку вида ``ответчик=судья`` (разделитель ``=``, т.к. в тегах есть ``:``)."""
    if "=" not in spec:
        raise argparse.ArgumentTypeError(
            f"Связка {spec!r} должна быть в формате 'рабочая_модель=судья', например qwen3.5:4b=qwen3.5:27b"
        )
    answerer, judge = (part.strip() for part in spec.split("=", 1))
    if not answerer or not judge:
        raise argparse.ArgumentTypeError(f"Пустое имя модели в связке {spec!r}")
    return answerer, judge


def _slug(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in text).strip("_")


def _short_hash(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def _sha256_path(path: Path) -> str:
    if path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()
    if not path.is_dir():
        raise FileNotFoundError(f"Документ/каталог не найден: {path}")
    files = sorted(p for p in path.rglob("*") if p.is_file())
    digest = hashlib.sha256()
    for file in files:
        digest.update(str(file.relative_to(path)).encode("utf-8"))
        digest.update(file.read_bytes())
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def select_samples(dataset: str | Path, split: str | None = None, limit: int | None = None):
    samples = load_dataset(dataset)
    if split is not None:
        if not any(s.split for s in samples):
            raise ValueError(f"В наборе {dataset} не заполнено поле split — фильтр --split неприменим")
        samples = [s for s in samples if s.split == split]
    if limit is not None:
        samples = samples[:limit]
    if not samples:
        raise ValueError("После фильтров набор вопросов пуст")
    return samples


def preflight_models(client: OllamaClient, pairs: list[tuple[str, str]], cfg: Config) -> None:
    """Проверить Ollama и наличие всех нужных моделей ДО старта длительных прогонов."""
    if not client.is_available():
        raise SystemExit(
            f"Ошибка: Ollama недоступна по адресу {cfg.ollama.host}. Запустите `ollama serve` на сервере."
        )
    installed = set(client.list_models())
    needed = {model for pair in pairs for model in pair}
    if cfg.embeddings.provider == "ollama":
        needed.add(cfg.embeddings.model)
    missing = []
    for name in sorted(needed):
        wanted = name if ":" in name else f"{name}:latest"
        if wanted not in installed and name not in installed:
            missing.append(name)
    if missing:
        pulls = "\n".join(f"  ollama pull {m}" for m in missing)
        raise SystemExit(
            "Ошибка: в Ollama не найдены модели: " + ", ".join(missing) + "\nСкачайте их:\n" + pulls
        )


def _answer_cache_key(cfg: Config, doc_sha: str, samples) -> str:
    return _short_hash(
        {
            "llm": asdict(cfg.llm),
            "answer": asdict(cfg.answer),
            "retrieval": asdict(cfg.retrieval),
            "chunking": asdict(cfg.chunking),
            "embeddings": asdict(cfg.embeddings),
            "doc_sha256": doc_sha,
            "items": [[s.id, s.question] for s in samples],
        }
    )


def _judge_cache_key(answer_key: str, judge_model: str, llm_cfg: LLMConfig) -> str:
    return _short_hash(
        {
            "answer_key": answer_key,
            "judge_model": judge_model,
            "temperature": llm_cfg.temperature,
            "num_ctx": llm_cfg.num_ctx,
            "think": llm_cfg.think,
            "max_tokens": llm_cfg.max_tokens,
        }
    )


def _write_summaries(out: Path, rows: list[dict[str, Any]]) -> None:
    _write_json(out / "summary.json", {"pairs": rows, "updated_at": time.time()})
    lines = [
        "# Сводка серверной матрицы «рабочая модель → судья»",
        "",
        "Метрики судьи усредняются только по ответам судьи, которые удалось разобрать в JSON "
        "(`parsed=true`). `trap_refusal` — доля отказов на вопросах-ловушках (выше лучше); "
        "`false_refusal` — доля ложных отказов на отвечаемых вопросах (ниже лучше).",
        "",
        "| Рабочая модель | Судья | Вопросов | must_include | token_f1 | trap_refusal | false_refusal | answered | judge faith. | judge compl. | судья JSON ок | latency, с |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    csv_fields = [
        "answerer", "judge", "samples", "answer/must_include", "answer/token_f1",
        "hallucination/trap_refusal_rate", "hallucination/false_refusal_rate",
        "answer/answered_rate", "citations/precision", "retrieval/recall@k",
        "judge/faithfulness", "judge/completeness", "judge_unparsed",
        "latency/mean_s", "report_json",
    ]

    def fmt(val: Any) -> str:
        return f"{val:.3f}" if isinstance(val, float) else str(val)

    for row in rows:
        s = row["summary"]
        samples = int(s.get("samples", 0))
        parsed_ok = samples - row["judge_unparsed"]
        lines.append(
            f"| {row['answerer']} | {row['judge']} | {samples} | "
            f"{fmt(s.get('answer/must_include', 0))} | {fmt(s.get('answer/token_f1', 0))} | "
            f"{fmt(s.get('hallucination/trap_refusal_rate', '—'))} | "
            f"{fmt(s.get('hallucination/false_refusal_rate', '—'))} | "
            f"{fmt(s.get('answer/answered_rate', 0))} | {fmt(s.get('judge/faithfulness', '—'))} | "
            f"{fmt(s.get('judge/completeness', '—'))} | {parsed_ok}/{samples} | "
            f"{fmt(s.get('latency/mean_s', 0))} |"
        )
    lines += [
        "",
        "Полные неукороченные ответы и вердикты — в `report_json` каждой строки (см. `summary.json` и `summary.csv`).",
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    csv_path = out / "summary.csv"
    tmp = csv_path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields)
        writer.writeheader()
        for row in rows:
            record: dict[str, Any] = {
                "answerer": row["answerer"],
                "judge": row["judge"],
                "judge_unparsed": row["judge_unparsed"],
                "report_json": row["report_json"],
            }
            for key in csv_fields:
                if key in row["summary"]:
                    record[key] = round(row["summary"][key], 4)
            writer.writerow(record)
    tmp.replace(csv_path)


def run_matrix(
    args: argparse.Namespace,
    *,
    client: OllamaClient | None = None,
    pipeline_factory=None,
    judge_factory=None,
) -> list[dict[str, Any]]:
    pairs = list(dict.fromkeys(parse_pair(p) if isinstance(p, str) else tuple(p) for p in args.pairs))
    cfg_base = Config.load(args.config)
    if getattr(args, "embedding_model", None) is not None:
        cfg_base.embeddings.model = args.embedding_model
    if args.prompt_profile is not None:
        cfg_base.answer.prompt_profile = args.prompt_profile
    if args.verification is not None:
        cfg_base.answer.verification = args.verification

    samples = select_samples(args.dataset, args.split, args.limit)
    doc_path = Path(args.document)
    doc_sha = _sha256_path(doc_path)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    client = client or OllamaClient(cfg_base.ollama)
    if not args.skip_preflight:
        preflight_models(client, pairs, cfg_base)

    pipeline_factory = pipeline_factory or (lambda cfg: RagPipeline(cfg))
    judge_factory = judge_factory or (lambda cl, jcfg: LLMJudge(OllamaLLM(cl, jcfg)))

    index_key = _short_hash(
        {
            "doc_sha256": doc_sha,
            "chunking": asdict(cfg_base.chunking),
            "embeddings_model": cfg_base.embeddings.model,
            "embeddings_provider": cfg_base.embeddings.provider,
        }
    )
    index_dir = (out / "indexes" / f"idx_{index_key}").resolve()

    _write_json(
        out / "run_meta.json",
        {
            "document": str(doc_path.resolve()),
            "document_sha256": doc_sha,
            "dataset": str(Path(args.dataset).resolve()),
            "dataset_sha256": _sha256_path(Path(args.dataset)),
            "split": args.split,
            "limit": args.limit,
            "samples": len(samples),
            "pairs": [list(p) for p in pairs],
            "base_config": cfg_base.to_dict(),
        },
    )

    # Каталоги ответов и модели ответов кэшируются по модели и конфигурации ответа.
    unique_answerers = list(dict.fromkeys(a for a, _ in pairs))
    pipelines: dict[str, RagPipeline] = {}
    ans_ckpts: dict[str, Path] = {}
    ans_keys: dict[str, Path] = {}
    configs: dict[str, Config] = {}

    for answerer in unique_answerers:
        cfg = Config.from_dict(cfg_base.to_dict())
        cfg.llm = replace(cfg_base.llm, model=answerer)
        cfg.index_dir = index_dir
        configs[answerer] = cfg
        pipeline = pipeline_factory(cfg)
        pipelines[answerer] = pipeline

        index_ready = (index_dir / "chunks.jsonl").is_file() and (index_dir / "meta.json").is_file()
        if index_ready:
            pipeline.load_index()
        else:
            print(f"[индекс] Строю индекс в {index_dir} ...", flush=True)
            pipeline.ingest_paths([doc_path])
            pipeline.save_index()

        akey = _answer_cache_key(cfg, doc_sha, samples)
        ans_keys[answerer] = akey
        ans_dir = out / "answers" / f"{_slug(answerer)}_{akey[:10]}"
        ans_dir.mkdir(parents=True, exist_ok=True)
        cfg.dump(ans_dir / "config.yaml")
        ckpt = ans_dir / "ckpt.json"
        ans_ckpts[answerer] = ckpt

        print(f"\n=== Ответчик {answerer}: проход ответов ({len(samples)} вопросов) ===", flush=True)

        def ans_progress(done: int, total: int, r: SampleResult, _m=answerer) -> None:
            print(f"[{_m} {done}/{total}] {r.sample_id}: F1={r.token_f1:.2f}, отказ={r.refused}", flush=True)

        report = evaluate(
            pipeline,
            samples,
            progress=ans_progress,
            checkpoint_path=ckpt,
            resume=not args.fresh,
        )
        report.save_json(ans_dir / "report.json")
        (ans_dir / "report.md").write_text(
            f"# Ответчик {answerer} (без судьи)\n\n" + report.render_markdown(), encoding="utf-8"
        )

    rows: list[dict[str, Any]] = []
    # Если summary уже есть с прошлого прогона — не затираем чужие строки из этого output_dir.
    summary_json = out / "summary.json"
    if summary_json.is_file() and not args.fresh:
        rows = json.loads(summary_json.read_text(encoding="utf-8")).get("pairs", [])

    for answerer, judge_model in pairs:
        cfg = configs[answerer]
        pipeline = pipelines[answerer]
        pair_dir = out / "pairs" / (
            f"{_slug(answerer)}__{_slug(judge_model)}_"
            f"{_judge_cache_key(ans_keys[answerer], judge_model, cfg.llm)[:10]}"
        )
        pair_dir.mkdir(parents=True, exist_ok=True)
        pair_ckpt = pair_dir / "ckpt.json"
        # Мастер-чекпоинт с чистыми ответами копируем в пару только при первом запуске пары
        # (иначе затёрлись бы уже выставленные этим судьёй оценки).
        if args.fresh or not pair_ckpt.is_file():
            shutil.copy2(ans_ckpts[answerer], pair_ckpt)

        judge_cfg = replace(cfg.llm, model=judge_model)
        judge = judge_factory(client, judge_cfg)

        def before_judge(_cfg=cfg, _cl=client) -> None:
            print("Проход ответов готов — выгружаю модели ответчика и эмбеддера из Ollama...", flush=True)
            _cl.unload(_cfg.llm.model)
            if _cfg.embeddings.provider == "ollama":
                _cl.unload(_cfg.embeddings.model)

        def judge_progress(done: int, total: int, r: SampleResult, _j=judge_model) -> None:
            if r.judge and r.judge.get("parsed"):
                print(
                    f"[судья {_j} {done}/{total}] {r.sample_id}: "
                    f"faith={r.judge['faithfulness']:.2f}, compl={r.judge['completeness']:.2f}",
                    flush=True,
                )
            else:
                print(f"[судья {_j} {done}/{total}] {r.sample_id}: вердикт не распознан", flush=True)

        print(f"\n=== Связка: ответчик {answerer} → судья {judge_model} ===", flush=True)
        report: EvalReport = evaluate(
            pipeline,
            samples,
            judge=judge,
            judge_progress=judge_progress,
            before_judge=before_judge,
            checkpoint_path=pair_ckpt,
            resume=True,
        )
        report_json = pair_dir / "report.json"
        report_md = pair_dir / "report.md"
        report.save_json(report_json)
        header = (
            f"# Связка: рабочая модель `{answerer}` — судья `{judge_model}`\n\n"
            f"- Набор: `{args.dataset}`" + (f" (split={args.split})" if args.split else "") + "\n"
            f"- Вопросов: {len(samples)}, ловушек: {sum(1 for s in samples if not s.answerable)}\n"
            f"- Время ответов (`latency/mean_s`) судью не включает.\n\n"
        )
        report_md.write_text(header + report.render_markdown(), encoding="utf-8")

        unparsed = sum(1 for r in report.results if not (r.judge and r.judge.get("parsed")))
        row = {
            "answerer": answerer,
            "judge": judge_model,
            "summary": report.aggregate(),
            "judge_unparsed": unparsed,
            "checkpoint": str(pair_ckpt),
            "report_json": str(report_json),
            "report_md": str(report_md),
        }
        _write_json(pair_dir / "pair_summary.json", row)
        rows = [
            r for r in rows
            if not (r["answerer"] == answerer and r["judge"] == judge_model)
        ] + [row]
        _write_summaries(out, rows)
        print(f"Связка {answerer} → {judge_model} завершена. Отчёт: {report_md}", flush=True)

    _write_summaries(out, rows)
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--pairs",
        nargs="+",
        default=list(DEFAULT_PAIRS),
        help="связки в формате 'ответчик=судья' через пробел (по умолчанию — три связки 4b/9b/27b)",
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help=f"JSONL с вопросами (по умолчанию {DEFAULT_DATASET})")
    parser.add_argument("--document", default=DEFAULT_DOCUMENT, help="документ/папка для индекса (по умолчанию 10 страниц LinuxCNC)")
    parser.add_argument("-c", "--config", default="config.example.yaml", help="базовый YAML-конфиг (по умолчанию config.example.yaml)")
    parser.add_argument("--split", choices=["dev", "holdout"], default=None, help="взять только эту часть набора (по полю split)")
    parser.add_argument("--limit", type=int, default=None, help="ограничить число вопросов (для короткой проверки на сервере)")
    parser.add_argument("--embedding-model", default=None, help="переопределить embeddings.model (например bge-m3); индекс и кэш изолируются по этой модели")
    parser.add_argument("--prompt-profile", choices=["baseline", "strict"], default=None, help="переопределить answer.prompt_profile")
    parser.add_argument(
        "--verification",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="включить/выключить верификатор (--verification / --no-verification)",
    )
    parser.add_argument("--output-dir", default="reports/server_matrix", help="корневая папка результатов матрицы")
    parser.add_argument("--fresh", action="store_true", help="начать ответы и вердикты заново (перезаписать чекпоинты этих путей)")
    parser.add_argument("--skip-preflight", action="store_true", help="не проверять список моделей в Ollama перед стартом")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        rows = run_matrix(args)
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(f"Ошибка: {exc}") from exc
    print("\nИтоговая сводка:")
    for row in rows:
        s = row["summary"]
        print(
            f"  {row['answerer']} → {row['judge']}: "
            f"faithfulness={s.get('judge/faithfulness', 0):.3f}, "
            f"must_include={s.get('answer/must_include', 0):.3f}, "
            f"trap_refusal={s.get('hallucination/trap_refusal_rate', 0):.3f}, "
            f"false_refusal={s.get('hallucination/false_refusal_rate', 0):.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
