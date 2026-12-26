# Как участвовать в проекте

Проект развивается в рамках программы «ПроТалант» УрФУ, но открыт для предложений,
вопросов и pull request'ов.

Если термины вроде RAG, эмбеддингов, чанков или ловушек пока незнакомы — загляните
в простой словарь проекта: [docs/glossary.md](docs/glossary.md).

## Окружение разработчика

Нужен Python **3.10–3.14**. Для запуска живых нейросетевых моделей дополнительно
нужен [Ollama](https://ollama.com/) (тесты и проверки CI работают **без Ollama и GPU**):

```bash
git clone https://github.com/Voldemurik/URFU-PROTALANT.git
cd URFU-PROTALANT
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -e ".[dev,faiss,pdf,docx,morphology]"
```

Проверки, которые запускает CI (автоматическая проверка на GitHub при каждом push в `main` и в pull request):

- матрица Python `3.10`–`3.14` (установка `.[dev,morphology,pdf,docx]`): `ruff check .`, `pytest`
  и валидация всех шести оценочных наборов;
- отдельная сборка `test-faiss` на Python 3.12 (`.[dev,faiss,pdf,docx,morphology]` — с векторным
  индексом FAISS, но без тяжёлых пакетов нейросетей): `ruff check .` и `pytest`.

Те же команды можно запустить локально:

```bash
ruff check .        # стиль и типичные ошибки
pytest              # тесты — работают без Ollama и без GPU

# Проверка разметки оценочных наборов (наличие фактов в документах, формат ловушек и т.д.)
python scripts/validate_eval.py data/eval/sample_qa.jsonl --docs-root data/sample_docs --min-samples 10 --min-traps 2
python scripts/validate_eval.py data/eval/bm25_morphology_qa.jsonl --docs-root data/sample_docs --min-samples 30 --retrieval-only
python scripts/validate_eval.py data/eval/linuxcnc_getting_running_qa.jsonl --docs-root data/test_docs --min-samples 40 --min-traps 5
python scripts/validate_eval.py data/eval/linuxcnc_getting_running_first10_qa.jsonl --docs-root data/test_docs --min-samples 10 --min-traps 0
python scripts/validate_eval.py data/eval/linuxcnc_ru_110.jsonl --docs-root data/test_docs --min-samples 100 --min-traps 10
python scripts/validate_eval.py data/eval/holdout.jsonl --docs-root data/test_docs --min-samples 50 --min-traps 5
```

## Правила

- **Ветки и коммиты.** Одна задача — одна ветка (`feature/hybrid-rerank`, `fix/pdf-encoding`).
  Сообщение коммита лучше писать в повелительном наклонении с сутью изменения:
  «Добавить ранжирование…», «Исправить разбор отказов…».
- **Тесты.** Новая логика поиска, разбиения на фрагменты или метрик сопровождается тестом в `tests/`.
  Тесты не должны требовать сети или моделей — используйте `HashingEmbedder` и `FakeLLM`.
- **Метрики.** Любое изменение, влияющее на качество ответов (промпт, размер чанка, поиск, модель),
  желательно сопровождать сравнением `techdoc eval` до и после (в одинаковых условиях) в описании PR.
  Исторические JSON-отчёты в `reports/` не перезаписываются — новые замеры сохраняются отдельно
  или оформляются отдельным офлайн-пересчётом с пояснением метода.
- **Оценочные наборы.** У `must_include` каждый обязательный факт должен дословно (с точностью до
  регистра/ё и десятичной запятой) входить в `reference_answer` и быть проверен в исходном документе;
  при изменении наборов прогоняйте `scripts/validate_eval.py`.
- **Документация партнёров** никогда не попадает в репозиторий и не отправляется на внешние серверы/GPU:
  кладите её только в локальную папку `data/private/` (она в `.gitignore`). Внешние GPU можно
  использовать только с публичными данными из репозитория.
- **Лицензии.** Код — MIT, тексты и вырезки документации LinuxCNC — GFDL-1.1-or-later, бенчмарк
  вопросов — двойная лицензия. Подробности и обязательные уведомления — в
  [LICENSES/README.md](LICENSES/README.md) и [data/eval/BENCHMARK_LICENSE.md](data/eval/BENCHMARK_LICENSE.md).

## Структура кода

| Модуль | За что отвечает |
|---|---|
| `loaders.py` | чтение TXT/MD/PDF/DOCX, карта страниц PDF (`page_map`) |
| `chunking.py` | структурное разбиение на фрагменты с привязкой к страницам |
| `embeddings.py`, `llm.py` | интерфейсы моделей и их реализации (Ollama, локальные модели, офлайн-заглушки для тестов) |
| `vector_store.py`, `lexical.py`, `retriever.py` | векторный индекс, BM25, гибридный поиск и переранжирование |
| `prompts.py`, `rag.py` | промпты, распознавание отказов `is_refusal` и сам пайплайн «вопрос → ответ со ссылками» |
| `markdown_utils.py` | аккуратная обрезка Markdown для отчётов |
| `evaluation/` | метрики (`metrics.py`), наборы (`dataset.py`), проверка разметки (`validate.py`), LLM-судья (`judge.py`), прогон (`runner.py`) |
| `cli.py` | команды `techdoc …` (`doctor`, `ingest`, `search`, `ask`, `chat`, `eval`, `init-config`) |
| `training/` | черновик контура LoRA — **период 2**, в периоде 1 не используется (см. `training/README.md`) |

## Вопросы

Открывайте issue — шаблоны подскажут, что указать.
