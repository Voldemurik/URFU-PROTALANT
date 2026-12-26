# LinuxCNC-RU-110 — открытый русскоязычный набор для проверки RAG (v2)

Файл `linuxcnc_ru_110.jsonl` содержит **110 вопросов на русском языке** к реальному фрагменту документации LinuxCNC 2.9: **94 отвечаемых** и **16 вопросов-ловушек** (14,5 %). Начиная с версии набора **v2 (26.12.2026)** эталонные ответы `reference_answer` и обязательные факты `must_include` **всех 110 записей написаны на русском языке** (команды, пути, URL, хеши, имена интерфейсов и дословно процитированные в эталоне термины источника вроде `no longer maintained` у `lc84` оставлены в исходном написании; каждый факт `must_include` обязательно входит в свой `reference_answer`).

Если термины вроде «чанк», «эмбеддинг», «recall@k» или «MRR» пока незнакомы, загляните в [словарь простым языком](../../docs/glossary.md).

## Файлы каталога `data/eval`

| Файл | Сколько вопросов | Для чего нужен |
|---|---|---|
| `linuxcnc_ru_110.jsonl` | 110 (94 + 16 ловушек) | Основной русскоязычный открытый набор v2, перемешанный порядок строк, поле `split` (`dev`/`holdout` по 55) |
| `holdout.jsonl` | 55 (47 + 8 ловушек) | Контрольная (отложенная) половина: строки `split == "holdout"` в том же порядке. Используется только для честной финальной проверки, не для подбора настроек и не для обучения |
| `linuxcnc_getting_running_qa.jsonl` | 42 (36 + 6 ловушек) | Первый русскоязычный набор разделов 1.3–1.4 (вопросы на русском, исторические эталоны и `must_include` на английском) — сохранён для воспроизводимости старых замеров |
| `linuxcnc_getting_running_first10_qa.jsonl` | 10 | Первые 10 строк `linuxcnc_getting_running_qa.jsonl` (быстрая проверка, занимает минуты вместо часов) |
| `sample_qa.jsonl` | 13 (11 + 2 ловушки) | Учебный набор по трём вымышленным русским документам `data/sample_docs/` |
| `bm25_morphology_qa.jsonl` | 30 | Набор только для проверки лексического поиска BM25 и морфологии (`--retrieval-only`, поле `must_include` специально пустое) |

## Состав и происхождение

- Источник: разделы **1.3–1.4** *LinuxCNC Documentation 2.9*, страницы **61–70 полного PDF** (страницы **6–15** 25-страничной вырезки `docs/LinuxCNC_Documentation_2.9.pdf`).
- Индексируемый документ: `data/test_docs/LinuxCNC_Getting_and_Running_10_pages.md` (производный Markdown, лицензия GFDL-1.1-or-later).
- Паспорт источника и SHA-256 зарегистрированы в `docs/corpus.md` и `data/corpus/manifest.json`.
- Темы: установка, образы и контрольные суммы, ядра реального времени, Debian/Raspberry Pi, запуск и Configuration Selector.
- Вопросы, эталонные ответы и обязательные факты составлены вручную автором проекта по тексту источника, **без генеративной модели и без участия инженеров эксплуатации LinuxCNC** (в отличие от целевого протокола на будущее).
- Правильное поведение на ловушке — отказ («в документации нет информации…»), а не догадка.

Набор измеряет поиск и поведение RAG на узком фрагменте одного англоязычного руководства. Это не общий тест знаний LinuxCNC и не замена мультидокументному корпусу предприятия.

## Что изменилось в v2 (26.12.2026) по сравнению с v1

1. **Переведены все эталоны.** В v1 `lc01–lc42` имели английские `reference_answer`, а вопросы были русскими — из-за этого метрика совпадения слов `token_f1` и проверка фактов `must_include` штрафовали правильные русские ответы модели. В v2 все 110 эталонов на русском, а `must_include` (2–4 ключевых факта, команды или хеши) на 100 % входит в `reference_answer`.
2. **Заполнен `relevant_chunks` дословными подстроками-пробами** (1–2 на вопрос) вместо ID чанков. Проба — уникальная строка источника длиной от 16 символов, которая целиком помещается в один чанк при `chunk_size` = 400, 700, 900 и 1200. Поэтому разметка не «протухает» при смене размера чанка. Важно: когда у вопроса **одна** проба, метрики чанкового recall и hit rate численно совпадают — это нормально и описано в [docs/evaluation.md](../../docs/evaluation.md).
3. **Исправлены ошибки разметки:**
   - `lc89`: раньше спрашивалось «какие четыре интерфейса входят в `by_interface`», хотя в документации их **восемь** — вопрос и эталон исправлены на полный список из восьми имён;
   - `lc105` (была ложная ловушка): старый вопрос «Какой пароль root рекомендует установщик Debian Bookworm?» имеет **прямой ответ в документе** («не вводите пароль root»), поэтому правильный ответ считался бы ошибкой! Вопрос заменён на отсутствующую в документе тему: «Какой пароль root по умолчанию задан в Live-образе LinuxCNC для входа в систему?»;
   - все 16 эталонов ловушек приведены к формату «В предоставленной документации нет информации о …» и проверяются текущим детектором отказов `is_refusal`.
4. **Ловушки перемешаны по всему файлу**, а не собраны в конце (`SHUFFLE_SEED = 42`; в первых 10 строках есть и отвечаемые вопросы, и ловушки). Идентификатор `lcNN` остался стабильным именем вопроса, но **больше не совпадает с номером строки в файле**. Поэтому `--limit 10` на v2 берёт первые 10 перемешанных строк — это **не** исторический срез `lc01–lc10`!
5. **Добавлено разбиение `dev`/`holdout`** (по 55 вопросов: 47 отвечаемых + 8 ловушек в каждой; seed разбиения `dev` = 42, seed перемешивания ловушек = 43) и отдельный файл `holdout.jsonl`.
6. **В старых наборах `linuxcnc_getting_running_qa.jsonl` и `..._first10_qa.jsonl`** исправлен `must_include` у `lc06` (теперь `["real-time kernel", "Raspbian"]` — раньше факт `cannot migrate` отсутствовал в самом эталоне и занижал метрику) и у `lc32` (`["PREEMPT_RT", "default kernel"]` — вместо отсутствующего факта). Поля `reference_answer` там **не менялись**, чтобы исторические `token_f1` оставались воспроизводимыми; исторические числа прогонов в отчётах не пересчитывались задним числом.

## Формат JSONL

Каждая строка — один JSON-объект со всеми полями `EvalSample`:

| Поле | Назначение |
|---|---|
| `id` | стабильный идентификатор вопроса `lc01`–`lc110` (порядок строк в файле перемешан) |
| `question` | вопрос на русском языке |
| `reference_answer` | эталонный ответ на русском языке (у ловушки — формулировка отказа) |
| `relevant_docs` | документы с ответом (`["LinuxCNC_Getting_and_Running_10_pages.md"]`); у ловушки `[]` |
| `relevant_chunks` | дословные подстроки источника, по которым засчитывается релевантный чанк (или ID вида `file.md#0`); у ловушки `[]` |
| `must_include` | обязательные факты, которые должны быть в ответе; все входят в `reference_answer`; у ловушки `[]` |
| `answerable` | `true` для обычного вопроса, `false` для ловушки |
| `tags` | тема и тип вопроса; у ловушек первый тег — `trap` |
| `benchmark_language` | язык вопроса и эталона (`ru`) |
| `source_sections` | номера разделов документации (например `["1.3.7.1"]`), у ловушек `[]` |
| `split` | `dev` (можно настраивать промпты, параметры поиска и обучать на этих вопросах) или `holdout` (только финальный контроль) |

## Валидация разметки (без запуска моделей и GPU)

Валидатор проверяет структуру, дубликаты, существование файлов `relevant_docs`, вхождение `must_include` в `reference_answer`, наличие технических фактов и проб в исходном тексте и корректность `split`. Все шесть наборов проверяются в CI:

```bash
python scripts/validate_eval.py data/eval/sample_qa.jsonl --docs-root data/sample_docs --min-samples 10 --min-traps 2
python scripts/validate_eval.py data/eval/bm25_morphology_qa.jsonl --docs-root data/sample_docs --min-samples 30 --retrieval-only
python scripts/validate_eval.py data/eval/linuxcnc_getting_running_qa.jsonl --docs-root data/test_docs --min-samples 40 --min-traps 5
python scripts/validate_eval.py data/eval/linuxcnc_getting_running_first10_qa.jsonl --docs-root data/test_docs --min-samples 10 --min-traps 0
python scripts/validate_eval.py data/eval/linuxcnc_ru_110.jsonl --docs-root data/test_docs --min-samples 100 --min-traps 10
python scripts/validate_eval.py data/eval/holdout.jsonl --docs-root data/test_docs --min-samples 50 --min-traps 5
```

## Протокол оценки на v2

1. Создайте `config.yaml`, если его ещё нет (`techdoc init-config config.yaml` или скопируйте `config.example.yaml`), и отредактируйте под свою машину.
2. Индексируйте **только** `data/test_docs/LinuxCNC_Getting_and_Running_10_pages.md`. Тогда `doc_id` в индексе будет равен `"LinuxCNC_Getting_and_Running_10_pages.md"` и совпадёт с `relevant_docs`. Если проиндексировать папку `data/test_docs` вместе с другими файлами или проиндексировать PDF из `docs/` (у которого `doc_id` — имя PDF), метрики попадания в документ `recall@k` станут нулевыми или неинформативными.
3. Сохраняйте полный YAML-конфиг и JSON-отчёт. Фиксируйте модель LLM, квантование, модель эмбеддингов, число чанков, `chunk_size`, `chunk_overlap`, `top_k`, `candidates` и настройки переранжирования/верификации.
4. Настройку параметров проводите на `dev` (`--split dev` в `scripts/run_final_benchmark.py`), финальную честную проверку — на `holdout` (`--split holdout` или `techdoc eval data/eval/holdout.jsonl`). Не сравнивайте напрямую числа, полученные на v1 и на v2: разметка фактов и эталонов изменилась.
5. Основные метрики поиска по фрагментам: `retrieval/chunk_recall@k`, `retrieval/chunk_hit_rate`, `retrieval/chunk_mrr` (считаются только там, где задан `relevant_chunks`). Документные `recall@k`/`mrr` на корпусе из одного файла почти всегда равны 1.0 (потолок одного документа) и не доказывают качество ранжирования.
6. Качество ответа оценивайте по `answer/must_include`, `answer/token_f1` (вспомогательная: перефразирование занижает её), `citations/precision` и `citations/recall`. Внимание: `citations/*` усредняются **только по ответившим** (не отказавшимся) отвечаемым вопросам — модель, которая почти всегда отказывается, может показывать 100 % точность ссылок на горстке ответов. Смотрите её вместе с `answer/answered_rate` и `hallucination/false_refusal_rate`.
7. Надёжность оценивайте парой метрик `hallucination/trap_refusal_rate` (выше лучше — доля пойманных ловушек) и `hallucination/false_refusal_rate` (ниже лучше — доля необоснованных отказов на обычных вопросах). На 29 первых ответах v1 ловушек не было, поэтому `trap_refusal_rate` там не определён.
8. LLM-судья необязателен и не заменяет автоматические метрики. По умолчанию судьёй выступает та же модель из `llm.model`, что и отвечала (на слабом ПК это сознательный компромисс — «самосуд»). Для независимой оценки передавайте другую модель через `--judge --judge-model <модель>`.

Пример полного прогона через CLI:

```bash
techdoc init-config config.yaml   # один раз, если config.yaml ещё нет
techdoc ingest data/test_docs/LinuxCNC_Getting_and_Running_10_pages.md -c config.yaml
techdoc eval data/eval/holdout.jsonl -c config.yaml \
  --report-json reports/holdout.json --report-md reports/holdout.md
```

Пример возобновляемого прогона с чекпоинтом (продолжает с места остановки при повторном запуске с теми же `--config` и `--output-dir`):

```bash
python scripts/run_final_benchmark.py data/test_docs/LinuxCNC_Getting_and_Running_10_pages.md \
  data/eval/linuxcnc_ru_110.jsonl --config config.yaml --split holdout \
  --output-dir reports/holdout_final
```

**Уже выполненный полный прогон v2 (27.12.2026).** Все 110 вопросов набора v2 прогнаны на арендованном GPU-сервере (RTX 3090 24 ГБ, Ollama 0.40.26, код тега `v1.1.5`) **раздельно** на двух половинах — `holdout` (55 = 47 + 8 ловушек, `data/eval/holdout.jsonl`) и `dev` (55 = 47 + 8, через `--split dev`) — в базовом режиме `baseline` **без верификатора** для трёх связок «ответчик → судья»: `qwen3.5:4b → qwen3.5:9b`, `qwen3.5:9b → qwen3.5:27b`, `qwen3.5:4b → qwen3.5:27b` (скрипт `scripts/run_server_matrix.py`, ни одного «самосуда»). Во всех 6 оценках получено **55/55 ответов и 55/55 распознанных вердиктов судьи** (`judge_unparsed = 0`), доля отражённых ловушек `trap_refusal = 1.000` в обеих половинах у всех связок. Сравнение режимов `strict` и верификатора на v2 в этом прогоне **не проводилось** (это остаётся открытой задачей периода 1). Раздельные таблицы, пересчёт `is_refusal` v3 и подробный разбор простым языком — в [отчёте серверной матрицы](../../reports/server_matrix_2026_12_27/REPORT.md) и в [docs/evaluation.md](../../docs/evaluation.md#серверная-матрица-на-linuxcnc-ru-110-v2-с-независимыми-судьями-27122026).

Подготовка SFT-файла только из `dev`-части (чтобы будущее дообучение периода 2 не видело `holdout`):

```bash
python -c "import json, pathlib; src = pathlib.Path('data/eval/linuxcnc_ru_110.jsonl'); out = pathlib.Path('training/data/dev_55.jsonl'); out.parent.mkdir(parents=True, exist_ok=True); rows = [json.loads(l) for l in src.read_text(encoding='utf-8').splitlines() if l.strip()]; dev = [r for r in rows if r.get('split') == 'dev']; out.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in dev), encoding='utf-8'); print('dev rows:', len(dev))"
```

## Лицензия

Оригинальная разметка вопросов и авторская структура набора распространяются по **CC BY 4.0** (см. `BENCHMARK_LICENSE.md`). При использовании укажите: «LinuxCNC-RU-110, проект TechDoc Assistant, 2026», ссылку на https://github.com/Voldemurik/URFU-PROTALANT и перечень внесённых вами изменений.

Формулировки эталонных ответов, пересказывающие или цитирующие текст документации LinuxCNC, являются производными от неё и остаются под **GFDL-1.1-or-later**, как и сама документация LinuxCNC (текст лицензии — в `LICENSES/GFDL-1.1.txt`, карта лицензий — в `LICENSES/README.md`). Код проекта распространяется по MIT (`LICENSE`).
