#!/usr/bin/env bash
# Первичная настройка арендованного GPU-сервера (Ubuntu 22.04 / 24.04) под итоговый сеанс периода 1:
#   рабочие модели: qwen3.5:4b, qwen3.5:9b; судья: qwen3.5:27b;
#   эмбеддеры: qwen3-embedding:0.6b, bge-m3; дополнительно (необязательно): gemma4:12b.
#
# Запуск из корня склонированного репозитория:
#   bash scripts/server_setup.sh
# Дополнительные флаги:
#   --no-pull       не скачивать модели (только Python/окружение и проверки)
#   --skip-system   не ставить системные пакеты и Ollama (если уже установлены)
set -euo pipefail

NO_PULL=0
SKIP_SYSTEM=0
for arg in "$@"; do
  case "$arg" in
    --no-pull) NO_PULL=1 ;;
    --skip-system) SKIP_SYSTEM=1 ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *) echo "Неизвестный аргумент: $arg" >&2; exit 2 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_ROOT"
if [[ ! -f pyproject.toml ]]; then
  echo "Ошибка: не найден pyproject.toml в $REPO_ROOT" >&2
  exit 1
fi

if [[ "$(id -u)" -eq 0 ]]; then
  SUDO=""
else
  SUDO="sudo"
fi

echo "=== 1/5. Проверка GPU ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
else
  echo "ВНИМАНИЕ: nvidia-smi не найден. Проверьте, что арендован сервер с NVIDIA GPU и драйвером."
fi

if [[ "$SKIP_SYSTEM" -eq 0 ]]; then
  echo "=== 2/5. Системные пакеты и Ollama ==="
  export DEBIAN_FRONTEND=noninteractive
  $SUDO apt-get update -qq
  $SUDO apt-get install -y -qq curl tmux python3 python3-venv python3-pip

  if ! command -v ollama >/dev/null 2>&1; then
    curl -fsSL https://ollama.com/install.sh | sh
  fi

  # Настройки лимитов Ollama: одновременно в памяти максимум отвечающая + эмбеддер;
  # перед судьёй наш скрипт явно выгружает их через keep_alive: 0.
  if command -v systemctl >/dev/null 2>&1 && systemctl list-unit-files ollama.service >/dev/null 2>&1 \
      && systemctl cat ollama.service >/dev/null 2>&1; then
    $SUDO mkdir -p /etc/systemd/system/ollama.service.d
    $SUDO tee /etc/systemd/system/ollama.service.d/protalant.conf >/dev/null <<'EOF'
[Service]
Environment="OLLAMA_MAX_LOADED_MODELS=2"
Environment="OLLAMA_NUM_PARALLEL=1"
Environment="OLLAMA_KEEP_ALIVE=30m"
EOF
    $SUDO systemctl daemon-reload
    $SUDO systemctl restart ollama || true
  else
    # Среда без systemd (например, Docker-контейнер у хостера): запускаем ollama serve в tmux.
    pkill -x ollama 2>/dev/null || true
    sleep 2
    if ! tmux has-session -t ollama 2>/dev/null; then
      tmux new-session -d -s ollama \
        "OLLAMA_MAX_LOADED_MODELS=2 OLLAMA_NUM_PARALLEL=1 OLLAMA_KEEP_ALIVE=30m ollama serve"
    fi
  fi
else
  echo "=== 2/5. Пропуск системной настройки (--skip-system) ==="
fi

echo "Ожидание ответа Ollama по http://localhost:11434 ..."
for _ in $(seq 1 30); do
  if curl -fsS http://localhost:11434/api/version >/dev/null 2>&1; then
    break
  fi
  sleep 2
done
if ! curl -fsS http://localhost:11434/api/version >/dev/null 2>&1; then
  echo "Ошибка: Ollama не поднялась на localhost:11434. Проверьте: systemctl status ollama или tmux attach -t ollama" >&2
  exit 1
fi

echo "=== 3/5. Виртуальное окружение Python ==="
python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev,faiss,pdf,docx,morphology]"

if [[ "$NO_PULL" -eq 0 ]]; then
  echo "=== 4/5. Скачивание моделей для итогового сеанса периода 1 ==="
  ollama pull qwen3-embedding:0.6b
  ollama pull bge-m3
  ollama pull qwen3.5:4b
  ollama pull qwen3.5:9b
  ollama pull qwen3.5:27b
  # Дополнительная модель из другого семейства: её отсутствие не должно ронять установку.
  ollama pull gemma4:12b || echo "ВНИМАНИЕ: gemma4:12b не скачалась — блок gemma4 будет пропущен скриптом сеанса."
else
  echo "=== 4/5. Скачивание моделей пропущено (--no-pull) ==="
fi

echo "=== 5/5. Офлайн-проверки кода и конфигов для doctor ==="
ruff check .
pytest -q
python scripts/validate_eval.py data/eval/sample_qa.jsonl --docs-root data/sample_docs --min-samples 10 --min-traps 2
python scripts/validate_eval.py data/eval/bm25_morphology_qa.jsonl --docs-root data/sample_docs --min-samples 30 --retrieval-only
python scripts/validate_eval.py data/eval/linuxcnc_getting_running_qa.jsonl --docs-root data/test_docs --min-samples 40 --min-traps 5
python scripts/validate_eval.py data/eval/linuxcnc_getting_running_first10_qa.jsonl --docs-root data/test_docs --min-samples 10 --min-traps 0
python scripts/validate_eval.py data/eval/linuxcnc_ru_110.jsonl --docs-root data/test_docs --min-samples 100 --min-traps 10
python scripts/validate_eval.py data/eval/holdout.jsonl --docs-root data/test_docs --min-samples 50 --min-traps 5

mkdir -p .tmp
sed 's/model: qwen3.5:0.8b/model: qwen3.5:4b/' config.example.yaml > .tmp/server_4b.yaml
sed 's/model: qwen3.5:0.8b/model: qwen3.5:9b/' config.example.yaml > .tmp/server_9b.yaml
techdoc doctor -c .tmp/server_4b.yaml

cat <<'NEXT'

Готово! Итоговый серверный сеанс периода 1 одной командой (внутри tmux, чтобы не умерло при обрыве SSH):

  source .venv/bin/activate
  python scripts/run_period1_final_session.py --dry-run   # проверка плана без запуска моделей
  tmux new -s session
  python scripts/run_period1_final_session.py --output-dir reports/period1_final_2026_12_27 2>&1 | tee .tmp/period1_final_console.log
  # отсоединиться от tmux: Ctrl+B, затем D
  # вернуться и смотреть прогресс: tmux attach -t session
  # после обрыва/остановки — повторить ту же команду БЕЗ --fresh (продолжит с чекпоинтов)

Быстрая проверка одной связки на 6 вопросах перед длинным сеансом (в .tmp, не в отчёты):
  python scripts/run_server_matrix.py --pairs qwen3.5:4b=qwen3.5:27b --limit 6 --output-dir .tmp/server_smoke
NEXT
