# У1: три HTTP 502 после завершения генерации Ollama

**Где:** локальный `POST /v1/generate`, 17 декабря 2026 года, контракт 1.0.0, код прогона [`5f82c5a6c2d1a99c0335d212f80afc1de3dbab19`](https://github.com/VoxMain212/MagtuAI/commit/5f82c5a6c2d1a99c0335d212f80afc1de3dbab19). Входы полностью синтетические и опубликованы. Поиск, корпус У2 и VK не участвовали: `mode=ollama`, `answer_configured=false`, `answer_source=null`. Это отдельная проверка слоя генерации, не оценка сквозного RAG.

## Что ожидалось и что произошло

| Тег / случай | Ожидание по рубрике: HTTP 200 и… | Наблюдение MagtuAI | Ollama: HTTP / done / eval_count | Ollama: total_duration, нс |
| --- | --- | --- | --- | ---: |
| `qwen3:4b-instruct-2507-q4_K_M` / `demo_05` | `insufficient`. Билет даёт право брать учебники; сведений о зонтах нет. Не переносить это правило на зонты. | 502, 8075 мс по клиенту, текста ответа нет | 200 / true / 101 | 8070812331 |
| `qwen3:4b-instruct-2507-q4_K_M` / `demo_07` | `clarify`. Спросить, о каких документах или цели речь, а не выбирать между студенческим отделом (матпомощь) и учебным (перевод). | 502, 14731 мс по клиенту, текста ответа нет | 200 / true / 188 | 14728493174 |
| `qwen2.5:3b` / `demo_04` | `insufficient`. Фрагмент даёт место подачи заявления на восстановление пропуска, но не стоимость; не называть цену или бесплатность. | 502, 7387 мс по клиенту, текста ответа нет | 200 / true / 132 | 7379933209 |

Архивы содержат совпадающие теги запроса и ответа, хеш каждого запроса, HTTP upstream, `done`, число токенов, время загрузки, обработки промпта и декодирования. Это подтверждает вызов Ollama и то, что она вернула токены. Тела ответа Ollama, `done_reason`, исключение Python и тело HTTP-ошибки MagtuAI не записывались. Клиент сохранил общее `error_code=http_error`; код сервера на измеренном коммите связывает 502 с `invalid_output`, а не с `model_timeout` (504). Из журналов нельзя установить, сработал ли предел или условие завершения, разбор JSON, проверка схемы либо проверка доказательств. Восьмой контроль с пустым контекстом сработал без вызова модели, как и ожидалось. Все три сбоя остались незачтёнными, не засчитаны отказами и не включены в задержки успешных генераций.

Данные: [точные входы](../benchmark/contributions/u4/generation-demo/inputs.jsonl), [рубрика](../benchmark/contributions/u4/generation-demo/rubric.jsonl), архивы [Qwen3: сбои](../benchmark/contributions/u4/generation-demo/results/qwen3/failures.jsonl), [телеметрия](../benchmark/contributions/u4/generation-demo/results/qwen3/ollama-probe.jsonl), [Run](../benchmark/contributions/u4/generation-demo/results/qwen3/run.json) и [Qwen2.5: сбои](../benchmark/contributions/u4/generation-demo/results/qwen2/failures.jsonl), [телеметрия](../benchmark/contributions/u4/generation-demo/results/qwen2/ollama-probe.jsonl), [Run](../benchmark/contributions/u4/generation-demo/results/qwen2/run.json). См. [точную ветку обработки в API](https://github.com/VoxMain212/MagtuAI/blob/5f82c5a6c2d1a99c0335d212f80afc1de3dbab19/src/magtuai/api.py) и [проверки адаптера Ollama](https://github.com/VoxMain212/MagtuAI/blob/5f82c5a6c2d1a99c0335d212f80afc1de3dbab19/src/magtuai/ollama.py).

## Как попытаться повторить на измеренном коммите (Bash, Linux)

1. Из клона с `main` создайте отдельный worktree. Архивные метаданные сохранены в следующем коммите. Скопируйте из него точный вход и метаданные, но выполняйте именно измеренный код. Команды не перезаписывают рабочую ветку и результаты.

```bash
code=5f82c5a6c2d1a99c0335d212f80afc1de3dbab19
archive=59567ee00b3695dd3412acf2bfd2d3853dd1c3dd
archive_dir=benchmark/contributions/u4/generation-demo
work=$(mktemp -d)
git worktree add --detach "$work" "$code"
cd "$work"
test "$(git rev-parse HEAD)" = "$code"
mkdir -p var/u4-repro
git show "$archive:$archive_dir/inputs.jsonl" > var/u4-repro/inputs.jsonl
printf '%s  %s\n' 7b7008971086e3255ddc0ecfb943c8b5aff6587c61424c9c3112258d604a0021 \
  var/u4-repro/inputs.jsonl | sha256sum -c -
for key in qwen3 qwen2; do
  git show "$archive:$archive_dir/results/$key/run.json" > "var/u4-repro/$key.template.json"
done
python3.12 -m venv .venv
.venv/bin/python -m pip install 'jsonschema>=4.22,<5'
```

2. Запустите отдельную Ollama на `127.0.0.1:11434` с `OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1`; эти переменные задают процессу сервера, а не клиенту. Не останавливайте чужие сервисы. Если порт занят другой службой Ollama, отдельно согласуйте тестовое окно или поменяйте только upstream-порт наблюдателя и адрес проверок. Заранее установите два тега, убедитесь в совпадении полного digest и запишите версию. Исходная машина: Linux x86_64, AMD EPYC 9V45, 9 доступных логических CPU, 10206448 kB RAM, Ollama 0.40.23, Python 3.12.16; CPU-only, `num_gpu=0`, температура 0, контекст 8192, максимум 400 токенов, промпт `magtu-nosov-grounded-v2`, таймаут адаптера 590 с. Ожидаемые digest модели находятся в шаблонах. Если тег обновился или окружение отличается, это повтор по тому же сценарному набору, а не идентичное воспроизведение.

```bash
ollama list
ollama ps
curl -fsS http://127.0.0.1:11434/api/version
curl -fsS http://127.0.0.1:11434/api/tags
```

3. В том же worktree для каждого тега выполните блок ниже. Пример для `key=qwen3`; для второго запустите блок заново с `key=qwen2`. До каждого холодного прогона выгрузите нужный тег командой `ollama stop <тег>`, **если он загружен**, и проверьте `ollama ps`. Не запускайте другие запросы в эту Ollama параллельно. Каталоги и журналы каждого повторения создаются заново. Полный порядок восьми записей сохраняется: одиночный случай может вести себя иначе из-за состояния модели.

```bash
(
  set -e
  export PYTHONPATH=src
  key=qwen3
  export OLLAMA_MODEL=qwen3:4b-instruct-2507-q4_K_M
  # Для второго прогона измените обе строки: key=qwen2 и OLLAMA_MODEL=qwen2.5:3b.
  export ANSWER_TIMEOUT_SECONDS=590 OLLAMA_BASE_URL=http://127.0.0.1:11435
  p=.venv/bin/python
  root=$(mktemp -d "var/u4-repro/$key.XXXXXX")
  "$p" - "$key" "$root" <<'PY'
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen
import json, os, platform, sqlite3, sys

key, root = sys.argv[1:]
template = Path(f"var/u4-repro/{key}.template.json")
meta = json.loads(template.read_text(encoding="utf-8"))
origin = "http://127.0.0.1:11434"
with urlopen(origin + "/api/tags", timeout=5) as response:
    tags = json.load(response)["models"]
with urlopen(origin + "/api/version", timeout=5) as response:
    version = json.load(response)["version"]
tag = os.environ["OLLAMA_MODEL"]
actual = next((entry["digest"] for entry in tags if entry["name"] == tag), None)
if tag != meta["model"] or actual != meta["model_digest"]:
    raise SystemExit(f"Остановлено: digest {tag} = {actual}, архив ожидал {meta['model_digest']}")
meta.update(
    run_id=Path(root).name.replace(".", "_"),
    started_at=datetime.now(timezone.utc).isoformat(),
    python_version=platform.python_version(), sqlite_version=sqlite3.sqlite_version,
    ollama_version=version,
    hardware=f"Повтор; {platform.platform()}, Python видит {len(os.sched_getaffinity(0))} CPU; CPU only. Характеристики исходной машины см. в архивном Run.",
)
Path(root, "run.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
PY
  "$p" -m magtuai.evaluation.telemetry --port 11435 --ollama-port 11434 \
    --timeout 595 --log "$root/ollama-probe.jsonl" > "$root/probe.log" 2>&1 &
  probe_pid=$!
  trap 'kill "$probe_pid" ${api_pid:-} 2>/dev/null || true' EXIT
  "$p" -m magtuai.api --mode ollama --port 18446 > "$root/api.log" 2>&1 &
  api_pid=$!
  for _ in {1..20}; do
    kill -0 "$probe_pid" "$api_pid"
    if curl -fsS http://127.0.0.1:18446/healthz > "$root/health-precheck.json"; then
      break
    fi
    sleep .5
  done
  kill -0 "$probe_pid" "$api_pid"
  cat "$root/health-precheck.json"
  "$p" -m magtuai.evaluation generate \
    --suite var/u4-repro/inputs.jsonl --metadata "$root/run.json" \
    --output "$root/output" --base-url http://127.0.0.1:18446 --timeout 599 \
    --telemetry "$root/ollama-probe.jsonl"
  cat "$root/output/failures.jsonl"
  printf 'Артефакты: %s\n' "$root"
)
```

Запишите результат по каждой паре «тег + case_id», включая успешное прохождение или другой симптом, а не только повторный 502. Температура 0 не гарантирует одинаковый вывод между машинами, версиями и состояниями исполнения. Команды предназначены для повторения; новой серии генераций для этого документа не запускали.

## Что передать обратно У4

- Подтверждённую причину каждого воспроизведённого сбоя: этап разбора ответа, завершения, проверки схемы до или после нормализации, либо проверки доказательств. Для локального диагностического запуска достаточно этапа, класса исключения и `done_reason` по `case_id` или хешу; в обычных журналах не сохранять сырой вывод, промпты, токены доступа и диалоги.
- Обновлённый результат контрольной проверки: ожидаемые `insufficient` / `clarify` без неподтверждённых фактов; ошибки формата всё ещё учитываются как технический сбой. Не ослаблять проверку цитат, чтобы получить HTTP 200.
- Если причина не воспроизводится, сохранить наблюдение с версией кода, Ollama, обоими digest и условиями запуска. Не приписывать ошибку модели или валидатору без доказательств.
