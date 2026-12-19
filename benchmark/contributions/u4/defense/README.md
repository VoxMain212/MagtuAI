# MagtuAI: исследование для защиты (У4)

**Точка входа:** [исследовательский отчёт](../../../../docs/u4-defense-research.md), [покрытие 50 потребностей](coverage/), [сценарная экономика](economics/), [замеры](performance/), [графики](figures/), [внутренняя и внешняя проверка](review/).

## Что является результатом, а что ещё нет

- Открытый парный пилот: 28 вопросов с одинаковыми эталонами, один снимок. Исходные и повторные результаты не перезаписывались.
- Синтетический контроль трёх моделей: одинаковый контекст, семь модельных случаев и одна программная проверка в каждой серии. Хранится отдельно от фактического поиска МГТУ.
- Предварительный корпус `c92144ee…`: 50 потребностей проверены, 30 открытых сценариев привязаны к активным ID. Ещё 70 кандидатов хранятся приватно. Это 100 рабочих вопросов, **не допуск финальных эталонов или закрытого набора**. У1 [утвердил ядро и новый корпус](https://github.com/VoxMain212/MagtuAI/blob/291146b/docs/acceptance.md); сверка и фиксация набора выполняются по нему.
- [Открытый прогон 30 на c92144ee](open-c92144ee-2026-12-19/) и [аудит утверждённого снимка 7ba72785](coverage/) относятся к разным этапам. Закрытая оценка, внутренний и внешний отзывы, человеко-замеры и замеры на ПК защиты не заменяются открытыми результатами.

## Допуск и точные команды

1. Получить явное подтверждение **У1** (владелец `VoxMain212`). Проверить permalink, автора, определённость формулировки и совпадающие полные commit ядра, commit корпуса, `as_of` и digest. Merge или успешный CI не являются подтверждением. У2 и У3 для допуска больше не требуются.
2. Собрать чистую копию ядра и независимую копию ветки исследования. Сохранить канонические `sources.jsonl`, `chunks.jsonl` из commit корпуса и пересобрать SQLite на утверждённую дату. Если knowledge в дереве ядра отличается, собрать индекс из отдельной копии корпуса через `build_index(kb_dir,index_path,as_of=...)`; не копировать материалы У2 в ветку У4.
3. Откалибровать 100+ эталонов **без ответов модели**. Сопоставить обязательные факты с активным текстом и первоисточником; записать смысловые семейства, альтернативы и обоснования отрицательных случаев. Для пробелов: проверить весь активный корпус по синонимам, датам, названиям и ближайшим тематическим источникам; отсутствие в топ-5 недостаточно. Данный этап может заменить вопросы, утратившие актуальность или пересекающиеся с публичными. Близкие переформулировки и составные пересечения с открытым семейством не брать в holdout. Не засчитывать прошлые демо, опубликованные черновики или issue как независимые. Зафиксировать отдельный журнал смысловой проверки, затем больше не менять эталоны этого эксперимента.
4. Заполнить [шаблон фиксации](review/freeze-template.json) вне checkout; сохранить SHA-256 исходных байтов, версии и эффективные параметры, записать дату/время опыта в Run. Объявить контрольную сумму заранее, но не выкладывать вопросы/критерии. Собрать список доступных команде вопросов по публичным suites/drafts/issues; выгрузить как JSONL с полями question и при наличии family_id. Guard проверяет только байты, схему, некоторые дубли и активные ID; смысловую независимость и подлинность разрешения проверяет человек.

```bash
D=benchmark/contributions/u4/defense
# Из checkout инструментария, только после фиксации:
PYTHONPATH=src python "$D/review/freeze_guard.py" --core-checkout /abs/core \
  --manifest /private/freeze.json --dev /private/dev.jsonl --holdout /private/holdout.jsonl \
  --sources /private/kb/sources.jsonl --chunks /private/kb/chunks.jsonl \
  --public /private/once-exposed-questions.jsonl
# Сборка индекса из отдельно закреплённых материалов, из чистого checkout ядра:
PYTHONPATH=src python -c 'from datetime import date; from pathlib import Path; from magtuai.knowledge.index import build_index; import sys; print(build_index(Path(sys.argv[1]),Path(sys.argv[2]),as_of=date.fromisoformat(sys.argv[3])))' /private/kb /private/frozen.sqlite3 YYYY-MM-DD
OLLAMA_MODEL=qwen3:4b-instruct-2507-q4_K_M ANSWER_TIMEOUT_SECONDS=420 \
  magtuai api --mode ollama --index /private/frozen.sqlite3
```

5. Сверить реальные `/healthz` и локальный Ollama `/api/tags` по манифесту. Убедиться, что HTTP endpoint — реальный API, mode=ollama, answer_source=configured, actual digest совпадает, порт закрыт для постороннего доступа. Захватить health, tags, шаги воспроизведения и Run JSON с версией контракта, started_at UTC, code_commit, as_of, knowledge_digest, sha256 файла suites, точными model/model_digest, версиями Python/SQLite/Ollama, prompt_version, hardware, is_synthetic=false и settings (k, context_max_chars, model_context_tokens, max_output_tokens, temperature, timeout_seconds). Отдельно сохранить manifest с commit корпуса и таймаутом клиента. Не вставлять токены.
6. В другом терминале запустить dev и holdout **в разные новые каталоги**, с отдельными Run и checksums. Хранить private output вне Git. Отчёт покрывает все сценарии, оценки не выбрасывают HTTP/JSON/модельные сбои.

```bash
magtuai benchmark run --suite /private/dev.jsonl --metadata /private/dev-run.json \
  --output /private/dev-run-01 --timeout 430
# Отдельная команда только после подтверждения:
magtuai benchmark run --suite /private/holdout.jsonl --metadata /private/holdout-run.json \
  --output /private/holdout-run-01 --timeout 430
# Из checkout инструментария, после ручной оценки:
PYTHONPATH=src python "$D/metrics/score.py" /private/holdout-run-01 /private/u4-reviews.jsonl \
  --grades /private/grades.csv > /private/holdout-score-01.json
```

7. До раскрытия оценок У4 передать У1 слепой пакет ≥20; итог по другой команде хранить отдельно. При исправлении после вскрытия создавать новый Run, не переписывать и не повышать балл исходного прогона. Открывать частные вопросы в GitHub можно лишь после разрешения и завершения независимой проверки; до этого публиковать только разрешённые сводки.
