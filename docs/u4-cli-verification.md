# У4: проверка формирования результатов через общий CLI

Проверено на `main` `d66b0ce` через установленную точку входа `magtuai` (Python 3.12.16; отдельное окружение, пакет собран из этого коммита). API тоже запущен через общий CLI. Ollama, VK и реальный корпус для этой проверки не использовались.

## Воспроизведение

В активированном окружении проекта, из корня репозитория:

```bash
# Терминал 1
magtuai api --mode fixture --port 19389

# Терминал 2
out=var/benchmark/cli-fixture-001  # выберите новый каталог при повторе
f=benchmark/contributions/u4/fixture
b=benchmark/contributions/u4/generation-demo/results
magtuai benchmark run --base-url http://127.0.0.1:19389 \
  --suite "$f/cases.jsonl" --metadata "$f/run.json" --output "$out"
magtuai benchmark score --run "$out" --reviews "$f/reviews.jsonl" > "$out/score.json"
touch "$out/no-reviews.jsonl"
magtuai benchmark score --run "$out" --reviews "$out/no-reviews.jsonl" > "$out/partial.json"
magtuai benchmark coverage --checklist benchmark/contributions/u4/coverage-checklist.csv > "$out/coverage.json"
magtuai benchmark compare-generation "$b/qwen3" "$b/qwen2" > "$out/comparison-v2.json"
cmp "$b/comparison.json" "$out/comparison-v2.json"
```

| Проверка | Результат |
| --- | --- |
| `run` → `/v1/answer` | `/healthz`: `mode=fixture`, `answer_configured=true`, `answer_source=fixture`; сохранены входы, наблюдения, трассы, контекст, времена и файл сбоев. |
| `score` с оценками | 3/3 зачтённых синтетических сценария, 0/3 технических сбоев. Recall@5, MRR@5 и Context Recall = 1 на единственном кейсе с достаточными данными; правильная обработка 2/2 остальных. В JSON есть общий итог, разбивка dev/holdout, темы и темы holdout. |
| `score` без оценок | Поиск рассчитан; correctness, hallucinations и scenario_success не подменены нулём: в поле `value` записано `null`. |
| `coverage` до снимка У2 | 50 потребностей помечены `not_checked`, ноль фактически проверено, `coverage_final=null`, а не «0% охвата». |
| `compare-generation` на архиве v2 | JSON совпадает побайтно с сохранённой сводкой; модели не запускались, исторические результаты не менялись. |

`score`, `coverage` и `compare-generation` автоматически печатают **JSON** в stdout; команды выше сохраняют его в отдельных файлах. Оформленный Markdown/PDF, текстовые выводы и экономическая интерпретация этим CLI **не генерируются**: их готовит автор отчёта, перенося числители, знаменатели, параметры и ограничения из конкретного прогона. Качество ответа, обоснованность и нужную реакцию для реального прогона всё равно проверяет человек: в `score` передаются финальные Review, а не автоматически придуманные оценки. Сводка генерации без поиска сравнивает тексты, ошибки и времена; рубрика качества задаётся отдельно. Эти результаты проверки формата не оценивают систему на данных МГТУ. Полный протокол метрик и расчёта: [отчёт У4](u4-benchmark-report.md).
