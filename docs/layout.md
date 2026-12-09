# Файловая архитектура MagtuAI

Разработка начинается с общей версии контрактов. У каждого участника есть своя ветка, пакет, папка тестов, две папки для вклада и спецификация модуля.

| Роль | Пакет и тесты | Данные | Архитектура |
| --- | --- | --- | --- |
| У1, `feat/core` | `src/magtuai/core/`, `tests/core/` | `knowledge/contributions/u1/`, `benchmark/contributions/u1/` | [Сервис и интеграция](modules/core.md) |
| У2, `feat/knowledge` | `src/magtuai/knowledge/`, `tests/knowledge/` | `knowledge/contributions/u2/`, `benchmark/contributions/u2/` | [База знаний и поиск](modules/knowledge.md) |
| У3, `feat/vk` | `src/magtuai/vk/`, `tests/vk/` | `knowledge/contributions/u3/`, `benchmark/contributions/u3/` | [Транспорт ВКонтакте](modules/vk.md) |
| У4, `feat/evaluation` | `src/magtuai/evaluation/`, `tests/evaluation/` | `knowledge/contributions/u4/`, `benchmark/contributions/u4/` | [Benchmark и оценка](modules/evaluation.md) |

## Общие файлы

- `src/magtuai/types.py` содержит импортируемые контракты Python. Записи передаются как `TypedDict`, что позволяет сериализовать их в JSON. SQL, обработка VK и оценка остаются в своих пакетах.
- `src/magtuai/api.py` и `src/magtuai/ollama.py` обслуживают локальный API и модель. Будущая точка композиции `src/magtuai/__main__.py` принадлежит У1.
- `contracts/` содержит схему записей, манифест путей и контрольный пример. Перед изменением общего интерфейса согласуйте его с владельцами вызывающих модулей. [Интеграционные контракты](../contracts/README.md)
- [База знаний](../knowledge/README.md) и [benchmark](../benchmark/README.md) содержат инструкции по оформлению вкладов. Общие файлы корпуса собирает У2, общий набор сценариев собирает У4.

Пакеты и папки тестов уже созданы. Файлы, помеченные в спецификациях как будущие, добавляет владелец модуля по мере реализации. Для объединения проверяем заявленные публичные интерфейсы и поведение каждого модуля на общем примере. [Порядок общей сборки](integration.md)
