"""Readable copy of the blind package, without reviews or quality summary."""
import argparse
import json
from pathlib import Path

def print_packet(path):
    manifest,*cases=[json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if manifest["record_type"]!="manifest" or len(cases)!=manifest["reviewable_cases"]:
        raise ValueError("the blind packet is incomplete")
    print("# MagtuAI: пакет для слепой проверки\n")
    print(f"Прогон: {manifest['run_id']} • Раздел: {manifest['split']} • Сценариев: {len(cases)}\n")
    print(f"Digest базы: {manifest['knowledge_digest']}\n")
    print("Сначала заполните слепую форму и сохраните свою оценку. Здесь нет результатов разметки У4.\n")
    for row in cases:
        if row.get("record_type")!="case" or row["run_id"]!=manifest["run_id"]:
            raise ValueError("mixed or invalid rows")
        print(f"## {row['case_id']}\n")
        print(row["question"],"\n")
        print(f"**Ожидаемый статус:** {row['expected_status']}. **Фактический:** {row['actual_status']}.\n")
        print("**Критерии:**")
        for t in row["criteria"]:
            print("-",t)
        if row["absence_check"]:
            print("\n**Проверка отсутствия:**",row["absence_check"])
        print("\n**Ответ:**")
        for line in row["actual_answer"].splitlines():
            print(">",line)
        print("\n**Источники и цитаты:**")
        for src in row["sources"]:
            print("-",src["title"],src["url"],f"({src['source_id']})")
        for src in row["citations"]:
            for q in src["evidence"]:
                print(f"  - {q['chunk_id']}: {q['quote']}")
        print("\n**Позиции выдачи:**",", ".join(f"{r['rank']}. {r['chunk_id']}" for r in row["retrieved_chunks"]) or "пусто")
        print("\n**Контекст, реально переданный генератору:**")
        for c in row["context_to_generator"]:
            print(f"- {c['chunk_id']}: {c['text']}")
        if not row["context_to_generator"]:
            print("- Пустой контекст.")
        print()

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet",type=Path)
    print_packet(p.parse_args().packet)
