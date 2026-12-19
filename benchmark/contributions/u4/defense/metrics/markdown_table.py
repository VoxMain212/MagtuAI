"""Render Russian markdown table of asserted true reported ratios."""
import argparse
import json
from pathlib import Path

FIELDS = [
    ("Recall@5","recall_at_5"),
    ("MRR@5","mrr_at_5"),
    ("HitRate@5","hit_rate_at_5"),
    ("Context Recall","context_recall"),
    ("Все фрагменты составного в топ-5","multi_evidence_all_annotated_in_search_at_5"),
    ("Все фрагменты составного в контексте","multi_evidence_all_annotated_in_context"),
    ("Полностью правильные ответы","fully_correct_answers"),
    ("Частично правильные ответы","partly_correct_answers"),
    ("Подтверждённость утверждений (faithfulness)","faithfulness"),
    ("Сценарии с галлюцинациями","hallucinations"),
    ("Неподтверждённые утверждения при insufficient","unsupported_claims_when_information_missing"),
    ("Правильные отказы","handling_by_expected_status.insufficient"),
    ("Ложные отказы","false_refusals"),
    ("Правильные запросы уточнения","handling_by_expected_status.clarify"),
    ("Обработка реальных конфликтов","handling_by_expected_status.conflict"),
    ("Техническая успешность","technical_success_rate"),
    ("Технические сбои","technical_failure_rate"),
    ("Общая успешность","scenario_success"),
]
def read(path,k):
    obj=json.loads(path.read_text(encoding="utf-8"))["overall"]
    for part in k.split("."):
        obj=obj[part]
    return obj

def render(r):
    n,d,v=r["numerator"],r["denominator"],r["value"]
    percent=("неприменимо" if d==0 else "не оценено") if v is None else f"{100*v:.2f} %".replace(".",",")
    return f"{n:.6g}/{d} ({percent})".replace(".",",")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dev",type=Path,required=True)
    p.add_argument("--holdout",type=Path,required=True)
    a=p.parse_args()
    print("| Метрика | Открытый dev | Закрытый holdout |")
    print("|---|---:|---:|")
    for title,k in FIELDS:
        print(f"| {title} | {render(read(a.dev,k))} | {render(read(a.holdout,k))} |")
