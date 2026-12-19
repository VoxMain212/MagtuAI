"""Generate SVG and CSV figures from pinned public results only, no plotting dependency."""
import argparse
from csv import DictReader, writer
from html import escape
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
DEF=HERE.parent
U4=DEF.parent
TOPIC=dict(structure="Структура вуза",staff="Сотрудники",navigation="Навигация",schedule="Расписание",
           academic_process="Учебный процесс",documents="Документы",financial_support="Материальная поддержка",
           career="Карьера и практика",services="Сервисы",student_life="Внеучебная жизнь")
COLORS=("#12665f","#417eab","#c26735")
def j(path):
    return json.loads(path.read_text(encoding="utf-8"))

def chart(out, file, title, foot, labels, units, series, limit=None):
    mul=max((v for _,vs in series for v in vs),default=1)
    limit=limit or mul or 1
    height=154+len(labels)*(25+27*len(series))
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="{height}" viewBox="0 0 1040 {height}">',
         '<rect width="100%" height="100%" fill="#f3f6f7"/>',
         '<g font-family="DejaVu Sans, Arial, sans-serif" fill="#15242c">']
    def caption(x,y,s,size=16):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}">{escape(str(s))}</text>')
    caption(36,40,title,26)
    caption(36,70,foot,14)
    x=36
    for (name,_),color in zip(series,COLORS):
        svg.append(f'<rect x="{x}" y="84" width="16" height="12" rx="3" fill="{color}"/>')
        caption(x+22,96,name)
        x+=max(218,22+10*len(name))
    for k,label in enumerate(labels):
        y=120+k*(25+27*len(series))
        caption(36,y+16,label)
        for i,(_,values) in enumerate(series):
            value=values[k]
            pos=y+i*27
            width=max(0,535*value/limit)
            svg.append(f'<rect x="304" y="{pos}" width="{width:.2f}" height="16" rx="4" fill="{COLORS[i]}"/>')
            caption(312+width,pos+14,f"{value:,.2f}".rstrip("0").rstrip(".").replace(","," ").replace(".",",")+" "+units,14)
    svg.extend(("</g>","</svg>"))
    (out/f"{file}.svg").write_text("\n".join(svg)+"\n",encoding="utf-8")
    with (out/f"{file}.csv").open("w",encoding="utf-8",newline="") as stream:
        w=writer(stream,lineterminator="\n")
        w.writerow(["категория","единица",*(name for name,_ in series)])
        w.writerows([[label,units,*(vs[i] for _,vs in series)] for i,label in enumerate(labels)])

def build(out):
    out.mkdir(parents=True,exist_ok=True)
    inventory=j(DEF/"coverage"/"by-topic.json")
    cov=inventory["by_topic"]
    snap=inventory["knowledge_digest"][:8]
    labels=[TOPIC[r["topic"]] for r in cov]
    chart(out,"01-topics","Активные источники по десяти темам",f"Снимок {snap}, 19.12.2026 • Техническая инвентаризация",labels,"",
          [("Источники",[r["active_sources"] for r in cov])])
    chart(out,"02-needs","Что покрывают материалы МГТУ",f"Снимок {snap} • 50 потребностей, по пять на направление",labels,"из 5",
          [(ru,[r[k] for r in cov]) for ru,k in (("Полностью","fully"),("Частично","partial"),("Отсутствует","absent"))],5)
    models=j(U4/"generation-demo"/"e728686"/"rubric-summary.json")
    tags=["Qwen3 4B","Qwen2.5 3B","Gemma 3 1B"]
    chart(out,"03-models","Сравнение моделей на одинаковом контексте","Синтетический контроль v3 • Не итоговая оценка RAG",tags,"из 7",
          [("Зачтено",[row["passed"] for row in models])],7)
    old=j(U4/"final-preparation"/"search-snapshots.json")
    cur=j(DEF/"metrics"/"retest-expanded.json")["overall"]
    before=j(U4/"corpus-pilot-2026-12-18"/"score.json")["overall"]
    chart(out,"04-retest","Повтор открытого пилота","Те же 28 вопросов и тот же индекс • b8d2230d",
          ["Успешные сценарии","Технические сбои"],"из 28",
          [("До",[before["scenario_success"]["numerator"],before["technical_failure_rate"]["numerator"]]),
           ("После",[cur["scenario_success"]["numerator"],cur["technical_failure_rate"]["numerator"]])],28)
    keys=("recall_at_5","mrr_at_5","hit_rate_at_5")
    chart(out,"05-search","Поиск на двух снимках базы","Одни 22 исторических положительных вопроса • Отдельно от генерации",
          ["Recall@5","MRR@5","HitRate@5"],"%",
          [(t,[100*old[s][k]["value"] for k in keys]) for t,s in (("b8d2230d","old"),("c92144ee","new"))],100)
    chart(out,"06-generation","Генерация и отказ в повторном пилоте","Открытый RAG • Старый замороженный индекс • Числитель и знаменатель в подписи",
          [f"{label} ({cur[k]['numerator']}/{cur[k]['denominator']})" for label,k in
           (("Ответы","correctness"),("Опора на контекст","faithfulness"),("Отказ/уточнение","correct_non_answer_handling"),
            ("Без тех. сбоя","technical_success_rate"))],"%",
          [("После обновления",[100*cur[k]["value"] for k in ("correctness","faithfulness","correct_non_answer_handling","technical_success_rate")])],100)
    chart(out,"07-errors","Оставшиеся ошибки в повторном пилоте","Не более одного итога на сценарий • Причины могут сочетаться",
          ["Ответ неполон","Ложный отказ","Технический сбой","Галлюцинация"],"из 28",
          [("Наблюдения",[cur["partly_correct_answers"]["numerator"],cur["false_refusals"]["numerator"],
                        cur["technical_failure_rate"]["numerator"],cur["hallucinations"]["numerator"]])],5)
    chart(out,"08-latency","Время ответа трёх моделей","Сравнение v3 • 7 подтверждённых генераций на модель • CPU облака",
          tags,"с",[(label,[r[k]/1000 for r in models]) for label,k in (("Медиана","median_ms"),("p95","p95_ms"))])
    perf=DEF/"performance"/"cloud-3model"
    if all((perf/k/"summary.json").exists() for k in ("01","02","03")):
        mem=[j(perf/k/"summary.json")["ram_bytes"] for k in ("01","02","03")]
        chart(out,"09-memory","Память при одинаковой нагрузке","Суммарный PSS API, Ollama, runner и наблюдателя • Только Linux-облако",
              tags,"GiB",[(label,[r[ph][stat]/2**30 for r in mem]) for label,ph,stat in
                           (("Пик нагрузки","workload","max"),("Загруженный простой","idle_loaded","median"))])
    econ=DEF/"economics"/"approved-open-scenarios.csv"
    econ=econ if econ.exists() else DEF/"economics"/"scenarios.csv"
    with econ.open(encoding="utf-8") as f:
        rows=list(DictReader(f))
    anchor=float(rows[0]["warm_service_s"])
    chart(out,"10-economics","Прогнозная цена одной попытки",
          f"Рубли на запрос • Сценарий при среднем {anchor:.2f} с, не фактический бюджет".replace(".",","),
          ["100 запросов/сутки","500 запросов/сутки","1000 запросов/сутки"],"₽",
          [(label,[float(r["local_rub_attempt"]) for r in rows if r["scenario"]==scope])
           for label,scope in (("Базовый","base"),("Консервативный","conservative"),("Оптимистичный","optimistic"))])

    freeze=DEF/"frozen-independent-7ba72785"/"aggregate.json"
    if freeze.exists():
        a=j(DEF/"approved-open-7ba72785-2026-12-19"/"score-overall.json")["overall"]
        closed=j(freeze)
        b=closed["overall"]
        scope="Один утверждённый снимок • Разные выборки и состав вопросов"
        search=[("Recall@5","recall_at_5"),("MRR@5","mrr_at_5"),
                ("HitRate@5","hit_rate_at_5"),("Context Recall","context_recall")]
        qa=[("Правильные ответы","correctness"),("Опора на контекст","faithfulness"),
            ("Отказ и уточнение","correct_non_answer_handling"),("Успешные сценарии","scenario_success")]
        for n,title,items in (("11-final-search","Поиск в открытой и закрытой выборках",search),
                              ("12-final-quality","Качество RAG на утверждённой версии",qa)):
            chart(out,n,title,scope,[label for label,_ in items],"%",[
              (f"Открытый dev (n={a['cases']})", [100*a[k]["value"] for _,k in items]),
              (f"Закрытый тест (n={b['cases']})", [100*b[k]["value"] for _,k in items])],100)
        rc=closed["failed_case_primary_diagnoses"]
        err=[("Технический сбой","technical"),("Поиск","retrieval_missing_annotated"),
             ("Передача контекста","context_missing_annotated"),("Генерация и критерии","generation_or_rubric_with_full_context"),
             ("Отказ / уточнение","nonanswer_action_or_unsupported_claim")]
        chart(out,"13-final-errors","Где возникли незачтённые случаи","Закрытый набор • Один первичный диагноз на неуспешный кейс",
              [label for label,_ in err],"кейсов",[("Наблюдения",[rc.get(k,0) for _,k in err])])
        names=["Открытый dev","Закрытый набор"]
        ap=j(DEF/"approved-open-7ba72785-2026-12-19"/"summary.json")["group_ms"]["model_warm"]
        bp=closed["performance"]["group_ms"]["model_warm"]
        chart(out,"14-final-cpu","Тёплый отклик реального RAG","Только подтверждённые успешные генерации • Linux-облако",
              names,"с",[("Медиана",[v["median"]/1000 for v in (ap,bp)]),
                          ("p95",[v["p95_nearest_rank"]/1000 for v in (ap,bp)])])

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    build(p.parse_args().out)
