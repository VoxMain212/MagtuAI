"""Параметрический сценарный расчёт. Все цены и часы, кроме времени API, условны."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

LOADS = (100, 500, 1000)
BASE = dict(days=30, hours=8, utilization=.70, build_h=86, wage=600, hardware=0,
            life_m=36, setup=0, software_m=0, ops_h=2, support_h=6, kb_h=8,
            idle_w=35, active_w=100, tariff=7, api_fixed_m=0, api_request=.70,
            manual_student_min=6, assisted_success_min=2, assisted_failure_extra_min=2,
            success_share=.75, query_to_employee_share=.20, deflection_share=.65,
            staff_min=5, student_hour_value=0)
CASES = {
    "base": {},
    "conservative": dict(hours=6, utilization=.55, build_h=130, wage=800, hardware=48000,
                         ops_h=4, support_h=12, kb_h=16, idle_w=55, active_w=150, tariff=10,
                         api_request=.25, success_share=.55, manual_student_min=5,
                         assisted_success_min=3, assisted_failure_extra_min=3, deflection_share=.40),
    "optimistic": dict(hours=10, utilization=.80, build_h=60, wage=450, ops_h=1, support_h=4,
                       kb_h=5, idle_w=25, active_w=75, tariff=5, api_request=1.5,
                       success_share=.90, manual_student_min=8, assisted_success_min=2,
                       assisted_failure_extra_min=1, deflection_share=.85),
}

def validate(p):
    for k, v in p.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
            raise ValueError(f"{k}: must be finite non-negative number")
    for k in ("utilization", "success_share", "query_to_employee_share", "deflection_share"):
        if p[k] > 1:
            raise ValueError(f"{k}: expected fraction from 0 to 1")
    if min(p["days"], p["hours"], p["life_m"], p["utilization"]) <= 0 or p["hours"] > 24 or p["days"] > 31:
        raise ValueError("invalid operating hours, days, utilization or asset lifetime")
    if p["active_w"] < p["idle_w"]:
        raise ValueError("active_w < idle_w")

def observed_warm(path):
    d = json.loads(path.read_text(encoding="utf-8"))
    if "group_ms" in d:
        selected = d["group_ms"].get("model_warm") or {}
        first = (d.get("first_model") or {}).get("case_id")
        warm = [r["client_ms"] for r in d["requests"] if r["group"] == "model_confirmed" and r["case_id"] != first]
        if not warm or selected.get("n") != len(warm) or not math.isclose(mean(warm), selected["mean"]):
            raise ValueError("warm model timings do not match available request rows")
        return mean(warm)/1000, len(warm)
    first = d["first_model_request"]["case_id"]
    a = [r["client_ms"] / 1000 for r in d["case_timings"]
         if r["bucket"] == "model_response" and r["case_id"] != first]
    if not a or any(not math.isfinite(x) or x <= 0 for x in a):
        raise ValueError("missing or invalid confirmed warm model times")
    if len(a) != d["client_ms"]["warm_model_response"]["n"]:
        raise ValueError("warm count does not match archived performance summary")
    return mean(a), len(a)

def model(p, sec, daily):
    validate(p)
    cap = math.floor(p["hours"] * p["utilization"] * 3600 / sec)
    n = min(cap, daily) * p["days"]
    requested = daily * p["days"]
    active_h = n * sec / 3600
    idle_h = p["hours"] * p["days"] - active_h
    kwh = (p["active_w"] * active_h + p["idle_w"] * idle_h) / 1000
    electricity = kwh * p["tariff"]
    dev = p["build_h"] * p["wage"] + p["setup"]
    start = dev + p["hardware"]
    ops = p["ops_h"] + p["support_h"] + p["kb_h"]
    service = ops * p["wage"] + p["software_m"]
    local = service + p["hardware"] / p["life_m"] + electricity
    remote = service + p["api_fixed_m"] + p["api_request"] * n
    baseline_staff = requested * p["query_to_employee_share"] * p["staff_min"] / 60
    avoided = n * p["query_to_employee_share"] * p["staff_min"] * p["deflection_share"] / 60
    student = n * (p["success_share"] * (p["manual_student_min"] - p["assisted_success_min"]) -
                   (1 - p["success_share"]) * p["assisted_failure_extra_min"]) / 60
    gross_value = avoided * p["wage"] + student * p["student_hour_value"]
    operating = local - p["hardware"] / p["life_m"]
    cash_value_proxy = gross_value - operating
    return dict(daily_demand=daily, daily_capacity=cap, monthly_attempted=n,
                monthly_overflow=requested-n, dev_rub=dev, startup_rub=start,
                ops_h_m=ops, electricity_kwh_m=kwh, electricity_rub_m=electricity,
                software_rub_m=p["software_m"], local_rub_m=local, api_rub_m=remote,
                local_rub_attempt=local/n if n else None,
                local_rub_accepted=local/(n*p["success_share"]) if n*p["success_share"] else None,
                api_equal_rub_attempt=(local - service - p["api_fixed_m"])/n if n else None,
                staff_manual_hours_m=baseline_staff, staff_avoided_hours_m=avoided,
                staff_after_hours_m=baseline_staff-avoided+ops, staff_net_hours_m=avoided-ops,
                student_net_hours_m=student, gross_value_proxy_rub_m=gross_value,
                local_net_value_proxy_rub_m=gross_value-local,
                first_year_rub=start+12*operating,
                break_even_months_proxy=start/cash_value_proxy if cash_value_proxy>0 else None)

def shown(v):
    return "—" if v is None else str(v) if type(v) is int else f"{v:.2f}"

def calculate(performance, params, prefix):
    sec, count = observed_warm(performance)
    custom = json.loads(params.read_text(encoding="utf-8")) if params else {}
    if set(custom) - set(CASES):
        raise ValueError("unknown scenario")
    settings, rows = {}, []
    for name in CASES:
        if set(custom.get(name, {})) - set(BASE):
            raise ValueError("unknown parameter")
        p = BASE | CASES[name] | custom.get(name, {})
        settings[name] = p
        for load in LOADS:
            rows.append(dict(scenario=name, warm_service_s=sec, warm_n=count) | model(p, sec, load))
    report = ["# Экономическая модель: сценарии, не фактическая экономия", "",
              f"Факт: среднее клиентское время тёплого модельного запроса {sec:.6f} с, n={count}.",
              ("Источник: переданная запись облачного RAG, не VK и не ПК защиты." if "group_ms" in json.loads(performance.read_text(encoding="utf-8")) else
               "Источник: архивный облачный RAG performance.json, не VK и не ПК защиты."),
              "Прочие входы — допущения. Нагрузка прогнозная, не телеметрия. Выгода времени не равна сокращению расходов.", "",
              "|Сценарий|Запросов/день|Ёмкость/день|Обработано/мес.|Не помещается/мес.|Локально, ₽/мес.|API*, ₽/мес.|₽/попытка|Сотрудники, чистые ч/мес.|Студенты, ч/мес.|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    keys = ("scenario","daily_demand","daily_capacity","monthly_attempted","monthly_overflow",
            "local_rub_m","api_rub_m","local_rub_attempt","staff_net_hours_m","student_net_hours_m")
    for row in rows:
        report.append("|"+"|".join(row[k] if k=="scenario" else shown(row[k]) for k in keys)+"|")
    report += ["", "* API: условный тариф при равном обработанном объёме. SLA и сопоставимость ответов не подтверждены.",
               "", "|Параметр|Базовый|Консервативный|Оптимистичный|", "|---|---:|---:|---:|"]
    report += ["|"+k+"|"+"|".join(shown(settings[name][k]) for name in CASES)+"|" for k in BASE]
    md = "\n".join(report) + "\n"
    if prefix is None:
        print(md, end="")
        return
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with prefix.with_suffix(".csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with prefix.with_suffix(".md").open("x", encoding="utf-8") as stream:
        stream.write(md)

def self_test():
    r = model(BASE, 12.614125, 1000)
    assert r["daily_capacity"] == 1598 and r["monthly_attempted"] == 30000
    r = model(BASE | {"hours":1}, 60, 100)
    assert r["daily_capacity"] == 42 and r["monthly_overflow"] == 1740
    assert math.isclose(r["local_rub_m"]/r["monthly_attempted"], r["local_rub_attempt"])
    assert model(BASE | {"success_share":0}, 10, 100)["local_rub_accepted"] is None
    try:
        model(BASE | {"utilization":1.1}, 10, 100)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid utilization accepted")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--performance", type=Path)
    p.add_argument("--params", type=Path, help="JSON overrides keyed by scenario")
    p.add_argument("--output", type=Path, help="new output file stem; writes .csv and .md")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
        print("economics self-test OK")
    elif args.performance is None:
        p.error("--performance or --self-test required")
    else:
        try:
            calculate(args.performance, args.params, args.output)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            p.exit(2, f"economics: {exc}\n")
