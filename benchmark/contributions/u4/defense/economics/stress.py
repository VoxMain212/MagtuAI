"""One-way capacity sensitivity, same costs as the base case."""
import argparse
import csv
from pathlib import Path
from model import BASE, LOADS, model

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--out",type=Path,required=True)
a=p.parse_args()
rows=[dict(stress_service_seconds=s,required_seconds=BASE["hours"]*BASE["utilization"]*3600/d) | model(BASE,s,d)
      for s in (60,80) for d in LOADS]
with a.out.open("x",encoding="utf-8",newline="") as out:
    w=csv.DictWriter(out,fieldnames=rows[0].keys(),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
