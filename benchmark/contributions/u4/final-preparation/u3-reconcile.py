"""Compare separately kept U4 and U3 reviews after receiving independent judgments."""
import argparse
import json
from pathlib import Path
from magtuai.evaluation._io import contracts


def load(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def key(rows):
    out = {(r["run_id"], r["case_id"]): r for r in rows}
    if len(out) != len(rows):
        raise ValueError("duplicate (run_id, case_id)")
    return out


def compare(packet_path, u4_path, u3_path):
    manifest, *cases = load(packet_path)
    packet = key(cases)
    u4, u3 = (key(load(path)) for path in (u4_path, u3_path))
    if len(u3) < 20 or not set(u3) <= set(packet) <= set(u4):
        raise ValueError("need >=20 paired packet cases")
    names = ("correctness", "handling_correct", "factual_claims", "supported_claims", "has_hallucination")
    result = {k: {"agree": 0, "eligible": 0} for k in names}
    disputes = []
    schema = contracts().validator("Review")
    for ident in sorted(u3):
        a, b = u4[ident], u3[ident]
        if a["reviewer"] == b["reviewer"]:
            raise ValueError("distinct reviewers required")
        for r in (a, b):
            schema.validate(r)
            if (r["correctness"] is None) != (packet[ident]["expected_status"] != "answered"):
                raise ValueError("wrong correctness applicability")
            f, s = r["factual_claims"], r["supported_claims"]
            if not 0 <= s <= f or r["has_hallucination"] != (s < f):
                raise ValueError("inconsistent claims")
        diffs = {}
        for k in names:
            if a[k] is None or b[k] is None:
                continue
            result[k]["eligible"] += 1
            if a[k] == b[k]:
                result[k]["agree"] += 1
            else:
                diffs[k] = {"u4": a[k], "u3": b[k]}
        if diffs:
            disputes.append(dict(case_id=ident[1], diffs=diffs, notes_u4=a["notes"], notes_u3=b["notes"],
                                 resolution="open"))
    return dict(run_id=manifest["run_id"], paired=len(u3), missing=sorted(i[1] for i in set(packet)-set(u3)),
                agreement=result, disagreements=disputes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for spec in ("packet", "u4", "u3"):
        parser.add_argument(spec, type=Path)
    a = parser.parse_args()
    print(json.dumps(compare(a.packet, a.u4, a.u3), ensure_ascii=False, indent=2))
