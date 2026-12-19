"""Локальная валидация заморозки; не обращается к API, не подтверждает автора."""
import argparse
import hashlib
import json
import re
import subprocess
import unicodedata
from datetime import date
from pathlib import Path
from magtuai.evaluation._io import contracts, jsonl
from magtuai.knowledge.corpus import load_active

def norm(q):
    q = unicodedata.normalize("NFKC", q).casefold().replace("ё", "е")
    return " ".join(re.findall(r"[^\W_]+", q))

def check_splits(dev, holdout, public, v):
    if not dev or not holdout or len(dev)+len(holdout)<100:
        raise ValueError("need both partitions and at least 100 cases")
    ids, fam, seen = set(), {r["family_id"] for r in dev}, set()
    for name, rows in (("dev", dev), ("holdout", holdout)):
        for r in rows:
            if not v.is_valid(r):
                raise ValueError(f"{name}: invalid Case schema")
            c, f, q = r["case_id"], r["family_id"], norm(r["question"])
            if c in ids or not q or q in seen or r["split"] != name or r["is_synthetic"]:
                raise ValueError(f"{name}: duplicate case/question, split or synthetic flag")
            if name == "holdout" and f in fam:
                raise ValueError("dev/holdout family leak")
            ids.add(c)
            seen.add(q)
    prior = {norm(r["question"]) for r in [*dev,*public] if r.get("question")}
    pf = {r.get("family_id",r.get("family")) for r in public}-{None}
    tokens = {frozenset(t.split()) for t in prior if t}
    for r in holdout:
        q = norm(r["question"])
        t = set(q.split())
        if q in prior or r["family_id"] in pf:
            raise ValueError("public/private overlap")
        if len(t) >= 4 and any(len(t&old)/len(t|old) >= .8 for old in tokens):
            raise ValueError("potential public/holdout near-duplicate")

def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def validate(a):
    own = Path(git(Path.cwd(), "rev-parse","--show-toplevel").decode().strip()).resolve()
    core = a.core_checkout.resolve()
    if any(p.resolve().is_relative_to(root) for p in (a.manifest,a.holdout) for root in (own,core)):
        raise ValueError("store full manifest and private suite outside both checkouts")
    m = json.loads(a.manifest.read_text(encoding="utf-8"))
    for n, keys in ((40,("project_commit","corpus_commit","benchmark_commit")),
                    (64,("knowledge_digest","model_digest"))):
        if not all(re.fullmatch(r"[0-9a-f]{%d}"%n,m.get(k,"")) for k in keys):
            raise ValueError("missing full commit or digest")
    frozen_date = date.fromisoformat(m["as_of"])
    if frozen_date.isoformat() != m["as_of"]:
        raise ValueError("use ISO as_of")
    approval = m["u1_confirmation"]
    if (approval["author"] != "VoxMain212" or not approval["reference"].strip()
            or any(approval[k] != m[k] for k in ("project_commit","corpus_commit","knowledge_digest","as_of"))):
        raise ValueError("U1 confirmation must apply to the exact tuple")
    for k in ("semantic_leakage_audit","prompt_version","review_protocol","benchmark_version"):
        if not isinstance(m.get(k),str) or not m[k].strip():
            raise ValueError(f"missing {k}")
    if m["model_tag"] != "qwen3:4b-instruct-2507-q4_K_M":
        raise ValueError("use the project's pinned primary model")
    opts = m["options"]
    if (set(opts) != {"k","context_max_chars","num_ctx","num_predict","num_gpu","temperature"}
            or opts["k"] != 5 or opts["num_gpu"] != 0):
        raise ValueError("freeze actual CPU-only options with k=5")
    runtime = m["runtime"]
    if not all(runtime.get(k) for k in ("os","cpu","ram_gib","ollama_version","python_version","sqlite_version",
                                        "server_timeout_seconds","client_timeout_seconds","num_parallel")):
        raise ValueError("incomplete runtime")
    if runtime["client_timeout_seconds"] <= runtime["server_timeout_seconds"]:
        raise ValueError("client timeout must exceed server timeout")
    for location, key in ((core,"project_commit"),(own,"benchmark_commit")):
        if git(location,"rev-parse","HEAD").decode().strip() != m[key]:
            raise ValueError(f"checkout mismatch: {key}")
        if git(location,"status","--porcelain","--untracked-files=no").strip():
            raise ValueError(f"tracked checkout changes: {key}")
    files = {k:getattr(a,k) for k in ("dev","holdout","sources","chunks")}
    files.update({f"public_{i}":p for i,p in enumerate(a.public,1)})
    for key,p in files.items():
        if m["sha256"].get(key) != digest(p):
            raise ValueError(f"digest mismatch: {key}")
    for key in ("sources","chunks"):
        filename = f"{key}.jsonl"
        if files[key].name != filename or git(core,"show",f"{m['corpus_commit']}:knowledge/{filename}") != files[key].read_bytes():
            raise ValueError(f"corpus bytes differ from pinned commit: {key}")
    if a.sources.parent.resolve() != a.chunks.parent.resolve():
        raise ValueError("corpus files must share a directory")
    sources,chunks,actual = load_active(a.sources.parent,as_of=frozen_date)
    if actual != m["knowledge_digest"]:
        raise ValueError("active corpus digest does not match the approval")
    dev, holdout = (jsonl(getattr(a,k).read_bytes()) for k in ("dev","holdout"))
    public = [r for p in a.public for r in jsonl(p.read_bytes())]
    check_splits(dev,holdout,public,contracts().validator("Case"))
    sid = {s["source_id"] for s in sources}
    cid = {c["chunk_id"]:c["source_id"] for c in chunks}
    for row in dev+holdout:
        listed = set(row["expected_source_ids"])
        if not listed <= sid or any(cid.get(i) not in listed for i in row["relevant_chunk_ids"]):
            raise ValueError("scenario references inactive or mismatched evidence")
    return {"guard":"checks_passed","dev":len(dev),"holdout":len(holdout),
            "warning":"Operator must independently verify U1 and semantic audit; no API called."}

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","dev","holdout","sources","chunks","core-checkout"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--public",type=Path,action="append",required=True)
    try:
        print(json.dumps(validate(cli.parse_args()), ensure_ascii=False))
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as exc:
        cli.exit(2, f"freeze blocked: {exc}\n")
