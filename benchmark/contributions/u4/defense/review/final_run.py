"""Run a single partition only after a separately authenticated owner approval and freeze."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path

from freeze_guard import validate

def load(path):
    spec = spec_from_file_location("measure", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def main():
    p = ArgumentParser(description=__doc__)
    for key in ("manifest","dev","holdout","sources","chunks","core-checkout","index","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--public", type=Path, action="append", required=True)
    p.add_argument("--run-split", choices=("dev","holdout"), required=True)
    p.add_argument("--checked-u1-reference", required=True, help="exact independently verified owner permalink")
    p.add_argument("--machine", choices=("cloud","defense","other"), required=True)
    p.add_argument("--ollama", default="ollama")
    p.add_argument("--models-dir", type=Path)
    p.add_argument("--ollama-lib", type=Path)
    p.add_argument("--ports", type=int, nargs=3, default=(18550,18551,18552))
    a = p.parse_args()
    for k in ("manifest","dev","holdout","sources","chunks","core_checkout","index","output"):
        setattr(a,k,getattr(a,k).resolve())
    if not a.index.is_file():
        p.error("Build the approved local index first")
    if len(set(a.ports)) != 3 or not all(1024 <= n <= 65535 for n in a.ports):
        p.error("Use three distinct nonprivileged local ports")
    own = Path(__file__).resolve().parents[5]
    if any(a.output.is_relative_to(r) for r in (own,a.core_checkout)):
        p.error("Keep result and logs outside all checkouts")
    validate(a)
    m = json.loads(a.manifest.read_text(encoding="utf-8"))
    if m["u1_confirmation"]["reference"] != a.checked_u1_reference:
        p.error("Independently verified owner reference must exactly match the freeze")
    measure = load(Path(__file__).resolve().parents[1] / "performance" / "measure.py")
    a.expected_freeze = m
    a.knowledge_digest = m["knowledge_digest"]
    a.as_of = m["as_of"]
    a.commit = m["project_commit"]
    a.suite = getattr(a,a.run_split)
    a.interval = .25
    a.server_timeout = m["runtime"]["server_timeout_seconds"]
    a.client_timeout = m["runtime"]["client_timeout_seconds"]
    if Path(a.ollama).is_file():
        a.ollama = str(Path(a.ollama).resolve())
    if a.models_dir:
        a.models_dir = a.models_dir.resolve()
    if a.ollama_lib:
        a.ollama_lib = a.ollama_lib.resolve()
    a.output.mkdir(parents=True,exist_ok=False)
    measure.dump(a.output/"freeze-receipt.json", {
        "guard":"passed", "split":a.run_split, "u1_reference":a.checked_u1_reference,
        "started_at":datetime.now(timezone.utc).isoformat(),
        **{k:m[k] for k in ("project_commit","corpus_commit","knowledge_digest","sha256","runtime","options")},
    })
    folder = a.output / "measurement"
    folder.mkdir()
    os.environ["PYTHONPATH"] = str(a.core_checkout/"src")
    os.chdir(a.core_checkout)
    measure.execute(a,m["model_tag"],folder,measure.hardware())

if __name__ == "__main__":
    main()
