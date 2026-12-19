"""Audit the public U4 candidates and rehearse a family-grouped split."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import unicodedata

ROOT = Path(__file__).resolve().parent
EXPECTED = {
    "direct": 30, "rephrased": 20, "multi_evidence": 20, "kb_gap": 15,
    "gap_reserve": 3, "out_of_scope": 8, "ambiguous": 4,
}


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key: {key}")
        result[key] = value
    return result


def group_split(groups, target, seed):
    """Choose nearest achievable row count, never split a family."""
    ordered = sorted(groups, key=lambda group: (
        sha256(f"{seed}:{group}".encode("utf-8")).hexdigest(), group
    ))
    achievable = {0: ()}
    for group in ordered:
        for size, chosen in list(achievable.items()):
            achievable.setdefault(size + len(groups[group]), chosen + (group,))
    count = min(achievable, key=lambda size: (abs(size - target), size))
    return frozenset(achievable[count])


def audit(rows, overrides, seed):
    ids, questions = set(), set()
    topics = defaultdict(Counter)
    groups = defaultdict(list)
    by_family = defaultdict(Counter)
    totals = Counter()
    for row in rows:
        case, question = row["draft_id"], row["question"]
        family, kind, topic = row["family"], row["proposal"], row["topic"]
        normalized = " ".join(unicodedata.normalize("NFKC", question).casefold().split())
        if not case or case in ids or not normalized or normalized in questions:
            raise ValueError(f"duplicate or empty ID/question: {case}")
        if not family or not row["verify"].strip() or kind not in EXPECTED:
            raise ValueError(f"missing family/verification plan or unknown category: {case}")
        if (topic is None) != (kind == "out_of_scope"):
            raise ValueError(f"wrong topic: {case}")
        ids.add(case)
        questions.add(normalized)
        totals[kind] += 1
        topics[topic or "_out_of_scope"][kind] += 1
        by_family[family][kind] += 1
        groups[overrides.get(family, family)].append(row)
    if set(overrides) - set(by_family) or set(overrides.values()) - set(by_family):
        raise ValueError("override references an unknown family")
    if set(overrides) & set(overrides.values()):
        raise ValueError("use a single canonical override destination per cluster")
    if totals != EXPECTED:
        raise ValueError(f"wrong category quota: {dict(totals)}")
    if len(topics) != 11 or any(
        {kind: counts[kind] for kind in ("direct", "rephrased", "multi_evidence")}
        != {"direct": 3, "rephrased": 2, "multi_evidence": 2}
        for topic, counts in topics.items() if topic != "_out_of_scope"
    ):
        raise ValueError("wrong per-topic answer quota")
    if any(c["rephrased"] and (c["direct"] != 1 or c["rephrased"] != 2)
           for c in by_family.values()):
        raise ValueError("every rephrase pair must share its family with one direct anchor")
    dev = group_split(groups, 30, seed)
    assignments = {}
    balance = {"public_dev_rehearsal": Counter(), "public_holdout_rehearsal": Counter()}
    for group, members in groups.items():
        split = "public_dev_rehearsal" if group in dev else "public_holdout_rehearsal"
        for row in members:
            assignments[row["draft_id"]] = {"group": group, "partition": split}
            balance[split][row["proposal"]] += 1
    return {
        "dataset_status": "public_drafts_only_not_a_sealed_holdout",
        "seed": seed,
        "categories": totals,
        "topics": topics,
        "draft_families": len(by_family),
        "audited_groups": len(groups),
        "partition_counts": {split: sum(counts.values()) for split, counts in balance.items()},
        "partition_categories": balance,
        "assignments": assignments,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", default="u4-public-rehearsal-v1-815")
    args = parser.parse_args()
    rows = [json.loads(line, object_pairs_hook=unique)
            for line in (ROOT / "draft-candidates.jsonl").read_text(encoding="utf-8").splitlines()]
    overrides = json.loads((ROOT / "draft-family-overrides.json").read_text(encoding="utf-8"),
                           object_pairs_hook=unique)
    print(json.dumps(audit(rows, overrides, args.seed), ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
