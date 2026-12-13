"""Score the whole update. A true negative on a single field cannot rescue a wrong scope."""

from __future__ import annotations

from collections import Counter

from lastcall.task import Case


def summary(rows: list[dict], field: str = "pred") -> dict:
    c = Counter(n=len(rows))
    for row in rows:
        keys = row["keys"]
        if not keys or len(set(keys)) != len(keys):
            raise ValueError("Duplicate field")
        y = set(row["gold"])
        if not y.issubset(keys):
            raise ValueError("Bad label")
        preds = row[field]
        if len(preds) != len(keys) or any(s not in ("Yes", "No", "") for s in preds):
            raise ValueError("Invalid answers")
        pred = {k for k, v in zip(keys, preds, strict=True) if v == "Yes"}
        missing = preds.count("")
        c["exact"] += not missing and y == pred
        c["extra"] += bool(pred - y)
        c["omitted"] += bool(y - pred)
        c["invalid"] += bool(missing)
        c["fields"] += len(keys)
        c["tp"] += len(y & pred)
        c["fp"] += len(pred - y)
        c["fn"] += len(y - pred)
        c["changed"] += len(y)
        c["keep_all"] += not pred and not missing
        c["invalid_fields"] += missing
        c["single_extra"] += not missing and pred >= y and len(pred - y) == 1
        c["single_miss"] += not missing and y >= pred and len(y - pred) == 1
        c["extra_opportunities"] += len(keys) - len(y)
        c["miss_opportunities"] += len(y)
    return dict(c)


def breakdown(rows: list[dict], field: str = "pred") -> dict[str, dict]:
    slices = {
        "all": rows,
        "edit": [r for r in rows if r["gold"]],
        "keep": [r for r in rows if not r["gold"]],
        "one": [r for r in rows if len(r["gold"]) == 1],
        "several": [r for r in rows if len(r["gold"]) > 1],
        "fresh": [r for r in rows if r["gold"] and r["fresh"]],
        "familiar": [r for r in rows if r["gold"] and not r["fresh"]],
        "fresh_keep": [r for r in rows if not r["gold"] and r["fresh"]],
        "unseen_field": [r for r in rows if r["novel"]],
    }
    return {k: summary(v, field) for k, v in slices.items()}


def pack(cases: list[Case], answers: list[dict], training_services: set[str], training_keys: set[str]) -> list[dict]:
    index = 0
    result = []
    for c in cases:
        chunk = answers[index : index + len(c.fields)]
        index += len(c.fields)
        result.append(
            {
                "id": c.uid,
                "group": c.group,
                "service": c.service,
                "fresh": c.service not in training_services,
                "novel": bool(set(c.changed) - training_keys),
                "keys": list(c.keys),
                "gold": list(c.changed),
                "pred": [r["label"] for r in chunk],
                "greedy": [r.get("natural", "") for r in chunk],
                "yes": [r["pr"][0] for r in chunk],
            }
        )
    if index != len(answers):
        raise ValueError("Wrong field count")
    return result


def concise(counts: dict[str, dict]) -> str:
    return " ".join(f"{k}={v['exact']}/{v['n']}" for k, v in counts.items() if v["n"])
