"""Chấm điểm từ bảng điểm đã commit (reports/scorecard_table_v2.csv): cộng điểm theo bin, không cần pandas/model."""
import csv
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PDO, BASE_SCORE, BASE_ODDS = 20, 600, 50  # khớp scripts/scorecard.py
MISSING = "MISSING"
BIN = re.compile(r"^\((-inf|[-\d.e+]+), (\+inf|[-\d.e+]+)\]$")


def load_card(path=None):
    """feature -> {kind, bins:[(lo,hi,points,label)] | {nhãn: points}, max, avg}"""
    path = path or ROOT / "reports" / "scorecard_table_v2.csv"
    card = {}
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            c = card.setdefault(r["feature"], {"rows": []})
            c["rows"].append((r["bin"], int(r["n"]), float(r["points"])))
    for c in card.values():
        c["kind"] = "num" if any(BIN.match(b) for b, _, _ in c["rows"]) else "cat"
        c["max"] = max(p for _, _, p in c["rows"])
        c["avg"] = sum(n * p for _, n, p in c["rows"]) / sum(n for _, n, _ in c["rows"])  # bin lạ -> điểm trung bình
        if c["kind"] == "num":
            c["bins"] = []
            for b, _, p in c["rows"]:
                m = BIN.match(b)
                if m:
                    lo = -math.inf if m[1] == "-inf" else float(m[1])
                    hi = math.inf if m[2] == "+inf" else float(m[2])
                    c["bins"].append((lo, hi, p, b))
        c["pts"] = {b: p for b, _, p in c["rows"]}
    return card


def _num(v):
    if v is None or (isinstance(v, str) and v.strip() == ""):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"không phải số: {v!r}")
    if math.isnan(x):
        return None
    return x


def bin_of(c, v):
    """Trả (nhãn bin, điểm). Rỗng -> bin MISSING nếu có, không thì điểm trung bình."""
    if c["kind"] == "num":
        x = _num(v)
        if x is None:
            return (MISSING, c["pts"][MISSING]) if MISSING in c["pts"] else (MISSING, c["avg"])
        for lo, hi, p, b in c["bins"]:  # bin (lo, hi]: khớp np.searchsorted(side="left")
            if lo < x <= hi:
                return b, p
        return MISSING, c["avg"]
    s = None if v is None or str(v).strip() == "" else str(v).strip()
    if s is None:
        s = MISSING
    if s in c["pts"]:
        return s, c["pts"][s]
    if "OTHER" in c["pts"]:
        return "OTHER", c["pts"]["OTHER"]
    return MISSING, c["pts"].get(MISSING, c["avg"])


def pd_from_score(score):
    odds_good = BASE_ODDS * 2 ** ((score - BASE_SCORE) / PDO)
    return 1 / (1 + odds_good)


def score_row(card, row, top=4):
    total, parts = 0.0, []
    for f, c in card.items():
        label, p = bin_of(c, row.get(f))
        total += p
        parts.append({"feature": f, "value": row.get(f), "bin": label, "points": round(p, 2), "lost": round(c["max"] - p, 2)})
    parts.sort(key=lambda x: -x["lost"])
    return {"score": round(total, 1), "pd": pd_from_score(total), "reasons": [p for p in parts[:top] if p["lost"] > 0]}


def decide(score, cutoffs, approval):
    cut = cutoffs[str(approval)]
    return {"approval": approval, "cutoff": cut, "decision": "DUYET" if score >= cut else "TU_CHOI"}


def load_cutoffs(path=None):
    d = json.loads((path or ROOT / "reports" / "cutoff_v2.json").read_text(encoding="utf-8"))
    return {str(r["target_approval"]): r["cutoff_score"] for r in d["scorecard"]}, d
