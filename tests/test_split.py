import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("split", ROOT / "scripts" / "split.py")
sp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sp)


def test_split_disjoint_stratified_deterministic(tmp_path):
    df = pd.DataFrame({"SK_ID_CURR": range(1000), "TARGET": [1 if i % 10 == 0 else 0 for i in range(1000)]})
    a, b = sp.split(df), sp.split(df)
    assert [len(a[k]) for k in ("train", "valid", "test")] == [600, 200, 200]
    ids = [set(a[k]["SK_ID_CURR"]) for k in a]
    assert len(set.union(*ids)) == 1000 and not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert all(a[k]["TARGET"].mean() == 0.1 for k in a)
    assert all(a[k]["SK_ID_CURR"].tolist() == b[k]["SK_ID_CURR"].tolist() for k in a)


def test_committed_splits_if_present():
    d = ROOT / "data" / "splits"
    if not (d / "train.csv").exists():
        return
    s = [set(pd.read_csv(d / f"{k}.csv")["SK_ID_CURR"]) for k in ("train", "valid", "test")]
    assert not (s[0] & s[1] or s[0] & s[2] or s[1] & s[2])
