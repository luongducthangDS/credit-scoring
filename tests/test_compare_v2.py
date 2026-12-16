import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_v2  # noqa: E402
from scorecard import feature_paths, load  # noqa: E402


def test_compare_gain_flag(tmp_path, monkeypatch):
    m = lambda g: {"auc": 0.7, "gini": g, "ks": 0.3}
    w = lambda n, o: (tmp_path / n).write_text(json.dumps(o))
    w("scorecard_valid.json", {"valid": m(0.50)}); w("scorecard_v2_valid.json", {"valid": m(0.502)})
    w("lgbm_valid.json", {"best": {"valid": m(0.53)}}); w("lgbm_v2_valid.json", {"best": {"valid": m(0.54)}})
    monkeypatch.setattr(compare_v2, "R", tmp_path)
    r = compare_v2.compare()
    assert r["scorecard"]["gini_gain"] == 0.002 and not r["scorecard"]["material"]
    assert r["lgbm"]["gini_gain"] == 0.01 and r["lgbm"]["material"]


def test_feature_paths_and_multi_load(tmp_path):
    assert [p.name for p in feature_paths(tmp_path / "d", "v1")] == ["features.parquet"]
    assert [p.name for p in feature_paths(tmp_path / "d", "v2")] == ["features.parquet", "features_v2.parquet"]
    d = tmp_path / "d"; d.mkdir()
    pd.DataFrame({"SK_ID_CURR": [1, 2], "TARGET": [0, 1], "a": [1, 2]}).to_csv(d / "application_train.csv", index=False)
    pd.DataFrame({"SK_ID_CURR": [1, 2], "f1": [5, 6]}).to_parquet(tmp_path / "f1.parquet")
    pd.DataFrame({"SK_ID_CURR": [1, 2], "f2": [7, 8]}).to_parquet(tmp_path / "f2.parquet")
    s = tmp_path / "s"; s.mkdir()
    pd.DataFrame({"SK_ID_CURR": [1]}).to_csv(s / "train.csv", index=False)
    pd.DataFrame({"SK_ID_CURR": [2]}).to_csv(s / "valid.csv", index=False)
    r = load(d, [tmp_path / "f1.parquet", tmp_path / "f2.parquet"], s)
    assert {"f1", "f2"} <= set(r["train"].columns) and len(r["valid"]) == 1
