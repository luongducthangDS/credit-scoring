import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("get_data", ROOT / "scripts" / "get_data.py")
gd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gd)


def make_fixture(d):
    (d / "application_train.csv").write_text("SK_ID_CURR,TARGET,X\n1,0,5\n2,1,\n3,0,\n4,0,\n")
    for t in gd.TABLES[1:]:
        (d / f"{t}.csv").write_text("SK_ID_CURR,V\n1,\n2,3\n")


def test_missing_and_profile(tmp_path):
    assert gd.missing(tmp_path) == gd.TABLES
    make_fixture(tmp_path)
    assert gd.missing(tmp_path) == []
    p = gd.profile(tmp_path, n_top=2)
    assert p["rows"]["application_train"] == 4 and p["rows"]["bureau"] == 2
    assert p["target_rate"] == 0.25
    top = p["top_missing"]
    assert (top[0]["table"], top[0]["column"], top[0]["missing_rate"]) == ("application_train", "X", 0.75)
    assert len(top) == 2


def test_main_fails_without_data_and_mirror(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HC_DATA", str(tmp_path))
    monkeypatch.setattr(gd, "download", lambda d, n: (_ for _ in ()).throw(OSError("offline")))
    assert gd.main() == 1
    assert "kaggle" in capsys.readouterr().err
