from pathlib import Path


def test_docs_exist():  # ponytail: giữ verify xanh tới khi có code thật; xoá khi C2 có test riêng
    root = Path(__file__).resolve().parents[1]
    assert (root / "docs" / "PRD.md").exists() and (root / "docs" / "TASKS.md").exists()
