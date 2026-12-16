"""C3: chia 60/20/20 stratified theo TARGET, seed 42 -> data/splits/{train,valid,test}.csv (chỉ SK_ID_CURR)."""
import os
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def split(df):
    train, rest = train_test_split(df, test_size=0.4, stratify=df["TARGET"], random_state=SEED)
    valid, test = train_test_split(rest, test_size=0.5, stratify=rest["TARGET"], random_state=SEED)
    return {"train": train, "valid": valid, "test": test}


def main(data, out):
    df = pd.read_csv(Path(data) / "application_train.csv", usecols=["SK_ID_CURR", "TARGET"])
    out.mkdir(parents=True, exist_ok=True)
    for name, part in split(df).items():
        part[["SK_ID_CURR"]].sort_values("SK_ID_CURR").to_csv(out / f"{name}.csv", index=False)
        print(name, len(part), round(part["TARGET"].mean(), 5))


if __name__ == "__main__":
    data = os.environ.get("HC_DATA")
    if not data:
        sys.exit("Đặt HC_DATA tới thư mục chứa application_train.csv")
    main(data, ROOT / "data" / "splits")
