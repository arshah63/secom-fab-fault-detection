"""Load the UCI SECOM dataset and put it in time order.

Files (from https://archive.ics.uci.edu/dataset/179/secom):
  secom.data         1567 rows x 590 sensor columns, space-separated, "NaN" for missing
  secom_labels.data  1567 rows: label (-1 = pass, 1 = fail) and a quoted timestamp
"""
from pathlib import Path

import pandas as pd


def load_secom(data_dir="data"):
    data_dir = Path(data_dir)
    X = pd.read_csv(data_dir / "secom.data", sep=r"\s+", header=None, na_values="NaN")
    X.columns = [f"s{i:03d}" for i in range(X.shape[1])]

    # Each line looks like:  -1 "19/07/2008 11:55:00"   (timestamp is day-first, in quotes)
    rows = []
    for line in (data_dir / "secom_labels.data").read_text().splitlines():
        if line.strip():
            label, stamp = line.strip().split(maxsplit=1)
            rows.append((int(label), stamp.strip().strip('"')))
    labels = pd.DataFrame(rows, columns=["label", "stamp"])
    timestamp = pd.to_datetime(labels["stamp"], format="%d/%m/%Y %H:%M:%S")

    y = (labels["label"] == 1).astype(int)  # 1 = fail, 0 = pass

    # Sort everything by production time so the train/test split mimics real deployment.
    order = timestamp.sort_values(kind="stable").index
    return (
        X.loc[order].reset_index(drop=True),
        y.loc[order].reset_index(drop=True),
        timestamp.loc[order].reset_index(drop=True),
    )


def time_split(X, y, t, test_frac=0.3):
    """Train on the earliest runs, test on the latest ones (no shuffling)."""
    cut = int(len(X) * (1 - test_frac))
    return X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:], t.iloc[:cut], t.iloc[cut:]
