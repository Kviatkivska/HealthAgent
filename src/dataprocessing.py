
import pandas as pd
import numpy as np
from pathlib import Path

"""Utilities for analysing and preparing the dataset used by the urgency model."""

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "HealthData.csv"


BASE_FEATURES = [
    "Sex",
    "Age",
    "Injury",
    "Chief_complain",
    "Mental",
    "Pain",
    "NRS_pain",
    "SBP",
    "DBP",
    "HR",
    "RR",
    "BT",
]

BASE_NUMERICAL_FEATURES = [
    "Age",
    "NRS_pain",
    "SBP",
    "DBP",
    "HR",
    "RR",
    "BT",
]


def create_target(ktas):
    if ktas in [1, 2, 3]:
        return 1
    if ktas in [4, 5]:
        return 0
    return np.nan


def prepare_data(include_saturation=True):
    """
    Loads and prepares the dataset.

    Saturation is included by default so that the train/test split is created
    only once. The training subset can then be compared with and without this
    feature without touching the independent test subset.
    """
    df = pd.read_csv(
        DATA_PATH,
        encoding="cp1251",
        sep=";",
    )

    df["target"] = df["KTAS_expert"].apply(create_target)

    selected_features = BASE_FEATURES.copy()
    numerical_features = BASE_NUMERICAL_FEATURES.copy()

    if include_saturation:
        selected_features.append("Saturation")
        numerical_features.append("Saturation")

    # Convert string numerical values (including comma decimals) to numeric.
    for column in numerical_features:
        df[column] = (
            df[column]
            .astype(str)
            .str.replace(",", ".", regex=False)
        )
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Keep only observations with a valid target label.
    valid_target = df["target"].notna()
    X = df.loc[valid_target, selected_features].copy()
    y = df.loc[valid_target, "target"].astype(int).copy()

    return X, y


def analyze_data():
    df = pd.read_csv(
        DATA_PATH,
        encoding="cp1251",
        sep=";",
    )

    print("Dataset shape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nDataset info:")
    df.info()

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicated rows:")
    print(df.duplicated().sum())

    df["target"] = df["KTAS_expert"].apply(create_target)

    print("\nTarget distribution:")
    print(df["target"].value_counts())

    print("\nTarget distribution (%):")
    print(
        df["target"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )


if __name__ == "__main__":
    analyze_data()

