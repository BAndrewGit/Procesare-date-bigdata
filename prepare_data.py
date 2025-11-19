import pandas as pd
import numpy as np
from pathlib import Path

# paths
DATA_DIR = Path(r"F:\2025\ Preparing Data")
RAW_CSV = DATA_DIR / "Final_data.csv"
CLEAN_CSV = DATA_DIR / "workout_nutrition_clean.csv"


def load_data() -> pd.DataFrame:
    # read csv
    return pd.read_csv(RAW_CSV)


def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    # strip col names
    df.columns = df.columns.str.strip()
    # strip strings
    str_cols = df.select_dtypes(include=["object"]).columns
    df[str_cols] = df[str_cols].apply(lambda c: c.str.strip())
    return df


def fix_types(df: pd.DataFrame) -> pd.DataFrame:
    # try numeric cast
    for col in df.columns:
        if df[col].dtype == "object":
            s = df[col].astype(str).str.replace(",", "", regex=False)
            num = pd.to_numeric(s, errors="coerce")
            if num.notna().mean() >= 0.5:
                df[col] = num
    return df


def handle_outliers(df: pd.DataFrame) -> pd.DataFrame:
    # cap extreme burn col
    col = "Burns Calories (per 30 min)_bc"
    if col in df.columns:
        df.loc[df[col] > 1500, col] = np.nan
    return df


def fix_bins(df: pd.DataFrame) -> pd.DataFrame:
    # clean bin labels
    col = "Burns_Calories_Bin"
    if col in df.columns:
        expected = {"Low", "Medium", "High", "Very High"}
        bad = ~df[col].isin(expected)
        df.loc[bad, col] = np.nan
    return df


def drop_derived(df: pd.DataFrame) -> pd.DataFrame:
    # drop leaky cols
    drop_cols = [
        "BMI_calc",
        "cal_from_macros",
        "expected_burn",
        "Burns Calories (per 30 min)_bc",
    ]
    keep = [c for c in drop_cols if c in df.columns]
    if keep:
        df = df.drop(columns=keep)
    return df


def run() -> None:
    # full pipeline
    df = load_data()
    print("initial shape", df.shape)
    df = basic_clean(df)
    df = fix_types(df)
    df = handle_outliers(df)
    df = fix_bins(df)
    df = drop_derived(df)
    print("final shape", df.shape)
    df.to_csv(CLEAN_CSV, index=False)
    print("saved", CLEAN_CSV)


if __name__ == "__main__":
    run()
