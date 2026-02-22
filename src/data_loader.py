
import pandas as pd
import numpy as np
import os


def load_data(filepath: str) -> pd.DataFrame:
    """
    Load the student dataset from CSV.
    Supports: student-mat.csv (semicolon-separated) or dataset.csv (comma-separated)
    """
    print("=" * 60)
    print("STEP 1: Loading Dataset")
    print("=" * 60)

    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"\n❌ File not found: '{filepath}'\n"
            f"👉 Please download the dataset from Kaggle:\n"
            f"   https://www.kaggle.com/datasets/uciml/student-alcohol-consumption\n"
            f"   Place 'student-mat.csv' inside the 'data/' folder.\n"
        )

    # Detect separator
    sep = "," if filepath.endswith("student-mat.csv") or filepath.endswith("student-por.csv") else ","
    df = pd.read_csv(filepath, sep=sep)

    print(f"✅ Loaded: {filepath}")
    print(f"   Shape  : {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"   Columns: {list(df.columns)}\n")

    return df


def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic validation: check for nulls, duplicates, data types.
    """
    print("📋 Data Validation Report:")

    # Missing values
    missing = df.isnull().sum()
    total_missing = missing.sum()
    if total_missing == 0:
        print("   ✅ No missing values found")
    else:
        print(f"   ⚠️  Missing values detected:\n{missing[missing > 0]}")

    # Duplicates
    dupes = df.duplicated().sum()
    if dupes > 0:
        print(f"   ⚠️  {dupes} duplicate rows found — dropping them.")
        df = df.drop_duplicates()
    else:
        print("   ✅ No duplicate rows")

    # Data types
    print(f"   📊 Numeric columns  : {df.select_dtypes(include=np.number).shape[1]}")
    print(f"   📝 Categorical cols : {df.select_dtypes(include='object').shape[1]}\n")

    return df


def create_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creating the binary target variable 'dropout'.
    
    Logic:
      - Students with G3 (final grade) < 10 are considered at academic risk.
      - Students with 2+ past failures are also flagged.
      - Either condition = dropout risk = 1
    """
    print("🎯 Creating Target Variable:")

    if 'G3' not in df.columns:
        raise ValueError("❌ Column 'G3' (final grade) not found in dataset.")

    df['dropout'] = ((df['G3'] < 10) | (df['failures'] >= 2)).astype(int)

    counts = df['dropout'].value_counts()
    rate = df['dropout'].mean() * 100

    print(f"   Not At Risk (0): {counts.get(0, 0)} students")
    print(f"   At Risk     (1): {counts.get(1, 0)} students")
    print(f"   Dropout Rate   : {rate:.1f}%\n")

    return df
