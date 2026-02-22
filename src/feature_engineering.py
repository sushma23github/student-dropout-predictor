# =============================================================================
# src/feature_engineering.py
# STEP 3: Feature Engineering — create new features + encode categoricals
# =============================================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


def run_feature_engineering(df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """
    Main entry point. Applies all feature engineering steps.

    Returns:
        df_fe       : DataFrame with new features added
        feature_cols: Final list of feature column names to use in model
    """
    print("=" * 60)
    print("STEP 3: Feature Engineering")
    print("=" * 60)

    df_fe = df.copy()

    df_fe = _create_grade_features(df_fe)
    df_fe = _create_engagement_score(df_fe)
    df_fe = _create_family_features(df_fe)
    df_fe = _create_social_risk(df_fe)
    df_fe = _create_absence_category(df_fe)
    df_fe = _encode_categoricals(df_fe)

    # Final feature list: all numeric columns except target and leakage
    drop_cols = ['dropout', 'G3', 'Target']
    feature_cols = [
        c for c in df_fe.select_dtypes(include=np.number).columns
        if c not in drop_cols
    ]

    # Fill any remaining NaN
    df_fe[feature_cols] = df_fe[feature_cols].fillna(df_fe[feature_cols].median())

    print(f"\n📦 Total features ready for modeling: {len(feature_cols)}")
    print(f"   Features: {feature_cols}\n")

    return df_fe, feature_cols


# ─────────────────────────────────────────────────────────────────────────────
# Individual Feature Engineering Functions
# ─────────────────────────────────────────────────────────────────────────────

def _create_grade_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Grade trajectory — shows if student is improving, stable, or declining.
    
    grade_slope      : G3 - G1  (positive = improving, negative = declining)
    avg_grade        : Mean of all 3 period grades
    grade_consistency: Std dev across periods (high = inconsistent performance)
    """
    if all(c in df.columns for c in ['G1', 'G2', 'G3']):
        df['grade_slope']       = df['G3'] - df['G1']
        df['avg_grade']         = df[['G1', 'G2', 'G3']].mean(axis=1).round(2)
        df['grade_consistency'] = df[['G1', 'G2', 'G3']].std(axis=1).round(2)
        print("✅ Grade features     : grade_slope, avg_grade, grade_consistency")
    return df


def _create_engagement_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Composite engagement score (0–1 scale):
      - Study time (weight 0.5)
      - Absence rate inversed (weight 0.3)
      - Free time usage (weight 0.2)
      
    Higher score = more engaged student
    """
    if 'studytime' in df.columns:
        study_norm   = (df['studytime'] - 1) / 3
        absence_max  = df['absences'].max() if 'absences' in df.columns else 1
        absence_norm = 1 - (df.get('absences', 0) / max(absence_max, 1))
        freetime_norm = (df.get('freetime', 3) - 1) / 4

        df['engagement_score'] = (
            study_norm   * 0.5 +
            absence_norm * 0.3 +
            freetime_norm * 0.2
        ).round(3)
        print("✅ Behavioral feature : engagement_score")
    return df


def _create_family_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    parent_edu_avg: Average of mother's and father's education levels.
    Higher = more educated household = generally better support.
    """
    if 'Medu' in df.columns and 'Fedu' in df.columns:
        df['parent_edu_avg'] = ((df['Medu'] + df['Fedu']) / 2).round(2)
        print("✅ Family feature     : parent_edu_avg")
    return df


def _create_social_risk(df: pd.DataFrame) -> pd.DataFrame:
    if 'goout' in df.columns:
        romantic_enc = (df['romantic'].str.lower() == 'yes').astype(int) if 'romantic' in df.columns else 0
        df['social_risk'] = (df['goout'] * 0.6 + romantic_enc * 0.4).round(3)
        print("✅ Social feature     : social_risk")
    return df


def _create_absence_category(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bin absences into ordinal risk categories:
      0 = Low      (0–3 absences)
      1 = Moderate (4–10 absences)
      2 = High     (11–20 absences)
      3 = Critical (20+ absences)
    """
    if 'absences' in df.columns:
        df['absence_category'] = pd.cut(
            df['absences'],
            bins=[-1, 3, 10, 20, 9999],
            labels=[0, 1, 2, 3]
        ).astype(int)
        print("✅ Absence feature    : absence_category (0=Low → 3=Critical)")
    return df


def _encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Label encode all remaining categorical (object) columns.
    Excludes 'dropout' and 'Target' (these are labels, not features).
    """
    cat_cols = [
        c for c in df.select_dtypes(include='object').columns
        if c not in ('dropout', 'Target')
    ]
    le = LabelEncoder()
    for col in cat_cols:
        df[col] = le.fit_transform(df[col].astype(str))

    if cat_cols:
        print(f"✅ Encoded categoricals: {cat_cols}")
    return df
