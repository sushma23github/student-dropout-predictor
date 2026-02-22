# =============================================================================
# src/predict.py
# STEP 7: Individual Student Risk Scorer — the final output
# =============================================================================

import pandas as pd
import numpy as np
import shap
import pickle
import os

MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)


def save_model(model, scaler, feature_cols: list) -> None:
    """Save the trained model, scaler, and feature list to disk."""
    artifacts = {
        'model':        model,
        'scaler':       scaler,
        'feature_cols': feature_cols,
    }
    path = os.path.join(MODELS_DIR, "best_model.pkl")
    with open(path, 'wb') as f:
        pickle.dump(artifacts, f)
    print(f"✅ Model saved → {path}")


def load_model() -> tuple:
    """Load saved model artifacts from disk."""
    path = os.path.join(MODELS_DIR, "best_model.pkl")
    with open(path, 'rb') as f:
        artifacts = pickle.load(f)
    return artifacts['model'], artifacts['scaler'], artifacts['feature_cols']


def assess_student_risk(student_data: dict, model, feature_cols: list,
                         explainer) -> dict:
    """
    Predict risk score for a single student.

    Args:
        student_data : Dict of feature values for one student
        model        : Trained model
        feature_cols : List of feature names the model expects
        explainer    : SHAP explainer

    Returns:
        dict with risk_score, category, top_risk_factors, recommendation
    """
    # Build DataFrame with the right columns
    student_df = pd.DataFrame([student_data])
    for col in feature_cols:
        if col not in student_df.columns:
            student_df[col] = 0
    student_df = student_df[feature_cols].fillna(0)

    # Prediction
    prob       = model.predict_proba(student_df)[0][1]
    risk_score = round(prob * 100, 1)

    # Category
    if risk_score < 30:
        category       = "🟢 LOW RISK"
        recommendation = "Student is on track. Continue regular check-ins."
    elif risk_score < 60:
        category       = "🟡 MEDIUM RISK"
        recommendation = "Consider academic counseling and engagement monitoring."
    else:
        category       = "🔴 HIGH RISK"
        recommendation = "Immediate intervention recommended. Alert academic advisor."

    # SHAP — top 3 contributing factors
    sv     = explainer.shap_values(student_df)
    shap_df = pd.DataFrame({
        'feature':    feature_cols,
        'shap_value': sv[0]
    }).sort_values('shap_value', ascending=False)

    top_risk_factors = shap_df.head(3)[['feature', 'shap_value']].to_dict('records')

    return {
        'risk_score':       risk_score,
        'category':         category,
        'top_risk_factors': top_risk_factors,
        'recommendation':   recommendation,
    }


def batch_risk_report(X_test: pd.DataFrame, y_test, model,
                       feature_cols: list, explainer, n: int = 10) -> pd.DataFrame:
    """
    Generate a risk assessment report for the first `n` test students.
    """
    print("=" * 60)
    print("STEP 7: Individual Student Risk Assessment Output")
    print("=" * 60)

    rows = []
    for i in range(min(n, len(X_test))):
        student_data = X_test.iloc[i].to_dict()
        result       = assess_student_risk(student_data, model,
                                            feature_cols, explainer)
        actual_label = "At Risk" if y_test.iloc[i] == 1 else "Not At Risk"
        top_factors  = ", ".join([r['feature'] for r in result['top_risk_factors']])

        rows.append({
            'Student':        f"Student {i+1}",
            'Risk Score':     result['risk_score'],
            'Category':       result['category'],
            'Actual':         actual_label,
            'Top Factors':    top_factors,
            'Recommendation': result['recommendation'],
        })

    report_df = pd.DataFrame(rows)

    print("\n📋 Risk Assessment Report (Sample):\n")
    print(report_df[['Student', 'Risk Score', 'Category',
                       'Actual', 'Top Factors']].to_string(index=False))

    print(f"\n📈 Summary:")
    high   = (report_df['Category'] == '🔴 HIGH RISK').sum()
    medium = (report_df['Category'] == '🟡 MEDIUM RISK').sum()
    low    = (report_df['Category'] == '🟢 LOW RISK').sum()
    print(f"   🔴 High Risk   : {high} students")
    print(f"   🟡 Medium Risk : {medium} students")
    print(f"   🟢 Low Risk    : {low} students")

    return report_df
