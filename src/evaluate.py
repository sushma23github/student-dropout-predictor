# =============================================================================
# src/evaluate.py
# STEP 6: Final Evaluation + SHAP Explainability
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import os

from sklearn.metrics import (classification_report, roc_auc_score,
                              f1_score, accuracy_score, precision_score,
                              recall_score)

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def evaluate_final_model(model, X_test, y_test, model_name: str = "Tuned XGBoost") -> dict:
    """
    Print a complete evaluation report for the final model.
    """
    print("=" * 60)
    print("STEP 6a: Final Model Evaluation")
    print("=" * 60)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        'accuracy':  accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall':    recall_score(y_test, y_pred),
        'f1':        f1_score(y_test, y_pred),
        'roc_auc':   roc_auc_score(y_test, y_prob),
    }

    print(f"\n📊 {model_name} — Final Metrics:")
    print(f"   {'Accuracy':<15} : {metrics['accuracy']:.4f}")
    print(f"   {'Precision':<15} : {metrics['precision']:.4f}")
    print(f"   {'Recall':<15} : {metrics['recall']:.4f}")
    print(f"   {'F1-Score':<15} : {metrics['f1']:.4f}")
    print(f"   {'ROC-AUC':<15} : {metrics['roc_auc']:.4f}")

    print(f"\n📋 Full Classification Report:")
    print(classification_report(y_test, y_pred,
                                  target_names=['Not At Risk', 'At Risk']))

    return metrics


def run_shap_analysis(model, X_test: pd.DataFrame) -> shap.Explainer:
    """
    Compute SHAP values and generate explainability plots.

    Returns the SHAP explainer for use in individual predictions.
    """
    print("=" * 60)
    print("STEP 6b: SHAP Explainability Analysis")
    print("=" * 60)

    print("   Computing SHAP values...")
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # ── Feature importance (mean absolute SHAP) ──
    shap_importance = pd.DataFrame({
        'feature':    X_test.columns,
        'importance': np.abs(shap_values).mean(axis=0)
    }).sort_values('importance', ascending=False)

    print(f"\n🔍 Top 10 Most Important Features (SHAP):")
    print(shap_importance.head(10).to_string(index=False))

    # ── Plots ──
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('🔍 SHAP Explainability Dashboard', fontsize=14, fontweight='bold')

    plt.sca(axes[0])
    shap.summary_plot(shap_values, X_test, plot_type="bar",
                       show=False, plot_size=None, max_display=12)
    axes[0].set_title('Feature Importance (Mean |SHAP|)', fontweight='bold')

    plt.sca(axes[1])
    shap.summary_plot(shap_values, X_test, show=False,
                       plot_size=None, max_display=12)
    axes[1].set_title('Feature Impact Direction', fontweight='bold')

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "shap_explainability.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"\n✅ SHAP plots saved → {path}\n")

    return explainer
