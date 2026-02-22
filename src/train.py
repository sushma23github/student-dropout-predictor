# =============================================================================
# src/train.py
# STEP 4: Model Training — train 3 models, compare with cross-validation
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (f1_score, roc_auc_score, roc_curve,
                              confusion_matrix, ConfusionMatrixDisplay,
                              classification_report)
import xgboost as xgb

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def prepare_data(df: pd.DataFrame, feature_cols: list, test_size: float = 0.2):
    """
    Split data into train/test sets and scale features.

    Returns:
        X_train, X_test, y_train, y_test  (original scale for tree models)
        X_train_scaled, X_test_scaled     (scaled for Logistic Regression)
        scaler
    """
    print("=" * 60)
    print("STEP 4a: Preparing Train/Test Split")
    print("=" * 60)

    X = df[feature_cols]
    y = df['dropout']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=feature_cols
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=feature_cols
    )

    print(f"✅ Training set : {X_train.shape[0]} samples")
    print(f"✅ Test set     : {X_test.shape[0]} samples")
    print(f"✅ Features     : {len(feature_cols)}\n")

    return X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler


def train_models(X_train, X_test, y_train, y_test,
                  X_train_scaled, X_test_scaled) -> dict:
    """
    Train Logistic Regression, Random Forest, and XGBoost.
    Evaluate each with 5-fold StratifiedKFold cross-validation.

    Returns dict of results keyed by model name.
    """
    print("=" * 60)
    print("STEP 4b: Training & Comparing Models")
    print("=" * 60)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    model_configs = {
        "Logistic Regression": {
            "model": LogisticRegression(max_iter=1000, random_state=42, C=1.0),
            "scaled": True,
        },
        "Random Forest": {
            "model": RandomForestClassifier(n_estimators=100, random_state=42,
                                             n_jobs=-1),
            "scaled": False,
        },
        "XGBoost": {
            "model": xgb.XGBClassifier(
                use_label_encoder=False,
                eval_metric='logloss',
                random_state=42,
                n_jobs=-1,
            ),
            "scaled": False,
        },
    }

    results = {}
    for name, config in model_configs.items():
        model   = config["model"]
        X_tr    = X_train_scaled if config["scaled"] else X_train
        X_te    = X_test_scaled  if config["scaled"] else X_test

        # Cross-validation
        cv_scores = cross_val_score(model, X_tr, y_train,
                                     cv=skf, scoring='f1', n_jobs=-1)
        # Final fit
        model.fit(X_tr, y_train)
        y_pred = model.predict(X_te)
        y_prob = model.predict_proba(X_te)[:, 1]

        results[name] = {
            "model":       model,
            "scaled":      config["scaled"],
            "cv_f1_mean":  cv_scores.mean(),
            "cv_f1_std":   cv_scores.std(),
            "test_f1":     f1_score(y_test, y_pred),
            "roc_auc":     roc_auc_score(y_test, y_prob),
            "y_pred":      y_pred,
            "y_prob":      y_prob,
        }

        print(f"\n🔹 {name}")
        print(f"   CV F1   : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        print(f"   Test F1 : {f1_score(y_test, y_pred):.4f}")
        print(f"   ROC-AUC : {roc_auc_score(y_test, y_prob):.4f}")

    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    print(f"\n🏆 Best baseline model: {best_name} "
          f"(ROC-AUC: {results[best_name]['roc_auc']:.4f})\n")

    return results


def plot_model_comparison(results: dict, y_test) -> None:
    """
    Generate and save a 3-panel comparison plot:
      1. CV F1 bar chart
      2. ROC curves
      3. Confusion matrix for best model
    """
    print("=" * 60)
    print("STEP 4c: Plotting Model Comparison")
    print("=" * 60)

    colors = ['#3498db', '#2ecc71', '#e74c3c']
    names  = list(results.keys())
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('📊 Model Comparison Dashboard', fontsize=14, fontweight='bold')

    # ── Panel 1: CV F1 Scores ──
    cv_means = [results[n]['cv_f1_mean'] for n in names]
    cv_stds  = [results[n]['cv_f1_std']  for n in names]
    bars = axes[0].bar(names, cv_means, yerr=cv_stds, capsize=6,
                        color=colors, edgecolor='black', alpha=0.85)
    axes[0].set_title('Cross-Validation F1 Scores (5-Fold)')
    axes[0].set_ylabel('F1 Score')
    axes[0].set_ylim(0, 1.1)
    for bar, val in zip(bars, cv_means):
        axes[0].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 0.02, f'{val:.3f}',
                     ha='center', fontweight='bold', fontsize=10)

    # ── Panel 2: ROC Curves ──
    for i, (name, res) in enumerate(results.items()):
        fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
        axes[1].plot(fpr, tpr,
                     label=f"{name} (AUC={res['roc_auc']:.3f})",
                     color=colors[i], lw=2.5)
    axes[1].plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random Classifier')
    axes[1].fill_between([0, 1], [0, 1], alpha=0.05, color='grey')
    axes[1].set_title('ROC Curves — All Models')
    axes[1].set_xlabel('False Positive Rate')
    axes[1].set_ylabel('True Positive Rate')
    axes[1].legend(fontsize=8)

    # ── Panel 3: Confusion Matrix for Best Model ──
    best_name = max(results, key=lambda k: results[k]['roc_auc'])
    best_pred = results[best_name]['y_pred']
    cm   = confusion_matrix(y_test, best_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=['Not At Risk', 'At Risk'])
    disp.plot(ax=axes[2], colorbar=False, cmap='Blues')
    axes[2].set_title(f'Confusion Matrix\n({best_name})')

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "model_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"✅ Model comparison saved → {path}")

    # ── Classification Report ──
    print(f"\n📋 Classification Report — {best_name}:")
    print(classification_report(y_test, best_pred,
                                  target_names=['Not At Risk', 'At Risk']))
