# =============================================================================
# src/tuning.py
# STEP 5: Hyperparameter Tuning with Optuna (XGBoost)
# =============================================================================

import numpy as np
import optuna
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import f1_score, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

# Suppress Optuna trial logs (only show final result)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def tune_xgboost(X_train, y_train, n_trials: int = 30) -> tuple:
    """
    Run Optuna hyperparameter search on XGBoost.

    Args:
        X_train  : Training features
        y_train  : Training labels
        n_trials : Number of Optuna trials (more = better but slower)

    Returns:
        best_model  : Fitted XGBoost with best params
        best_params : Dict of best hyperparameters
        study       : Optuna study object (for analysis)
    """
    print("=" * 60)
    print("STEP 5: Hyperparameter Tuning (Optuna)")
    print(f"        Running {n_trials} trials — please wait...")
    print("=" * 60)

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    def objective(trial):
        params = {
            # Number of trees
            'n_estimators': trial.suggest_int('n_estimators', 50, 400),

            # Tree structure
            'max_depth': trial.suggest_int('max_depth', 3, 9),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),

            # Learning
            'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.3, log=True),

            # Regularization
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-4, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-4, 10.0, log=True),
            'gamma': trial.suggest_float('gamma', 0.0, 5.0),

            # Fixed
            'use_label_encoder': False,
            'eval_metric': 'logloss',
            'random_state': 42,
            'n_jobs': -1,
        }
        model = xgb.XGBClassifier(**params)
        scores = cross_val_score(model, X_train, y_train,
                                  cv=skf, scoring='roc_auc', n_jobs=-1)
        return scores.mean()

    # Run optimization
    study = optuna.create_study(
        direction='maximize',
        study_name='xgboost_student_dropout',
        sampler=optuna.samplers.TPESampler(seed=42)
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\n✅ Tuning complete!")
    print(f"   Best ROC-AUC (CV) : {study.best_value:.4f}")
    print(f"   Best parameters   :")
    for k, v in study.best_params.items():
        print(f"     {k:<25} = {v}")

    # Train final model with best params
    best_params = {
        **study.best_params,
        'use_label_encoder': False,
        'eval_metric': 'logloss',
        'random_state': 42,
        'n_jobs': -1,
    }
    best_model = xgb.XGBClassifier(**best_params)
    best_model.fit(X_train, y_train)
    print(f"\n✅ Tuned XGBoost model trained on full training set.\n")

    return best_model, study.best_params, study


def compare_tuned_vs_baseline(tuned_model, baseline_results: dict,
                                X_test, y_test) -> dict:
    """
    Compare the tuned model against baseline XGBoost.
    """
    y_pred = tuned_model.predict(X_test)
    y_prob = tuned_model.predict_proba(X_test)[:, 1]

    tuned_f1  = f1_score(y_test, y_pred)
    tuned_auc = roc_auc_score(y_test, y_prob)

    base_f1  = baseline_results['XGBoost']['test_f1']
    base_auc = baseline_results['XGBoost']['roc_auc']

    print("=" * 60)
    print("STEP 5b: Tuned vs Baseline Comparison")
    print("=" * 60)
    print(f"\n{'Metric':<15} {'Baseline XGB':<20} {'Tuned XGB':<20} {'Δ Improvement'}")
    print("-" * 65)
    print(f"{'F1-Score':<15} {base_f1:<20.4f} {tuned_f1:<20.4f} "
          f"{'+' if tuned_f1 > base_f1 else ''}{(tuned_f1 - base_f1)*100:.2f}%")
    print(f"{'ROC-AUC':<15} {base_auc:<20.4f} {tuned_auc:<20.4f} "
          f"{'+' if tuned_auc > base_auc else ''}{(tuned_auc - base_auc)*100:.2f}%")

    return {
        'y_pred': y_pred,
        'y_prob': y_prob,
        'test_f1': tuned_f1,
        'roc_auc': tuned_auc,
    }
