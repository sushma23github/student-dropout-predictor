
import time
import warnings
warnings.filterwarnings('ignore')

# ── Import all pipeline modules ──
from src.data_loader         import load_data, validate_data, create_target
from src.eda                 import run_eda
from src.feature_engineering import run_feature_engineering
from src.train               import prepare_data, train_models, plot_model_comparison
from src.tuning              import tune_xgboost, compare_tuned_vs_baseline
from src.evaluate            import evaluate_final_model, run_shap_analysis
from src.predict             import save_model, batch_risk_report

# =============================================================================
# ⚙️  CONFIGURATION — Change these if needed
# =============================================================================
DATA_PATH  = "data/student-mat.csv"   # Path to your CSV file
N_TRIALS   = 30                        # Optuna tuning trials (more = slower but better)
TEST_SIZE  = 0.20                      # 80/20 train-test split
N_REPORT   = 10                        # Number of students in final risk report

# =============================================================================
# 🚀 PIPELINE
# =============================================================================

def main():
    start = time.time()
    print("\n" + "🎓 " * 20)
    print("   STUDENT DROPOUT RISK PREDICTOR — FULL ML PIPELINE")
    print("🎓 " * 20 + "\n")

    # ── STEP 1: Load Data ──────────────────────────────────────────────────
    df = load_data(DATA_PATH)
    df = validate_data(df)
    df = create_target(df)

    # ── STEP 2: EDA ────────────────────────────────────────────────────────
    run_eda(df)

    # ── STEP 3: Feature Engineering ────────────────────────────────────────
    df_fe, feature_cols = run_feature_engineering(df)

    # ── STEP 4: Train & Compare Models ─────────────────────────────────────
    (X_train, X_test, y_train, y_test,
     X_train_scaled, X_test_scaled, scaler) = prepare_data(
        df_fe, feature_cols, test_size=TEST_SIZE
    )
    results = train_models(X_train, X_test, y_train, y_test,
                            X_train_scaled, X_test_scaled)
    plot_model_comparison(results, y_test)

    # ── STEP 5: Hyperparameter Tuning ──────────────────────────────────────
    tuned_model, best_params, study = tune_xgboost(X_train, y_train, n_trials=N_TRIALS)
    tuned_results = compare_tuned_vs_baseline(tuned_model, results, X_test, y_test)

    # ── STEP 6: SHAP Explainability ────────────────────────────────────────
    evaluate_final_model(tuned_model, X_test, y_test)
    explainer = run_shap_analysis(tuned_model, X_test)

    # ── STEP 7: Risk Report ────────────────────────────────────────────────
    report = batch_risk_report(X_test, y_test, tuned_model,
                                feature_cols, explainer, n=N_REPORT)

    # ── STEP 8: Save Model ─────────────────────────────────────────────────
    save_model(tuned_model, scaler, feature_cols)

    # ── FINAL SUMMARY ──────────────────────────────────────────────────────
    elapsed = round(time.time() - start, 1)
    print("\n" + "=" * 60)
    print(" PIPELINE COMPLETE!")
    print("=" * 60)
    print(f"   Total runtime       : {elapsed}s")
    print(f"   Final F1-Score      : {tuned_results['test_f1']:.4f}")
    print(f"   Final ROC-AUC       : {tuned_results['roc_auc']:.4f}")
    print(f"\n   📁 Output files saved to outputs/")
    print(f"      ├── eda_dashboard.png")
    print(f"      ├── model_comparison.png")
    print(f"      └── shap_explainability.png")
    print(f"\n   💾 Model saved to models/best_model.pkl")


if __name__ == "__main__":
    main()