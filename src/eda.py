# =============================================================================
# src/eda.py
# STEP 2: Exploratory Data Analysis — generate visual dashboard
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Global style
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({'font.size': 11, 'figure.dpi': 120})


def run_eda(df: pd.DataFrame) -> None:
    """
    Run full EDA and save dashboard to outputs/eda_dashboard.png
    """
    print("=" * 60)
    print("STEP 2: Exploratory Data Analysis")
    print("=" * 60)

    _print_summary(df)
    _plot_dashboard(df)


def _print_summary(df: pd.DataFrame) -> None:
    """Print key stats to console."""
    print("\n📊 Dataset Overview:")
    print(df.describe().round(2).to_string())

    print("\n📋 Value Counts for Key Categorical Features:")
    cat_cols = ['sex', 'address', 'famsize', 'Pstatus', 'internet', 'romantic']
    for col in cat_cols:
        if col in df.columns:
            print(f"\n  {col}:\n{df[col].value_counts().to_string()}")
    print()


def _plot_dashboard(df: pd.DataFrame) -> None:
    """Generate and save a clean 6-panel EDA dashboard with no overlapping."""

    sns.set_theme(style="whitegrid")
    plt.rcParams.update({'font.size': 12})

    fig = plt.figure(figsize=(24, 14))
    fig.suptitle('Student Dropout — EDA Dashboard', fontsize=20,
                 fontweight='bold', y=0.98)

    # ── Define grid with generous spacing ──
    gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.35)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    ax4 = fig.add_subplot(gs[1, 0])
    ax5 = fig.add_subplot(gs[1, 1])
    ax6 = fig.add_subplot(gs[1, 2])

    # ── Panel 1: Target Distribution ──
    counts = df['dropout'].value_counts()
    ax1.pie(
        counts,
        labels=['Not At Risk', 'At Risk'],
        autopct='%1.1f%%',
        colors=['#2ecc71', '#e74c3c'],
        startangle=90,
        wedgeprops=dict(edgecolor='white', linewidth=2),
        textprops={'fontsize': 12}
    )
    ax1.set_title('Dropout Risk Distribution', fontweight='bold',
                   fontsize=13, pad=15)

    # ── Panel 2: Absences by Dropout Status ──
    if 'absences' in df.columns:
        for val, color, label in [(0, '#2ecc71', 'Not At Risk'),
                                   (1, '#e74c3c', 'At Risk')]:
            ax2.hist(df[df['dropout'] == val]['absences'],
                      bins=20, alpha=0.65, color=color,
                      label=label, edgecolor='white')
        ax2.set_title('Absences Distribution by Risk', fontweight='bold',
                       fontsize=13, pad=15)
        ax2.set_xlabel('Number of Absences', fontsize=11)
        ax2.set_ylabel('Count', fontsize=11)
        ax2.legend(fontsize=10, loc='upper right')

    # ── Panel 3: Study Time vs Dropout Rate ──
    if 'studytime' in df.columns:
        study_dropout = df.groupby('studytime')['dropout'].mean() * 100
        x_labels = ['<2 hrs', '2-5 hrs', '5-10 hrs', '>10 hrs']
        colors = ['#e74c3c' if v > 30 else '#3498db' for v in study_dropout.values]
        bars = ax3.bar(x_labels[:len(study_dropout)], study_dropout.values,
                        color=colors, edgecolor='black', alpha=0.85, width=0.5)
        ax3.set_title('Dropout Rate by Study Time', fontweight='bold',
                       fontsize=13, pad=15)
        ax3.set_xlabel('Weekly Study Time', fontsize=11)
        ax3.set_ylabel('Dropout Rate (%)', fontsize=11)
        ax3.set_ylim(0, max(study_dropout.values) + 15)
        for bar, val in zip(bars, study_dropout.values):
            ax3.text(bar.get_x() + bar.get_width() / 2,
                      bar.get_height() + 1.5, f'{val:.0f}%',
                      ha='center', fontsize=11, fontweight='bold')

    # ── Panel 4: Past Failures vs Dropout Rate ──
    if 'failures' in df.columns:
        fail_dropout = df.groupby('failures')['dropout'].mean() * 100
        x_labels = [f'{i} failure{"s" if i != 1 else ""}' for i in fail_dropout.index]
        bars = ax4.bar(x_labels, fail_dropout.values,
                        color='#e74c3c', edgecolor='black', alpha=0.85, width=0.5)
        ax4.set_title('Dropout Rate by Past Failures', fontweight='bold',
                       fontsize=13, pad=15)
        ax4.set_xlabel('Number of Past Failures', fontsize=11)
        ax4.set_ylabel('Dropout Rate (%)', fontsize=11)
        ax4.set_ylim(0, max(fail_dropout.values) + 15)
        for bar, val in zip(bars, fail_dropout.values):
            ax4.text(bar.get_x() + bar.get_width() / 2,
                      bar.get_height() + 1.5, f'{val:.0f}%',
                      ha='center', fontsize=11, fontweight='bold')

    # ── Panel 5: G1 vs G3 Scatter ──
    if 'G1' in df.columns and 'G3' in df.columns:
        scatter = ax5.scatter(
            df['G1'], df['G3'],
            c=df['dropout'], cmap='RdYlGn_r',
            alpha=0.55, s=50, edgecolors='none'
        )
        ax5.axhline(y=10, color='red', linestyle='--',
                     linewidth=1.5, label='Pass threshold (G3=10)')
        ax5.set_title('First Period vs Final Grade', fontweight='bold',
                       fontsize=13, pad=15)
        ax5.set_xlabel('First Period Grade (G1)', fontsize=11)
        ax5.set_ylabel('Final Grade (G3)', fontsize=11)
        ax5.legend(fontsize=10)
        cbar = plt.colorbar(scatter, ax=ax5, shrink=0.85)
        cbar.set_label('At Risk (1) / Not At Risk (0)', fontsize=9)

    # ── Panel 6: Correlation Heatmap (dropout-focused only) ──
    num_df = df.select_dtypes(include=np.number)
    # Show only top correlated features with dropout to avoid clutter
    corr_with_dropout = num_df.corr()['dropout'].drop('dropout').abs().sort_values(ascending=False)
    top_features = corr_with_dropout.head(10).index.tolist() + ['dropout']
    corr_subset = num_df[top_features].corr()
    mask = np.triu(np.ones_like(corr_subset, dtype=bool))
    sns.heatmap(corr_subset, mask=mask, ax=ax6, cmap='coolwarm',
                center=0, annot=True, fmt='.2f', linewidths=0.5,
                annot_kws={'size': 8}, cbar_kws={'shrink': 0.8})
    ax6.set_title('Top Feature Correlations with Dropout', fontweight='bold',
                   fontsize=13, pad=15)
    ax6.tick_params(axis='x', rotation=45, labelsize=9)
    ax6.tick_params(axis='y', rotation=0, labelsize=9)

    save_path = os.path.join(OUTPUT_DIR, "eda_dashboard.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"✅ EDA Dashboard saved → {save_path}\n")
