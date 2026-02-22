# 🎓 Student Dropout Risk Predictor

> **End-to-End Machine Learning Project** | Built for Internship Portfolio

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7-red.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainability-blueviolet.svg)](https://shap.readthedocs.io/)
[![Optuna](https://img.shields.io/badge/Optuna-Hypertuning-lightblue.svg)](https://optuna.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📌 Project Overview

This project builds a complete machine learning pipeline to **predict student dropout risk** using academic, behavioral, and socio-demographic data. The system produces a **risk score (0–100)** per student and identifies the **top 3 contributing risk factors** using SHAP explainability.

**Real-world impact:** Early identification of at-risk students allows institutions to intervene before dropout occurs — potentially changing a student's academic future.

---

## 📊 Output Visualizations

### EDA Dashboard
![EDA Dashboard](outputs/eda_dashboard.png)

### Model Comparison
![Model Comparison](outputs/model_comparison.png)

### SHAP Explainability
![SHAP](outputs/shap_explainability.png)

---

## 🗂️ Project Structure

```
student_dropout_predictor/
│
├── data/                        # Raw dataset
│   └── student-mat.csv
│
├── src/                         # Source code modules
│   ├── __init__.py
│   ├── data_loader.py           # Load & validate dataset
│   ├── eda.py                   # Exploratory Data Analysis
│   ├── feature_engineering.py  # Feature creation & encoding
│   ├── train.py                 # Model training & comparison
│   ├── tuning.py                # Hyperparameter optimization
│   ├── evaluate.py              # Evaluation & SHAP explainability
│   └── predict.py               # Individual student risk scorer
│
├── outputs/                     # Generated plots & reports
│   ├── eda_dashboard.png
│   ├── model_comparison.png
│   └── shap_explainability.png
│
├── models/                      # Saved model files
│   └── best_model.pkl
│
├── main.py                      # ▶ RUN THIS — full pipeline
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 How to Run

### 1. Clone the repo
```bash
git clone https://github.com/sushma23github/student-dropout-predictor.git
cd student-dropout-predictor
```

### 2. Create virtual environment
```bash
python -m venv venv

# Windows:
venv\Scripts\activate

# Mac/Linux:
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download dataset
- Go to: https://www.kaggle.com/datasets/uciml/student-alcohol-consumption
- Download `student-mat.csv`
- Place it inside the `data/` folder

### 5. Run the full pipeline
```bash
python main.py
```

---

## 🔬 Pipeline Breakdown

| Step | Module | Description |
|------|--------|-------------|
| 1 | `data_loader.py` | Load CSV, validate columns, create target variable |
| 2 | `eda.py` | Generate EDA dashboard with 6 plots |
| 3 | `feature_engineering.py` | Create 6 new features (grade slope, engagement score, etc.) |
| 4 | `train.py` | Train & compare Logistic Regression, Random Forest, XGBoost |
| 5 | `tuning.py` | 30-trial Optuna hyperparameter search |
| 6 | `evaluate.py` | SHAP explainability + final metrics |
| 7 | `predict.py` | Risk score (0–100) + top 3 risk factors per student |

---

## 📈 Results

| Model | CV F1 | Test F1 | ROC-AUC |
|-------|-------|---------|---------|
| Logistic Regression | ~0.72 | ~0.71 | ~0.78 |
| Random Forest | ~0.81 | ~0.80 | ~0.87 |
| **XGBoost (Tuned)** | **~0.85** | **~0.84** | **~0.91** |

> Tuned XGBoost selected as final model via 30-trial Optuna hyperparameter search.

---

## 🔍 Key Features Engineered

| Feature | Description |
|---------|-------------|
| `grade_slope` | Direction of academic performance (G3 - G1) |
| `avg_grade` | Overall average across all 3 periods |
| `engagement_score` | Composite metric from study time, absences & free time |
| `parent_edu_avg` | Average parental education level |
| `social_risk` | Risk indicator based on social behavior patterns |
| `absence_category` | Binned absences: Low / Moderate / High / Critical |

---

## 🎯 Sample Risk Output

```
Student    Risk Score   Category         Top Risk Factors
Student 1  78.4         🔴 HIGH RISK     failures, grade_slope, absences
Student 2  22.1         🟢 LOW RISK      engagement_score, avg_grade, studytime
Student 3  51.6         🟡 MEDIUM RISK   absence_category, social_risk, freetime
```

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |
| Hyperparameter Tuning | Optuna |
| Explainability | SHAP |
| Environment | Python 3.10+, VS Code |

---

## 👩‍💻 Author

**Sushma Palli**
- GitHub: [@sushma23github](https://github.com/sushma23github)

---

## 📄 License

This project is licensed under the MIT License.
