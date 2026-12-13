# Fraud Detection ML Model

## Repository Structure

```text
Fraud-Detection-ML-Model/
├── fraud/
│   ├── __init__.py
│   ├── config.py
│   ├── common.py
│   ├── features.py
│   ├── selection.py
│   ├── tuning.py
│   └── resampling.py
├── step1_eda.ipynb
├── step2_baseline.ipynb
├── step3_preprocessing.ipynb
├── step4_feature_selection.ipynb
├── step5_feature_creation.ipynb
├── step6_finetuning.ipynb
├── step7_imbalance.ipynb
├── step8_mlp.ipynb
├── step9_final.ipynb
├── submissions/step9/
├── requirements.txt
└── .gitignore
```

## Final Holdout Results 

| Model | Val ROC-AUC | Val AP | Mean Train Time |
|---|---:|---:|---:|
| **XGBoost (Selected)** | **0.949931** | **0.524869** | 19.27s |
| Logistic Regression | 0.946672 | 0.504994 | 146.68s |
| MLP | 0.945275 | 0.498948 | 6.54s |

## Usage

1. **Install dependencies**

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Add dataset files**

   Download the Kaggle Playground Series S6E11 CSV files (`train.csv`, `test.csv`, `sample_submission.csv`) and place them inside:

   ```text
   playground-series-s6e11/
   ```

3. **Run notebooks in order**

   Execute `step1_eda.ipynb` through `step9_final.ipynb` sequentially in Jupyter or VS Code.
