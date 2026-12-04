# CMP6202-Artificial-Intelligence-and-Machine-Learning-Coursework
D2 [Individual]: coursework (80%)

Binary classification project for CMP6202 *Artificial Intelligence and Machine Learning* (D2 Individual Coursework, 2026-27).
Goal: predict which existing bank customers will accept a personal loan offer so a marketing campaign can target them.

## Dataset
* **Name:** Personal Loan Modeling (Bank_Personal_Loan_Modelling.csv), 5,000 rows × 14 columns
* **Source:** Kaggle, uploaded by Teertha – https://www.kaggle.com/datasets/teertha/personal-loan-modeling
* A copy of the raw file is in `data/raw/` (unchanged). Processed train/test splits are written to `data/processed/`.

## How to run (VS Code)
1. Open this folder in VS Code (**File → Open Folder…**). Install the *Python* extension if prompted.
2. Open a terminal (**Terminal → New Terminal**) and create a virtual environment:
   ```bash
   # Windows
   python -m venv .venv
   .venv\Scripts\activate
   # macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate

   pip install -r requirements.txt
   ```
3. Select the interpreter: `Ctrl+Shift+P` → *Python: Select Interpreter* → `.venv`.
4. Run either:
   * `python src/main.py` in the terminal, **or**
   * press **F5** and choose *Run full CMP6202 pipeline* (`.vscode/launch.json`).

Runtime ≈ 2–3 minutes. Every random step uses `random_state=42`, so results are reproducible.

## Project structure
```text
CMP6202-coursework/
├── data/
│   ├── raw/Bank_Personal_Loan_Modelling.csv   original Kaggle file
│   └── processed/train.csv, test.csv          cleaned 80/20 stratified split
├── src/
│   ├── config.py        paths, seed, split settings
│   ├── preprocess.py    audit, cleaning, feature engineering, split
│   ├── eda.py           figures 1-7 + statistical tests (training split only)
│   ├── models.py        pipelines, CV, GridSearchCV, threshold, test evaluation
│   ├── plot_style.py    shared, colour-blind-checked figure style
│   └── main.py          runs everything end to end
├── figures/             all report figures (PNG)
├── results/             CSV/JSON tables used in the report + run_log.txt
├── report/              final report (.docx)
├── requirements.txt
└── README.md
```

## Pipeline summary
1. **Audit** – no missing values or duplicates, 52 negative `Experience` values, 1 invalid ZIP, Age and Experience r = 0.994.
2. **EDA (training split only)** – distributions, box plots, acceptance rates, Spearman correlation, Mann Whitney U and chi square tests.
3. **Cleaning** – drop `ID`, `ZIP Code`, `Experience`, keep genuine outliers, one hot `Education` and scale numeric features *inside* a Pipeline (no leakage).
4. **Models** – Dummy baseline, Logistic Regression, Random Forest, Gradient Boosting, 5 fold stratified CV, GridSearchCV (F1).
5. **Decision threshold** chosen on out of fold training probabilities.
6. **Test set used once** for final evaluation, ROC/PR curves, confusion matrices and permutation importance.

## Main result (held out test set, 1,000 customers)
| Model | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| Dummy baseline | 0.000 | 0.000 | 0.000 | 0.096 |
| Logistic Regression (tuned) | 0.850 | 0.708 | 0.773 | 0.860 |
| Random Forest (tuned) | 0.978 | 0.948 | 0.963 | 0.992 |
| **Gradient Boosting (tuned)** | 0.968 | 0.958 | 0.963 | 0.995 |
| Gradient Boosting, threshold 0.26 | 0.913 | 0.979 | 0.945 | 0.995 |
