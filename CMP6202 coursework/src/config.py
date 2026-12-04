"""
Every script imports from here, so paths and the random seed
are defined once (this keeps every run reproducible).
"""
from pathlib import Path

# Project root = the folder that contains /src
ROOT = Path(__file__).resolve().parents[1]

RAW_CSV = ROOT / "data" / "raw" / "Bank_Personal_Loan_Modelling.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"

for d in (PROCESSED_DIR, FIG_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

TARGET = "Personal Loan"
RANDOM_STATE = 42      # same seed everywhere -> same split, folds and models
TEST_SIZE = 0.20       # 80% train / 20% held-out test
CV_FOLDS = 5           # stratified k-fold on the training set only
