"""
main.py - run the whole CMP6202 Personal Loan project end to end.
"""
import json
import time

import numpy as np

from config import RESULTS_DIR, RANDOM_STATE
from eda import run_eda
from models import run_models
from preprocess import add_engineered_features, audit, clean, load_raw, save_processed, split

np.random.seed(RANDOM_STATE)


def main():
    t0 = time.time()
    raw = load_raw()

    quality = audit(raw)
    (RESULTS_DIR / "data_audit.json").write_text(json.dumps(quality, indent=2))
    print("[Audit]", json.dumps(quality, indent=2))

    run_eda(raw)                         # figures 1-7, training split only

    df = clean(raw)
    X_train, X_test, y_train, y_test = split(df)
    save_processed(X_train, X_test, y_train, y_test)
    print(f"\n[Split] train={len(X_train)} (pos {y_train.mean():.3f}), "
          f"test={len(X_test)} (pos {y_test.mean():.3f})")

    # engineered copies use the SAME rows (same index) as the plain split
    X_train_fe, X_test_fe = add_engineered_features(X_train), add_engineered_features(X_test)

    run_models(X_train, X_test, y_train, y_test, X_train_fe, X_test_fe)
    print(f"\nDone in {time.time() - t0:.0f} s. Figures -> figures/, tables -> results/")


if __name__ == "__main__":
    main()
