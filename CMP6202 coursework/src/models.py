import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, make_scorer, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict,
                                     cross_validate, learning_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import CV_FOLDS, FIG_DIR, RANDOM_STATE, RESULTS_DIR, ROOT
from plot_style import plt, save, BLUE, ORANGE, INK2

SKF = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
# zero_division=0: the Dummy model never predicts "1", so its precision is defined as 0
SCORING = {"accuracy": "accuracy", "precision": make_scorer(precision_score, zero_division=0),
           "recall": "recall",
           "f1": "f1", "roc_auc": "roc_auc", "pr_auc": "average_precision"}
PALETTE = {"Dummy baseline": "#9c9c9c", "Logistic Regression": BLUE,
           "Random Forest": "#00b894", "Gradient Boosting": ORANGE}


# ---------------------------------------------------------------- pipelines
def make_preprocessor(columns):
    """Scale numeric columns, one-hot encode Education, pass 0/1 flags through."""
    numeric = [c for c in ["Age", "Income", "Family", "CCAvg", "Mortgage",
                           "SpendToIncome", "IncomePerMember"] if c in columns]
    binary = [c for c in ["Securities Account", "CD Account", "Online", "CreditCard"] if c in columns]
    return ColumnTransformer([
        ("num", StandardScaler(), numeric),
        # Education is coded 1/2/3; one-hot lets the linear model give each level its own weight
        ("edu", OneHotEncoder(drop="first", handle_unknown="ignore"), ["Education"]),
        ("bin", "passthrough", binary),
    ])


def make_pipelines(columns):
    pre = make_preprocessor(columns)
    return {
        "Dummy baseline": Pipeline([("pre", pre), ("clf", DummyClassifier(strategy="most_frequent"))]),
        "Logistic Regression": Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=5000))]),
        "Random Forest": Pipeline([("pre", pre), ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1))]),
        "Gradient Boosting": Pipeline([("pre", pre), ("clf", GradientBoostingClassifier(random_state=RANDOM_STATE))]),
    }


PARAM_GRIDS = {
    "Logistic Regression": {"clf__C": [0.01, 0.1, 1, 10, 100],
                            "clf__class_weight": [None, "balanced"]},
    "Random Forest": {"clf__n_estimators": [200, 500],
                      "clf__max_depth": [None, 6, 12],
                      "clf__min_samples_leaf": [1, 3],
                      "clf__class_weight": [None, "balanced"]},
    "Gradient Boosting": {"clf__n_estimators": [100, 200, 400],
                          "clf__learning_rate": [0.05, 0.1],
                          "clf__max_depth": [2, 3, 4]},
}


# ---------------------------------------------------------------- helpers
def metric_row(y_true, y_pred, y_prob):
    return {"accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred),
            "roc_auc": roc_auc_score(y_true, y_prob),
            "pr_auc": average_precision_score(y_true, y_prob)}


def cv_table(pipes, X, y):
    rows = []
    for name, pipe in pipes.items():
        res = cross_validate(pipe, X, y, cv=SKF, scoring=SCORING, n_jobs=-1)
        row = {"model": name}
        for m in SCORING:
            row[f"{m}_mean"] = res[f"test_{m}"].mean()
            row[f"{m}_std"] = res[f"test_{m}"].std()
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def fig_cv_comparison(cv_df, fname, title):
    metrics = ["recall", "precision", "f1", "pr_auc"]
    labels = ["Recall", "Precision", "F1", "PR-AUC"]
    x = np.arange(len(metrics))
    models = list(cv_df["model"])
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, m in enumerate(models):
        r = cv_df[cv_df.model == m].iloc[0]
        ax.bar(x + i * w - 0.4 + w / 2, [r[f"{k}_mean"] for k in metrics], w * 0.92,
               yerr=[r[f"{k}_std"] for k in metrics], capsize=2, color=PALETTE[m], label=m)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean score (5-fold CV, ±1 SD)")
    ax.set_title(title)
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    save(fig, FIG_DIR / fname)


def fig_confusion_matrices(cms, fname, title):
    fig, axes = plt.subplots(1, len(cms), figsize=(3.6 * len(cms), 3.4))
    for ax, (name, cm) in zip(np.atleast_1d(axes), cms.items()):
        ax.imshow(cm, cmap="Blues")
        ax.grid(False)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v}", ha="center", va="center", fontsize=12,
                    color="white" if v > cm.max() / 2 else "#191919")
        ax.set_xticks([0, 1], ["Declined", "Accepted"])
        ax.set_yticks([0, 1], ["Declined", "Accepted"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(name, fontsize=10)
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    save(fig, FIG_DIR / fname)


def fig_roc_pr(probs, y_test):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    for name, p in probs.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        prec, rec, _ = precision_recall_curve(y_test, p)
        a1.plot(fpr, tpr, lw=2, color=PALETTE[name], label=f"{name} (AUC {roc_auc_score(y_test, p):.3f})")
        a2.plot(rec, prec, lw=2, color=PALETTE[name], label=f"{name} (AP {average_precision_score(y_test, p):.3f})")
    a1.plot([0, 1], [0, 1], ls="--", color=INK2, lw=1)
    a2.axhline(y_test.mean(), ls="--", color=INK2, lw=1)
    a2.text(0.62, y_test.mean() + 0.02, "no-skill = 9.6%", fontsize=8, color=INK2)
    a1.set(xlabel="False positive rate", ylabel="True positive rate (recall)", title="ROC curve")
    a2.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curve")
    a1.legend(fontsize=8, loc="lower right")
    a2.legend(fontsize=8, loc="lower left")
    fig.suptitle("Figure 11. Test-set ROC and PR curves (tuned models)", fontweight="bold")
    fig.tight_layout()
    save(fig, FIG_DIR / "fig11_roc_pr_test.png")


def fig_threshold(y, oof_prob, chosen):
    ts = np.linspace(0.05, 0.95, 91)
    p = [precision_score(y, oof_prob >= t, zero_division=0) for t in ts]
    r = [recall_score(y, oof_prob >= t) for t in ts]
    f = [f1_score(y, oof_prob >= t) for t in ts]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(ts, p, color=BLUE, lw=2, label="Precision")
    ax.plot(ts, r, color=ORANGE, lw=2, label="Recall")
    ax.plot(ts, f, color="#191919", lw=2, ls="--", label="F1")
    ax.axvline(chosen, color=INK2, lw=1)
    ax.text(chosen + 0.01, 0.62, f"chosen = {chosen:.2f}", fontsize=8, color=INK2)
    ax.axvline(0.5, color=INK2, lw=1, ls=":")
    ax.set(xlabel="Decision threshold", ylabel="Score", ylim=(0.6, 1.01),
           title="Figure 12. Threshold trade-off (out-of-fold, training set)")
    ax.legend(fontsize=8, loc="lower left")
    save(fig, FIG_DIR / "fig12_threshold.png")


def fig_importance(imp_df):
    d = imp_df.sort_values("mean")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(d["feature"], d["mean"], xerr=d["std"], color=ORANGE, capsize=2)
    ax.set_xlabel("Drop in PR-AUC when the feature is shuffled")
    ax.set_title("Figure 13. Permutation importance (test set)")
    save(fig, FIG_DIR / "fig13_permutation_importance.png")


def fig_learning_curve(model, X, y):
    sizes, tr, va = learning_curve(model, X, y, cv=SKF, scoring="f1", n_jobs=-1,
                                   train_sizes=np.linspace(0.1, 1.0, 8), random_state=RANDOM_STATE)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for scores, col, lab in [(tr, BLUE, "Training folds (seen)"), (va, ORANGE, "Validation folds (unseen)")]:
        m, s = scores.mean(1), scores.std(1)
        ax.plot(sizes, m, marker="o", color=col, lw=2, label=lab)
        ax.fill_between(sizes, m - s, m + s, color=col, alpha=0.15)
    ax.set(xlabel="Training examples", ylabel="F1", ylim=(0.6, 1.02),
           title="Figure 10. Learning curve - tuned Gradient Boosting")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, FIG_DIR / "fig10_learning_curve.png")
    return pd.DataFrame({"train_size": sizes, "train_f1": tr.mean(1), "val_f1": va.mean(1)})


# ---------------------------------------------------------------- main flow
def run_models(X_train, X_test, y_train, y_test, X_train_fe, X_test_fe):
    out = {}

    # 1. Default models - 5-fold stratified CV on the training set
    pipes = make_pipelines(X_train.columns)
    cv_default = cv_table(pipes, X_train, y_train)
    cv_default.to_csv(RESULTS_DIR / "cv_default_models.csv", index=False)
    fig_cv_comparison(cv_default, "fig08_cv_default.png",
                      "Figure 8. Default models - 5-fold cross-validation (training set)")
    print("\n[CV default]\n", cv_default.round(3).to_string(index=False))

    # 2. "Seen"-data evaluation: fit on the whole training set, score it
    seen_rows = []
    for name, pipe in pipes.items():
        pipe.fit(X_train, y_train)
        r = metric_row(y_train, pipe.predict(X_train), pipe.predict_proba(X_train)[:, 1])
        seen_rows.append({"model": name, **r})
    seen = pd.DataFrame(seen_rows)
    seen.to_csv(RESULTS_DIR / "seen_training_metrics.csv", index=False)
    print("\n[Seen / training-set metrics]\n", seen.round(3).to_string(index=False))

    # 3. Hyper-parameter tuning: GridSearchCV, optimising F1 (balances the
    #    cost of missed acceptors and wasted contacts)
    tuned, tune_rows = {}, []
    for name, grid in PARAM_GRIDS.items():
        gs = GridSearchCV(pipes[name], grid, cv=SKF, scoring="f1", n_jobs=-1)
        gs.fit(X_train, y_train)
        tuned[name] = gs.best_estimator_
        tune_rows.append({"model": name, "best_cv_f1": gs.best_score_,
                          "best_params": json.dumps({k.replace("clf__", ""): v for k, v in gs.best_params_.items()}),
                          "n_candidates": len(gs.cv_results_["params"])})
    tuning = pd.DataFrame(tune_rows)
    tuning.to_csv(RESULTS_DIR / "tuning_results.csv", index=False)
    print("\n[Tuning]\n", tuning.to_string(index=False))

    tuned_pipes = {"Dummy baseline": pipes["Dummy baseline"], **tuned}
    cv_tuned = cv_table(tuned_pipes, X_train, y_train)
    cv_tuned.to_csv(RESULTS_DIR / "cv_tuned_models.csv", index=False)
    fig_cv_comparison(cv_tuned, "fig09_cv_tuned.png",
                      "Figure 9. Tuned models - 5-fold cross-validation (training set)")
    print("\n[CV tuned]\n", cv_tuned.round(3).to_string(index=False))

    best_name = "Gradient Boosting"
    best = tuned[best_name]
    lc = fig_learning_curve(best, X_train, y_train)
    lc.to_csv(RESULTS_DIR / "learning_curve.csv", index=False)

    # 4. Decision threshold chosen on OUT-OF-FOLD training probabilities
    #    (never on the test set) to maximise F1
    oof = cross_val_predict(best, X_train, y_train, cv=SKF, method="predict_proba", n_jobs=-1)[:, 1]
    ts = np.round(np.linspace(0.05, 0.95, 91), 2)
    f1s = [f1_score(y_train, oof >= t) for t in ts]
    thr = float(ts[int(np.argmax(f1s))])
    fig_threshold(y_train, oof, thr)
    out["threshold"] = thr
    print(f"\n[Threshold] best OOF F1 {max(f1s):.3f} at t = {thr:.2f} (0.5 gives {f1_score(y_train, oof >= 0.5):.3f})")

    # 5. Feature-engineering experiment (CV, training set only)
    fe_pipe = GridSearchCV(make_pipelines(X_train_fe.columns)[best_name], PARAM_GRIDS[best_name],
                           cv=SKF, scoring="f1", n_jobs=-1).fit(X_train_fe, y_train).best_estimator_
    fe_table = pd.concat([cv_table({"GB original features": best}, X_train, y_train),
                          cv_table({"GB + engineered features": fe_pipe}, X_train_fe, y_train)],
                         ignore_index=True)
    fe_table.to_csv(RESULTS_DIR / "feature_engineering_cv.csv", index=False)
    print("\n[Feature engineering CV]\n", fe_table.round(4).to_string(index=False))

    # 6. FINAL, one-time evaluation on the untouched test set
    test_rows, cms, probs = [], {}, {}
    for name, pipe in tuned_pipes.items():
        p = pipe.predict_proba(X_test)[:, 1]
        pred = (p >= 0.5).astype(int)
        test_rows.append({"model": name, "threshold": 0.5, **metric_row(y_test, pred, p)})
        cms[name] = confusion_matrix(y_test, pred)
        if name != "Dummy baseline":
            probs[name] = p
    p_best = best.predict_proba(X_test)[:, 1]
    pred_thr = (p_best >= thr).astype(int)
    test_rows.append({"model": f"{best_name} (tuned threshold)", "threshold": thr,
                      **metric_row(y_test, pred_thr, p_best)})
    test = pd.DataFrame(test_rows)
    test.to_csv(RESULTS_DIR / "test_metrics.csv", index=False)
    print("\n[TEST set]\n", test.round(3).to_string(index=False))

    cms_plot = {k: cms[k] for k in ["Logistic Regression", "Random Forest", "Gradient Boosting"]}
    cms_plot[f"GB, threshold {thr:.2f}"] = confusion_matrix(y_test, pred_thr)
    fig_confusion_matrices(cms_plot, "fig14_confusion_test.png",
                           "Figure 14. Test-set confusion matrices (1,000 unseen customers)")
    fig_roc_pr(probs, y_test)
    out["cm_best_thr"] = confusion_matrix(y_test, pred_thr).tolist()
    out["cm_best_05"] = cms["Gradient Boosting"].tolist()
    out["cm_lr"] = cms["Logistic Regression"].tolist()
    out["cm_rf"] = cms["Random Forest"].tolist()

    # 7. Interpretation: permutation importance on the test set
    pi = permutation_importance(best, X_test, y_test, scoring="average_precision",
                                n_repeats=30, random_state=RANDOM_STATE, n_jobs=-1)
    imp = pd.DataFrame({"feature": X_test.columns, "mean": pi.importances_mean,
                        "std": pi.importances_std}).sort_values("mean", ascending=False)
    imp.to_csv(RESULTS_DIR / "permutation_importance.csv", index=False)
    fig_importance(imp)
    print("\n[Permutation importance]\n", imp.round(4).to_string(index=False))

    # Logistic regression odds ratios (interpretable benchmark)
    lr = tuned["Logistic Regression"]
    names = lr.named_steps["pre"].get_feature_names_out()
    coefs = lr.named_steps["clf"].coef_[0]
    odds = pd.DataFrame({"feature": names, "coef": coefs, "odds_ratio": np.exp(coefs)}).sort_values("coef", ascending=False)
    odds.to_csv(RESULTS_DIR / "logistic_odds_ratios.csv", index=False)
    print("\n[LR odds ratios]\n", odds.round(3).to_string(index=False))

    # 8. Business view: how many contacts to reach how many acceptors?
    order = np.argsort(-p_best)
    captured = np.cumsum(y_test.to_numpy()[order]) / y_test.sum()
    out["contacts_for_90pct"] = int(np.argmax(captured >= 0.90) + 1)
    out["contacts_for_95pct"] = int(np.argmax(captured >= 0.95) + 1)
    out["predicted_positive_thr"] = int(pred_thr.sum())
    print(f"\n[Business] top-{out['contacts_for_90pct']} contacts capture 90% of acceptors; "
          f"top-{out['contacts_for_95pct']} capture 95%")

    joblib.dump(best, ROOT / "results" / "final_gradient_boosting.joblib")
    (RESULTS_DIR / "summary.json").write_text(json.dumps(out, indent=2))
    return out
