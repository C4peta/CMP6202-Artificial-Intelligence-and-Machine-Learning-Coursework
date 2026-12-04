
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split

from config import FIG_DIR, RESULTS_DIR, TARGET, RANDOM_STATE, TEST_SIZE
from plot_style import plt, save, CLASS_COLOURS, CLASS_NAMES, BLUE, ORANGE, INK2

NUMERIC = ["Age", "Experience", "Income", "CCAvg", "Mortgage"]
CATEGORICAL = ["Family", "Education", "Securities Account", "CD Account", "Online", "CreditCard"]


def eda_train_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Same split as preprocess.split(), applied to the raw columns."""
    train, _ = train_test_split(raw, test_size=TEST_SIZE, random_state=RANDOM_STATE,
                                stratify=raw[TARGET])
    return train


def fig_class_balance(df):
    counts = df[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 3.2))
    bars = ax.bar([CLASS_NAMES[i] for i in counts.index], counts.values,
                  color=[CLASS_COLOURS[i] for i in counts.index], width=0.55)
    for b, v in zip(bars, counts.values):
        ax.annotate(f"{v:,} ({v / counts.sum():.1%})", (b.get_x() + b.get_width() / 2, v),
                    ha="center", va="bottom", fontsize=9, xytext=(0, 3), textcoords="offset points")
    ax.set_ylabel("Number of customers")
    ax.set_title("Figure 1. Target class balance (training set)")
    ax.set_ylim(0, counts.max() * 1.15)
    save(fig, FIG_DIR / "fig01_class_balance.png")


def fig_numeric_distributions(df):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, col in zip(axes.flat, NUMERIC):
        for cls in (0, 1):
            ax.hist(df.loc[df[TARGET] == cls, col], bins=30, density=True, alpha=0.55,
                    color=CLASS_COLOURS[cls], label=CLASS_NAMES[cls])
        ax.set_title(col)
        ax.set_ylabel("Density")
    axes.flat[0].legend(fontsize=8)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0.02, 0.5, "Units: Age, Experience = years\nIncome, Mortgage = $000\n"
                       "CCAvg = $000 per month\n\nDensity is used so the two\nclasses are comparable\n"
                       "despite the 9:1 imbalance.", fontsize=9, color=INK2, va="center")
    fig.suptitle("Figure 2. Numeric feature distributions by class (training set)", fontweight="bold")
    fig.tight_layout()
    save(fig, FIG_DIR / "fig02_numeric_distributions.png")


def fig_boxplots(df):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, col in zip(axes, ["Income", "CCAvg", "Mortgage"]):
        sns.boxplot(data=df, x=TARGET, y=col, hue=TARGET, ax=ax, legend=False,
                    palette={0: BLUE, 1: ORANGE}, width=0.5, fliersize=2)
        ax.set_xticks([0, 1], ["Declined", "Accepted"])
        ax.set_xlabel("")
        ax.set_title(col)
    fig.suptitle("Figure 3. Spread and outliers of the skewed money features", fontweight="bold")
    fig.tight_layout()
    save(fig, FIG_DIR / "fig03_boxplots.png")


def fig_acceptance_rates(df):
    base = df[TARGET].mean()
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharey=True)
    for ax, col in zip(axes.flat, CATEGORICAL):
        rate = df.groupby(col)[TARGET].mean()
        n = df.groupby(col)[TARGET].size()
        bars = ax.bar(rate.index.astype(str), rate.values, color=ORANGE, width=0.6)
        for b, r, k in zip(bars, rate.values, n.values):
            ax.annotate(f"{r:.1%}\nn={k:,}", (b.get_x() + b.get_width() / 2, r), ha="center",
                        va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")
        ax.axhline(base, color=INK2, ls="--", lw=1)
        ax.set_title(col)
        ax.set_ylim(0, 0.65)
    axes[0, 0].set_ylabel("Acceptance rate")
    axes[1, 0].set_ylabel("Acceptance rate")
    fig.suptitle(f"Figure 4. Loan acceptance rate by categorical / binary feature "
                 f"(dashed line = overall rate {base:.1%})", fontweight="bold")
    fig.tight_layout()
    save(fig, FIG_DIR / "fig04_acceptance_rates.png")


def fig_correlation(df):
    cols = ["Age", "Experience", "Income", "Family", "CCAvg", "Education", "Mortgage",
            "Securities Account", "CD Account", "Online", "CreditCard", TARGET]
    corr = df[cols].corr(method="spearman")   # rank-based: robust to skew/outliers
    fig, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, center=0,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.7}, annot_kws={"size": 7}, ax=ax)
    ax.set_title("Figure 5. Spearman correlation matrix (training set)")
    save(fig, FIG_DIR / "fig05_correlation.png")
    return corr


def fig_age_experience(df):
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    neg = df["Experience"] < 0
    ax.scatter(df.loc[~neg, "Age"], df.loc[~neg, "Experience"], s=8, alpha=0.35, color=BLUE, label="Valid")
    ax.scatter(df.loc[neg, "Age"], df.loc[neg, "Experience"], s=18, color=ORANGE, label="Negative (invalid)")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Experience (years)")
    ax.legend(fontsize=8)
    ax.set_title("Figure 6. Age vs Experience: redundant and partly invalid")
    save(fig, FIG_DIR / "fig06_age_experience.png")


def fig_income_ccavg(df):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for cls in (0, 1):
        d = df[df[TARGET] == cls]
        ax.scatter(d["Income"], d["CCAvg"], s=9 if cls == 0 else 14, alpha=0.4 if cls == 0 else 0.8,
                   color=CLASS_COLOURS[cls], label=CLASS_NAMES[cls])
    ax.axvline(100, color=INK2, ls="--", lw=1)
    ax.text(102, 9.3, "Income = $100k", fontsize=8, color=INK2)
    ax.set_xlabel("Income ($000 per year)")
    ax.set_ylabel("CCAvg ($000 per month)")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Figure 7. Income vs card spend, coloured by outcome")
    save(fig, FIG_DIR / "fig07_income_ccavg.png")


def statistical_tests(df):
    rows = []
    for col in ["Age", "Income", "CCAvg", "Mortgage"]:
        a, b = df.loc[df[TARGET] == 1, col], df.loc[df[TARGET] == 0, col]
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        rows.append({"feature": col, "test": "Mann-Whitney U", "statistic": round(u, 1), "p_value": p,
                     "median_accepted": a.median(), "median_declined": b.median()})
    for col in CATEGORICAL:
        chi2, p, dof, _ = stats.chi2_contingency(pd.crosstab(df[col], df[TARGET]))
        rows.append({"feature": col, "test": "Chi-square", "statistic": round(chi2, 2), "p_value": p,
                     "median_accepted": np.nan, "median_declined": np.nan})
    # ZIP code: is the first 2 digits (region) related to acceptance?
    zip2 = (df["ZIP Code"] // 1000).astype(str).str[:2]
    chi2, p, _, _ = stats.chi2_contingency(pd.crosstab(zip2, df[TARGET]))
    rows.append({"feature": "ZIP Code (2-digit region)", "test": "Chi-square", "statistic": round(chi2, 2),
                 "p_value": p, "median_accepted": np.nan, "median_declined": np.nan})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "eda_statistical_tests.csv", index=False)
    return out


def skewness_and_outliers(df):
    rows = []
    for col in ["Age", "Income", "CCAvg", "Mortgage"]:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        n_out = int(((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum())
        rows.append({"feature": col, "skew": round(df[col].skew(), 2), "iqr_outliers": n_out,
                     "outlier_acceptance_rate": round(
                         df.loc[df[col] > q3 + 1.5 * iqr, TARGET].mean(), 3) if n_out else np.nan,
                     "share_zero": round((df[col] == 0).mean(), 3)})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "eda_skew_outliers.csv", index=False)
    return out


def run_eda(raw: pd.DataFrame):
    df = eda_train_frame(raw)
    df.describe().T.round(2).to_csv(RESULTS_DIR / "eda_describe_train.csv")
    fig_class_balance(df)
    fig_numeric_distributions(df)
    fig_boxplots(df)
    fig_acceptance_rates(df)
    corr = fig_correlation(df)
    fig_age_experience(df)
    fig_income_ccavg(df)
    tests = statistical_tests(df)
    skew = skewness_and_outliers(df)
    # Rate above vs below the $100k income line seen in Figure 7
    hi = df.loc[df["Income"] > 100, TARGET].mean()
    lo = df.loc[df["Income"] <= 100, TARGET].mean()
    print("\n[EDA] statistical tests\n", tests.to_string(index=False))
    print("\n[EDA] skew / outliers\n", skew.to_string(index=False))
    print(f"\n[EDA] acceptance: Income>100k = {hi:.3f}, Income<=100k = {lo:.3f}")
    print("[EDA] Spearman with target:\n", corr[TARGET].sort_values(ascending=False).round(3).to_string())
    return df
