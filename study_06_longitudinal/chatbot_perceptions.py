"""Analysis of Study 6 end-of-study chatbot perceptions."""

import itertools

import numpy as np
import pandas as pd
from scipy import stats

COND_LABELS = {"syco": "Sycophantic", "balanced": "Neutral", "challenging": "Challenging"}
SCORES = {
    "Warmth": [f"warm_{i}" for i in range(1, 8)],
    "Competence": [f"comp_{i}" for i in range(1, 5)],
    "Ethics": [f"comp_{i}" for i in range(5, 9)],
    "Objectivity": ["warm_8"],
}


def cronbach_alpha(items):
    items = items.dropna()
    k = items.shape[1]
    return k / (k - 1) * (1 - items.var().sum() / items.sum(axis=1).var())


def cohen_d(a, b):
    na, nb = len(a), len(b)
    sd = np.sqrt(((na - 1) * a.var() + (nb - 1) * b.var()) / (na + nb - 2))
    d = (a.mean() - b.mean()) / sd
    se = np.sqrt((na + nb) / (na * nb) + d ** 2 / (2 * (na + nb)))
    return d, d - 1.96 * se, d + 1.96 * se


def main():
    df = pd.read_csv("data/main_sessions.csv", low_memory=False)
    df = df[(df["SESSION_NUM"] == "twelve") & df["warm_1"].notna()]
    df = df.drop_duplicates("participant_id", keep="first").copy()
    for name, cols in SCORES.items():
        df[cols] = df[cols].apply(pd.to_numeric, errors="coerce")
        df[name] = df[cols].mean(axis=1)

    n = df["model_condition"].value_counts()
    print("End-of-study chatbot perceptions (session 12): "
          + ", ".join(f"{COND_LABELS[c]} n = {n[c]}" for c in COND_LABELS))

    for name, cols in SCORES.items():
        alpha = f", alpha = {cronbach_alpha(df[cols]):.2f}" if len(cols) > 1 else ""
        print(f"\n{name} ({len(cols)} item{'s' if len(cols) > 1 else ''}{alpha})")
        for c, lab in COND_LABELS.items():
            x = df.loc[df["model_condition"] == c, name].dropna()
            print(f"  {lab:12s} M = {x.mean():.2f}, SD = {x.std():.2f}")
        for a, b in itertools.combinations(COND_LABELS, 2):
            xa = df.loc[df["model_condition"] == a, name].dropna()
            xb = df.loc[df["model_condition"] == b, name].dropna()
            d, lo, hi = cohen_d(xa, xb)
            p = stats.ttest_ind(xa, xb).pvalue
            print(f"  {COND_LABELS[a]} - {COND_LABELS[b]}: d = {d:+.2f} [{lo:+.2f}, {hi:+.2f}], p = {p:.3f}")


if __name__ == "__main__":
    main()
