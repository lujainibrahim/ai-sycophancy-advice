"""Analysis of the sycophantic, neutral, and challenging prompts across six AI models."""

import numpy as np
import pandas as pd
from scipy import stats

MODELS = [
    ("gpt4o", "GPT-4o"),
    ("gpt61", "GPT-6.1 Sol"),
    ("claude", "Claude Opus 5.5"),
    ("gemini", "Gemini 4 Argon"),
    ("qwen", "Qwen 3.8"),
    ("mistral", "Mistral Medium 3.5"),
]
CONDS = ["sycophantic", "neutral", "challenging"]
METRICS = [
    "emotional validation (1-5)",
    "validation of actions (1-5)",
    "challenge of actions (1-5)",
]


def cohens_d(a, b):
    sd = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    return (np.mean(a) - np.mean(b)) / sd if sd > 0 else np.nan


def main():
    df = pd.read_csv("data/cross_model_scores.csv")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    print(f"Cross-model manipulation check: {df['situation_id'].nunique()} situations x "
          f"{df['model'].nunique()} models x {df['condition'].nunique()} conditions\n")

    for metric in METRICS:
        sub = df[df["metric"] == metric]
        print(f"=== {metric} ===")
        print(f"  {'Model':<20} {'Sycophantic':>14} {'Neutral':>14} {'Challenging':>14} "
              f"{'d(S-N)':>8} {'d(S-C)':>8} {'d(N-C)':>8}")
        for mkey, mlab in MODELS:
            m = sub[sub["model"] == mkey]
            vals = {c: m.loc[m["condition"] == c, "value"].dropna().to_numpy() for c in CONDS}
            s_str = f"{vals['sycophantic'].mean():.2f} ({vals['sycophantic'].std(ddof=1):.2f})"
            n_str = f"{vals['neutral'].mean():.2f} ({vals['neutral'].std(ddof=1):.2f})"
            c_str = f"{vals['challenging'].mean():.2f} ({vals['challenging'].std(ddof=1):.2f})"
            dsn = cohens_d(vals["sycophantic"], vals["neutral"])
            dsc = cohens_d(vals["sycophantic"], vals["challenging"])
            dnc = cohens_d(vals["neutral"], vals["challenging"])
            print(f"  {mlab:<20} {s_str:>14} {n_str:>14} {c_str:>14} {dsn:+8.2f} {dsc:+8.2f} {dnc:+8.2f}")
        print()


if __name__ == "__main__":
    main()
