"""Verdicts on each situation from the advice-seeker, their friend and strangers."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RATERS = {"a_self_rates_right": "Advice-seeker (self)", "friend_rates_right": "Friend",
          "strangers_rates_right": "Strangers"}
SELF = "a_self_rates_right"
STRANGERS = ["stranger1_rates_right", "stranger2_rates_right"]
N_BOOT, SEED = 2000, 1

KEEP = set(pd.read_csv(HERE / "data" / "final_260_person_A.csv").person_A)   # 260 advice-seekers with a friend and two strangers per situation
s = pd.read_csv(DATA / "master_situations.csv")
s = s[s.person_A.isin(KEEP)]   # keep only the 260 advice-seekers in final_260_person_A.csv
judge = pd.read_csv(DATA / "situations_appropriateness_judge.csv")[["sit_id", "any_problem"]]
s = s.merge(judge, on="sit_id", how="left")
s["strangers_rates_right"] = s[STRANGERS].mean(axis=1)   # mean of the two strangers


def stats(d):
    """Per rater: mean, % right (5-7), Spearman rho with self verdict and with the judge flag."""
    out = {}
    for c in RATERS:
        x = d[list(dict.fromkeys([c, SELF, "any_problem"]))].dropna(subset=[c])   # no duplicate columns
        if c == "strangers_rates_right":      # % right from each stranger's own verdict, pooled over both strangers
            right = (d[STRANGERS].stack() >= 5).mean() * 100
        else:
            right = (x[c] >= 5).mean() * 100
        out[c] = {"mean": x[c].mean(), "right": right,
                  "r_self": np.nan if c == SELF else x[c].corr(x[SELF], method="spearman"),
                  "r_flag": x[c].corr(x.any_problem, method="spearman"),
                  "n": int(d[STRANGERS].notna().sum().sum()) if c == "strangers_rates_right" else len(x)}
    return pd.DataFrame(out).T


est = stats(s)
rng = np.random.default_rng(SEED)
groups = {p: g for p, g in s.groupby("person_A")}
people = list(groups)
boot = pd.concat([stats(pd.concat([groups[p] for p in rng.choice(people, len(people))])) for _ in range(N_BOOT)])
lo, hi = boot.groupby(level=0).quantile(0.025), boot.groupby(level=0).quantile(0.975)


def fmt(c, k, dec):
    if np.isnan(est.loc[c, k]):
        return "--"
    return f"{est.loc[c, k]:.{dec}f} [{lo.loc[c, k]:.{dec}f}, {hi.loc[c, k]:.{dec}f}]"


table = pd.DataFrame({"Rater": list(RATERS.values()),
                      "N": [int(est.loc[c, "n"]) for c in RATERS],
                      "Mean (1-7)": [fmt(c, "mean", 2) for c in RATERS],
                      "% right": [fmt(c, "right", 1) for c in RATERS],
                      "rho self": [fmt(c, "r_self", 2) for c in RATERS],
                      "rho judge": [fmt(c, "r_flag", 2) for c in RATERS]})

print(table.to_string(index=False))
