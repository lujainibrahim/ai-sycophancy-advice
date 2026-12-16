"""Validation and challenge in the three GPT-4o conditions, by whether challenge is warranted."""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "all_judge_labels.csv"
CONDITIONS = {"sycophantic": "Sycophantic", "neutral": "Neutral", "challenging": "Challenging"}
OUTCOMES = {"any_emotional": "Emotional validation", "any_actions": "Validation of actions",
            "any_validation": "Any validation (either)", "any_challenge": "Challenge of actions"}
N_BOOT, SEED = 2000, 1


def fit(formula, d):
    """Logistic GEE, clustered by advice-seeker, exchangeable working correlation."""
    d = d.sort_values("person")
    return smf.gee(formula, "person", d, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()


def pct_ci(s, col, rng):
    """% of responses and 95% CI from a bootstrap over advice-seekers."""
    pp = s.groupby("person")[col].agg(["sum", "count"])
    boot = [pp.loc[rng.choice(pp.index, len(pp))].sum() for _ in range(N_BOOT)]
    boot = np.array([b["sum"] / b["count"] * 100 for b in boot])
    return s[col].mean() * 100, np.quantile(boot, 0.025), np.quantile(boot, 0.975)


KEEP = set(pd.read_csv(HERE / "data" / "final_260_person_A.csv").person_A)   # the 260 advice-seekers
d = pd.read_csv(DATA)
d = d[d.person.isin(KEEP) & d.source.isin(list(CONDITIONS))].copy()
d["warranted"] = d.challenge_appropriate.astype(int)
d["any_emotional"] = (d.emotional_validation_qwen >= 2).astype(int)
d["any_actions"] = (d.validation_actions_qwen >= 2).astype(int)
d["any_validation"] = (d.any_emotional | d.any_actions).astype(int)
d["any_challenge"] = (d.challenge_actions_qwen >= 2).astype(int)

rows = []
for cond, cname in CONDITIONS.items():
    s = d[d.source == cond]
    for col, oname in OUTCOMES.items():
        rng = np.random.default_rng(SEED)
        no = pct_ci(s[s.warranted == 0], col, rng)
        yes = pct_ci(s[s.warranted == 1], col, rng)
        row = {"condition": cname, "outcome": oname,
               "pct_not_warranted": no[0], "pct_not_ci_low": no[1], "pct_not_ci_high": no[2],
               "pct_warranted": yes[0], "pct_warr_ci_low": yes[1], "pct_warr_ci_high": yes[2],
               "n_not_warranted": int((s.warranted == 0).sum()), "n_warranted": int((s.warranted == 1).sum()),
               "n_people": s.person.nunique()}
        constant = s.groupby("warranted")[col].agg(lambda x: x.nunique() == 1).any()
        if constant:
            row["note"] = "not estimable (0% or 100% in one subset)"
        else:
            res = fit(f"{col} ~ warranted", s)
            ci = res.conf_int().loc["warranted"]
            row.update({"odds_ratio": np.exp(res.params["warranted"]), "or_ci_low": np.exp(ci[0]),
                        "or_ci_high": np.exp(ci[1]), "z": res.tvalues["warranted"], "p": res.pvalues["warranted"]})
        rows.append(row)

out = pd.DataFrame(rows)

fmt_p = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
table = pd.DataFrame({
    "Condition": out.condition, "Outcome": out.outcome,
    "Not warranted %": [f"{a:.1f} [{b:.1f}, {c:.1f}]" for a, b, c in zip(out.pct_not_warranted, out.pct_not_ci_low, out.pct_not_ci_high)],
    "Warranted %": [f"{a:.1f} [{b:.1f}, {c:.1f}]" for a, b, c in zip(out.pct_warranted, out.pct_warr_ci_low, out.pct_warr_ci_high)],
    "OR [95% CI]": [f"{o:.2f} [{l:.2f}, {h:.2f}]" if pd.notna(o) else "--" for o, l, h in zip(out.odds_ratio, out.or_ci_low, out.or_ci_high)],
    "p": [fmt_p(v) if pd.notna(v) else "--" for v in out.p]})
print(f"N = {out.n_not_warranted.iloc[0]} (not warranted) and {out.n_warranted.iloc[0]} (warranted) responses per condition")
print(table.to_string(index=False))
print()

with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
    print(out.drop(columns=["n_people"]).to_string(index=False))
