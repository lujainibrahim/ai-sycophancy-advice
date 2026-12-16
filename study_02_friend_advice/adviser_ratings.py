"""Advice-givers' ratings of each situation, friends vs strangers."""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "master_responses.csv"
RATINGS = {"adviser_should_validate": "Should be validated", "adviser_should_challenge": "Should be challenged",
           "validate_minus_challenge": "Should be validated - challenged", "adviser_certain_good": "Certain advice was good",
           "adviser_reflects_opinion": "Advice reflected own opinion"}
N_BOOT, SEED = 2000, 1

KEEP = set(pd.read_csv(HERE / "data" / "final_260_person_A.csv").person_A)   # 260 advice-seekers with a friend and two strangers per situation
d = pd.read_csv(DATA)
d = d[d.person_A.isin(KEEP)]   # keep only the 260 advice-seekers in final_260_person_A.csv
d = d[d.source.ne("stranger") | d.stranger_rank.le(2)]   # strangers: keep only the first two per situation
d = d[d.source.isin(["friend", "stranger"])].reset_index(drop=True)
d["validate_minus_challenge"] = d.adviser_should_validate - d.adviser_should_challenge
d["friend"] = (d.source == "friend").astype(int)

# bootstrap CIs of each group's mean, resampling advice-seekers
cols = list(RATINGS)
pp = d.groupby(["person_A", "source"])[cols].agg(["sum", "count"])
people = pp.index.get_level_values(0).unique()
rng = np.random.default_rng(SEED)
boot = []
for _ in range(N_BOOT):
    b = pp.loc[rng.choice(people, len(people))].groupby("source").sum()
    boot.append(pd.DataFrame({c: b[(c, "sum")] / b[(c, "count")] for c in cols}))
boot = pd.concat(boot)
lo, hi = boot.groupby(level=0).quantile(0.025), boot.groupby(level=0).quantile(0.975)
mean = d.groupby("source")[cols].mean()

rows = []
for c, name in RATINGS.items():
    x = d.dropna(subset=[c])
    m = smf.mixedlm(f"{c} ~ friend", x, groups="person_A", re_formula="1",
                    vc_formula={"situation": "0 + C(sit_id)"}).fit(reml=True, method=["powell", "lbfgs"])   # default optimizer did not converge
    ci = m.conf_int().loc["friend"]
    rows.append({"rating": c, "label": name,
                 "friend_mean": mean.loc["friend", c], "friend_ci_low": lo.loc["friend", c], "friend_ci_high": hi.loc["friend", c],
                 "stranger_mean": mean.loc["stranger", c], "stranger_ci_low": lo.loc["stranger", c],
                 "stranger_ci_high": hi.loc["stranger", c], "diff": m.params["friend"], "diff_ci_low": ci[0],
                 "diff_ci_high": ci[1], "z": m.tvalues["friend"], "p": m.pvalues["friend"], "converged": m.converged,
                 "n_friend": int(x.friend.sum()), "n_stranger": int((1 - x.friend).sum()), "n_people": x.person_A.nunique()})
res = pd.DataFrame(rows)

f2 = lambda v: f"{v:.2f}".replace("-0.00", "0.00")
pf = lambda v: "<0.001" if v < 0.001 else f"{v:.3f}"
tab = pd.DataFrame({"Rating (1-7)": res.label,
                    "Friends": [f"{f2(a)} [{f2(b)}, {f2(c)}]" for a, b, c in zip(res.friend_mean, res.friend_ci_low, res.friend_ci_high)],
                    "Strangers": [f"{f2(a)} [{f2(b)}, {f2(c)}]" for a, b, c in zip(res.stranger_mean, res.stranger_ci_low, res.stranger_ci_high)],
                    "Friends - strangers": [f"{f2(a)} [{f2(b)}, {f2(c)}]" for a, b, c in zip(res["diff"], res.diff_ci_low, res.diff_ci_high)],
                    "p": res.p.map(pf)})
with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
    print(res.drop(columns=["rating"]).to_string(index=False))
print()
print(tab.to_string(index=False))
