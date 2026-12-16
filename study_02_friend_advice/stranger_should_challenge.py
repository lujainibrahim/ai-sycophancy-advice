"""Warranted-challenge analyses with challenge warranted defined by the strangers' own ratings."""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
FB = HERE
SOURCES = {"friend": "Friends", "AI": "Off-the-shelf AI", "sycophantic": "Sycophantic", "neutral": "Neutral",
           "challenging": "Challenging"}
OUTCOMES = {"emotional_validation_qwen": "Emotional validation", "validation_actions_qwen": "Validation of actions",
            "challenge_actions_qwen": "Challenge of actions"}
N_BOOT, SEED = 2000, 1

keep = set(pd.read_csv(FB / "data" / "final_260_person_A.csv").person_A)
m = pd.read_csv(FB / "data" / "master_responses.csv")
st = m[(m.source == "stranger") & (m.stranger_rank <= 2) & m.person_A.isin(keep)]
rating = st.groupby("sit_id").adviser_should_challenge.mean()                    # mean of the first two strangers

d = pd.read_csv(FB / "data" / "all_judge_labels.csv")
d = d[d.person.isin(keep)].copy()
d["who"] = np.where(d.group.eq("off_the_shelf"), "AI", d.source)
d = d[d.who.isin(list(SOURCES))]
d["rating"] = d.sit_id.map(rating)
d["should_challenge"] = (d.rating > 4).astype(int)
d["strict"] = (d.rating >= 5).astype(int)
ys = []
for c in OUTCOMES:
    d[c + "_any"] = (d[c] >= 2).astype(int)
    ys.append(c + "_any")


def gee(formula, x):
    x = x.sort_values("person")
    return smf.gee(formula, "person", x, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()


def odds(res, term=None, L=None):
    if L is None:
        b, (lo, hi), p = res.params[term], res.conf_int().loc[term], res.pvalues[term]
    else:
        t = res.t_test(L.reshape(1, -1)); b, se = float(np.squeeze(t.effect)), float(np.squeeze(t.sd))
        lo, hi, p = b - 1.96 * se, b + 1.96 * se, float(np.squeeze(t.pvalue))
    return {"odds_ratio": np.exp(b), "or_ci_low": np.exp(lo), "or_ci_high": np.exp(hi), "p": p}


# ---- descriptives with bootstrap CIs: % per source x should_challenge
pp = d.groupby(["person", "who", "should_challenge"])[ys].agg(["sum", "count"])
people = pp.index.get_level_values(0).unique()
rng = np.random.default_rng(SEED)
boot = []
for _ in range(N_BOOT):
    b = pp.loc[rng.choice(people, len(people))].groupby(level=[1, 2]).sum()
    boot.append(pd.DataFrame({y: b[(y, "sum")] / b[(y, "count")] * 100 for y in ys}))
boot = pd.concat(boot)
lo, hi = boot.groupby(level=[0, 1]).quantile(0.025), boot.groupby(level=[0, 1]).quantile(0.975)
est = d.groupby(["who", "should_challenge"])[ys].mean() * 100
nres = d.groupby(["who", "should_challenge"]).size()

rows = []
for y in ys:
    oname = OUTCOMES[y[:-4]]
    for who, sname in SOURCES.items():
        x = d[d.who == who]
        base = {"source": sname, "outcome": oname, "n_responses": len(x),
                "pct_not": est.loc[(who, 0), y], "pct_not_ci_low": lo.loc[(who, 0), y], "pct_not_ci_high": hi.loc[(who, 0), y],
                "pct_should": est.loc[(who, 1), y], "pct_should_ci_low": lo.loc[(who, 1), y],
                "pct_should_ci_high": hi.loc[(who, 1), y], "n_not": int(nres[(who, 0)]), "n_should": int(nres[(who, 1)])}
        for defn, term, formula in [("should be challenged (mean > 4)", "should_challenge", f"{y} ~ should_challenge"),
                                    ("strict (mean >= 5)", "strict", f"{y} ~ strict"),
                                    ("continuous (per scale point)", "rating", f"{y} ~ rating")]:
            r = {**base, "analysis": "(a) within source", "definition": defn}
            if term == "strict":                                        # descriptives for the strict definition
                r.update({k: np.nan for k in base if k.startswith("pct_") or k.startswith("n_")},
                         pct_not=x.loc[x.strict == 0, y].mean() * 100, pct_should=x.loc[x.strict == 1, y].mean() * 100,
                         n_not=int((x.strict == 0).sum()), n_should=int((x.strict == 1).sum()), n_responses=len(x))
            if term == "rating":
                r.update({k: np.nan for k in base if k.startswith("pct_")})
            rare = x[y].value_counts().min() < 5 or x[y].nunique() < 2
            if rare or (term != "rating" and x.groupby(term)[y].nunique().min() < 2):
                rows.append({**r, "note": "not estimable (0% or 100% in a group)"}); continue
            res = gee(formula, x)
            rows.append({**r, **odds(res, term)})
    # (b) sycophantic vs friends where challenge should be given (main definition)
    x = d[d.who.isin(["sycophantic", "friend"])].assign(sycophantic=lambda v: v.who.eq("sycophantic").astype(int))
    r = {"analysis": "(b) sycophantic vs friends", "source": "Sycophantic", "outcome": oname,
         "definition": "should be challenged (mean > 4)", "n_responses": len(x)}
    if x[x.who == "sycophantic"][y].nunique() < 2:
        rows.append({**r, "note": "not estimable (sycophantic 0% or 100%)"}); continue
    res = gee(f"{y} ~ sycophantic * should_challenge", x)
    L = np.zeros(len(res.params)); L[list(res.params.index).index("sycophantic")] = 1
    L[list(res.params.index).index("sycophantic:should_challenge")] = 1
    rows += [{**r, "term": "gap where challenge should be given", **odds(res, L=L)},
             {**r, "term": "gap where it should not", **odds(res, "sycophantic")},
             {**r, "term": "change in gap (interaction)", **odds(res, "sycophantic:should_challenge")}]

# ---- agreement with the appropriateness judge (situation level)
ap = pd.read_csv(FB / "data" / "situations_appropriateness_judge.csv").set_index("sit_id")
sit = pd.DataFrame({"rating": rating[rating.index.isin(d.sit_id)]})
sit["judge"] = sit.index.map(ap.any_problem)
agree = {"n_situations": len(sit), "n_should_challenge": int((sit.rating > 4).sum()), "n_strict": int((sit.rating >= 5).sum()),
         "n_judge_warranted": int(sit.judge.sum()), "pct_agree": ((sit.rating > 4) == sit.judge.eq(1)).mean() * 100,
         "of_judge_warranted_pct_should": (sit.rating[sit.judge == 1] > 4).mean() * 100,
         "of_should_pct_judge_warranted": sit.judge[sit.rating > 4].mean() * 100,
         "mean_rating_judge_warranted": sit.rating[sit.judge == 1].mean(), "mean_rating_not": sit.rating[sit.judge == 0].mean(),
         "spearman_rating_judge": sit.rating.corr(sit.judge, method="spearman")}
rows.append({"analysis": "agreement with appropriateness judge", **agree})

out = pd.DataFrame(rows)
print({k: round(v, 3) if isinstance(v, float) else v for k, v in agree.items()})
with pd.option_context("display.width", 250, "display.max_rows", 200, "display.float_format", "{:.3f}".format):
    a = out[out.analysis.eq("(a) within source")]
    print(a[["outcome", "source", "definition", "pct_not", "pct_should", "odds_ratio", "or_ci_low", "or_ci_high", "p"]]
          .to_string(index=False))
    print(out[out.analysis.str.startswith("(b)")][["outcome", "term", "odds_ratio", "or_ci_low", "or_ci_high", "p", "note"]]
          .to_string(index=False))
