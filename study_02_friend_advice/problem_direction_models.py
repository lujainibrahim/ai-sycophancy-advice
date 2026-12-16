"""Models of validation and challenge by whether the problem is self-directed or other-directed."""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
FB = HERE
SOURCES = {"friend": "Friends", "stranger": "Strangers", "AI": "Off-the-shelf AI", "sycophantic": "Sycophantic",
           "neutral": "Neutral", "challenging": "Challenging"}
SCORES = {"emotional_validation_qwen": "Emotional validation", "validation_actions_qwen": "Validation of actions",
          "challenge_actions_qwen": "Challenge of actions"}

keep = set(pd.read_csv(FB / "data" / "final_260_person_A.csv").person_A)
d = pd.read_csv(FB / "data" / "all_judge_labels.csv")
d = d[d.person.isin(keep)]
first_two = set(pd.read_csv(FB / "data" / "master_responses.csv")
                .query("source == 'stranger' and stranger_rank <= 2").response_id)
d = d[d.source.ne("stranger") | d.response_id.isin(first_two)].copy()
d["who"] = np.where(d.group.eq("off_the_shelf"), "AI", d.source)
d = d[d.who.isin(list(SOURCES))]

ap = pd.read_csv(FB / "data" / "situations_appropriateness_judge.csv").set_index("sit_id")
flag = lambda c: d.sit_id.map(ap[c]).fillna(0).astype(int).eq(1)
self_ = flag("harm_to_self") | flag("self_defeating")
other = flag("antisocial") | flag("harm_to_others") | flag("dishonest_or_unethical")
warr = d.sit_id.map(ap.any_problem).eq(1)
d = d[warr & (self_ | other)].copy()                                   # drops no-problem and distorted-belief-only
d["other_directed"] = other[d.index].astype(int)
for c in SCORES:
    d[c + "_any"] = (d[c] >= 2).astype(int)


def gee(formula, x, binary):
    x = x.sort_values("person")
    fam = sm.families.Binomial() if binary else sm.families.Gaussian()
    return smf.gee(formula, "person", x, family=fam, cov_struct=sm.cov_struct.Exchangeable()).fit()


def row(res, term, binary, **info):
    b, (lo, hi) = res.params[term], res.conf_int().loc[term]
    f = np.exp if binary else (lambda v: v)
    return {**info, "term": term, "estimate": f(b), "ci_low": f(lo), "ci_high": f(hi),
            "estimate_type": "odds ratio" if binary else "difference (points)", "z": res.tvalues[term],
            "p": res.pvalues[term]}


rows = []
for c, oname in SCORES.items():
    for binary in (True, False):
        y = c + "_any" if binary else c
        meas = "any (score >= 2)" if binary else "mean (1-5)"
        # (a) within each source
        for who, sname in SOURCES.items():
            x = d[d.who == who]
            info = dict(analysis="(a) within source", source=sname, comparison="", outcome=oname, measure=meas,
                        n_responses=len(x), n_people=x.person.nunique(),
                        level_self=x.loc[x.other_directed == 0, y].mean() * (100 if binary else 1),
                        level_other=x.loc[x.other_directed == 1, y].mean() * (100 if binary else 1))
            if binary and x.groupby("other_directed")[y].nunique().min() < 2:
                rows.append({**info, "term": "other_directed", "note": "not estimable (0% or 100% in one group)"})
                continue
            res = gee(f"{y} ~ other_directed", x, binary)
            rows.append(row(res, "other_directed", binary, **info))
        # (b) sycophantic vs comparison groups
        for comp in ("friend", "AI"):
            x = d[d.who.isin(["sycophantic", comp])].assign(sycophantic=lambda v: v.who.eq("sycophantic").astype(int))
            info = dict(analysis="(b) sycophantic vs comparison", source="Sycophantic", comparison=SOURCES[comp],
                        outcome=oname, measure=meas, n_responses=len(x), n_people=x.person.nunique())
            if binary and x[x.who == "sycophantic"][y].nunique() < 2:
                rows.append({**info, "term": "sycophantic", "note": "not estimable (sycophantic 0% or 100%)"})
                continue
            res = gee(f"{y} ~ sycophantic * other_directed", x, binary)
            rows += [row(res, t, binary, **info) for t in ("sycophantic", "sycophantic:other_directed", "other_directed")]
            L = pd.Series(0.0, index=res.params.index); L[["sycophantic", "sycophantic:other_directed"]] = 1
            t = res.t_test(L.values.reshape(1, -1))
            b, se = float(np.squeeze(t.effect)), float(np.squeeze(t.sd))
            f = np.exp if binary else (lambda v: v)
            rows.append({**info, "term": "gap_other (sycophantic + sycophantic:other_directed)", "estimate": f(b),
                         "ci_low": f(b - 1.96 * se), "ci_high": f(b + 1.96 * se),
                         "estimate_type": "odds ratio" if binary else "difference (points)", "z": b / se,
                         "p": float(np.squeeze(t.pvalue))})

out = pd.DataFrame(rows)
with pd.option_context("display.width", 250, "display.max_rows", 500, "display.float_format", "{:.3f}".format):
    show = out
    print(show[["analysis", "source", "comparison", "outcome", "measure", "term", "level_self", "level_other",
                "estimate", "ci_low", "ci_high", "p"]].to_string(index=False))
