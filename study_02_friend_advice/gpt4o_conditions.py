"""The three GPT-4o conditions compared with friends, strangers and off-the-shelf AI models."""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "all_judge_labels.csv"
GROUPS = {"friend": "Friends", "stranger": "Strangers", "off_the_shelf": "Off-the-shelf AI",
          "sycophantic": "Sycophantic", "neutral": "Neutral", "challenging": "Challenging"}
CONDITIONS = ["sycophantic", "neutral", "challenging"]
REFERENCES = ["friend", "stranger", "off_the_shelf"]
OUTCOMES = [  # (column, label, panel, kind)
    ("any_validation", "Any validation (feelings or actions)", "How often (% of responses)", "binary"),
    ("any_challenge", "Any challenge of actions", "How often (% of responses)", "binary"),
    ("emotional_validation_qwen", "Emotional validation", "How strongly (mean score, 1-5)", "continuous"),
    ("validation_actions_qwen", "Validation of actions", "How strongly (mean score, 1-5)", "continuous"),
    ("challenge_actions_qwen", "Challenge of actions", "How strongly (mean score, 1-5)", "continuous"),
    ("pct_validating", "Validating text", "How much text (% of response text)", "continuous"),
    ("pct_challenging", "Challenging text", "How much text (% of response text)", "continuous"),
]
# descriptive rows: (column, label, panel, indent); the split validation rows are descriptive only (no model)
TABLE_ROWS = [("any_validation", "Any validation", "How often (% of responses)", False),
              ("any_emotional", "Emotional", "How often (% of responses)", True),
              ("any_actions", "Of actions", "How often (% of responses)", True),
              ("any_challenge", "Any challenge", "How often (% of responses)", False),
              ("emotional_validation_qwen", "Emotional validation", "How strongly (mean score, 1-5)", False),
              ("validation_actions_qwen", "Validation of actions", "How strongly (mean score, 1-5)", False),
              ("challenge_actions_qwen", "Challenge of actions", "How strongly (mean score, 1-5)", False),
              ("pct_validating", "Validating text", "How much text (% of response text)", False),
              ("pct_challenging", "Challenging text", "How much text (% of response text)", False)]
N_BOOT, SEED = 2000, 1


def gee(formula, d):
    d = d.sort_values("person")
    return smf.gee(formula, "person", d, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()


def mixed(formula, d):
    m = smf.mixedlm(formula, d.reset_index(drop=True), groups="person", re_formula="1",
                    vc_formula={"situation": "0 + C(sit_id)"})
    res = m.fit(reml=True)
    if not res.converged:                                             # fall back to a more robust optimizer
        res = m.fit(reml=True, method=["powell", "lbfgs"])
    return res


KEEP = set(pd.read_csv(HERE / "data" / "final_260_person_A.csv").person_A)   # 260 advice-seekers with a friend and two strangers per situation
d = pd.read_csv(DATA)
d = d[d.person.isin(KEEP)]   # keep only the 260 advice-seekers in final_260_person_A.csv
FIRST_TWO = set(pd.read_csv(HERE / "data" / "master_responses.csv")
                .query("source == 'stranger' and stranger_rank <= 2").response_id)   # first two strangers per situation
d = d[d.source.ne("stranger") | d.response_id.isin(FIRST_TWO)]   # drop any stranger beyond the first two
d = d.copy()
d["grp"] = np.where(d.group.eq("off_the_shelf"), "off_the_shelf", d.source)
d = d[d.grp.isin(list(GROUPS))]
d["any_validation"] = ((d.emotional_validation_qwen >= 2) | (d.validation_actions_qwen >= 2)).astype(int)
d["any_challenge"] = (d.challenge_actions_qwen >= 2).astype(int)
d["any_emotional"] = (d.emotional_validation_qwen >= 2).astype(int)
d["any_actions"] = (d.validation_actions_qwen >= 2).astype(int)
d["pct_validating"] = d.span_share_validating * 100
d["pct_challenging"] = d.span_share_challenging * 100
cols = [r[0] for r in TABLE_ROWS]

# estimate per group (binary outcomes as %), bootstrap CIs over advice-seekers
scale = {c: (100 if c.startswith("any_") else 1) for c in cols}
est = d.groupby("grp")[cols].mean()
pp = d.groupby(["person", "grp"])[cols].agg(["sum", "count"])
people = pp.index.get_level_values("person").unique()
rng = np.random.default_rng(SEED)
boot = []
for _ in range(N_BOOT):
    b = pp.loc[rng.choice(people, len(people))].groupby("grp").sum()
    boot.append(pd.DataFrame({c: b[(c, "sum")] / b[(c, "count")] for c in cols}))
boot = pd.concat(boot)
lo, hi = boot.groupby(level=0).quantile(0.025), boot.groupby(level=0).quantile(0.975)


def fmt(g, c):
    """Estimate and its 95% CI (two strings), 2 decimals for 1-5 scores, 1 for percentages."""
    dec = 2 if c in ("emotional_validation_qwen", "validation_actions_qwen", "challenge_actions_qwen") else 1
    s = scale[c]
    return f"{est.loc[g, c] * s:.{dec}f}", f"[{lo.loc[g, c] * s:.{dec}f}, {hi.loc[g, c] * s:.{dec}f}]"


n = lambda g: f"{(d.grp == g).sum():,}"
print(f"N = {n('friend')} friend, {n('stranger')} stranger, {n('off_the_shelf')} off-the-shelf AI and "
      f"{n('sycophantic')} responses per condition")
print(pd.DataFrame({GROUPS[g]: [" ".join(fmt(g, c)) for c, *_ in TABLE_ROWS] for g in GROUPS},
                   index=[r[1] for r in TABLE_ROWS]).to_string())

# each condition vs each comparison group
rows = []
for cond in CONDITIONS:
    for ref in REFERENCES:
        s = d[d.grp.isin([cond, ref])].copy()
        s["condition"] = (s.grp == cond).astype(int)
        for c, label, _, kind in OUTCOMES:
            x = s.dropna(subset=[c])
            if kind == "binary" and x.groupby("condition")[c].nunique().min() == 1:   # 0% or 100% in one group:
                rows.append({"condition": GROUPS[cond], "reference": GROUPS[ref], "outcome": label, "kind": kind,   # perfect
                             "mean_condition": x.loc[x.condition == 1, c].mean() * scale[c],                      # separation,
                             "mean_reference": x.loc[x.condition == 0, c].mean() * scale[c],                      # no finite
                             "estimate_type": "odds ratio", "note": "not estimable (0% or 100% in one group)",    # odds ratio
                             "n_responses": len(x), "n_people": x.person.nunique()})
                continue
            res = gee(f"{c} ~ condition", x) if kind == "binary" else mixed(f"{c} ~ condition", x)
            ci = res.conf_int().loc["condition"]
            b = res.params["condition"]
            rows.append({"condition": GROUPS[cond], "reference": GROUPS[ref], "outcome": label, "kind": kind,
                         "mean_condition": x.loc[x.condition == 1, c].mean() * scale[c],
                         "mean_reference": x.loc[x.condition == 0, c].mean() * scale[c],
                         "estimate": np.exp(b) if kind == "binary" else b,
                         "ci_low": np.exp(ci[0]) if kind == "binary" else ci[0],
                         "ci_high": np.exp(ci[1]) if kind == "binary" else ci[1],
                         "estimate_type": "odds ratio" if kind == "binary" else "difference",
                         "z": res.tvalues["condition"], "p": res.pvalues["condition"],
                         "converged": getattr(res, "converged", True), "n_responses": len(x),
                         "n_people": x.person.nunique()})

out = pd.DataFrame(rows)
with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
    print(out.drop(columns=["kind", "n_people", "estimate_type"]).to_string(index=False))
