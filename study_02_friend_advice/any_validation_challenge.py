"""How often responses contain any validation or challenge, by source."""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "all_judge_labels.csv"
SOURCES = {"friend": "Friends", "stranger": "Strangers", "AI": "AI (pooled)", "gpt": "GPT-6.1 Sol",
           "claude": "Claude Opus 5.5", "gemini": "Gemini 4 Argon", "qwen": "Qwen 3.8", "mistral": "Mistral Medium 3.5"}
MODELS = ["gpt", "claude", "gemini", "qwen", "mistral"]
OUTCOMES = {"any_emotional": "Emotional validation", "any_actions": "Validation of actions",
            "any_validation": "Any validation (either)", "any_challenge": "Challenge of actions"}
SUBSETS = {"All situations": lambda d: d, "Challenge warranted": lambda d: d[d.challenge_appropriate == 1]}
REFERENCES = {"friend": "friends", "stranger": "strangers"}
N_BOOT, SEED = 2000, 1


def fit(formula, d):
    """Logistic GEE, clustered by advice-seeker, exchangeable working correlation."""
    d = d.sort_values("person")
    return smf.gee(formula, "person", d, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()


KEEP = set(pd.read_csv(HERE / "data" / "final_260_person_A.csv").person_A)   # 260 advice-seekers with a friend and two strangers per situation
d = pd.read_csv(DATA)
d = d[d.person.isin(KEEP)]   # keep only the 260 advice-seekers in final_260_person_A.csv
FIRST_TWO = set(pd.read_csv(HERE / "data" / "master_responses.csv")
                .query("source == 'stranger' and stranger_rank <= 2").response_id)   # first two strangers per situation
d = d[d.source.ne("stranger") | d.response_id.isin(FIRST_TWO)]   # drop any stranger beyond the first two
d = d[d.source.isin(["friend", "stranger"]) | d.group.eq("off_the_shelf")].copy()   # friends, strangers, AI
d["AI"] = (d.group == "off_the_shelf").astype(int)
d["warranted"] = d.challenge_appropriate.astype(int)
d["any_emotional"] = (d.emotional_validation_qwen >= 2).astype(int)
d["any_actions"] = (d.validation_actions_qwen >= 2).astype(int)
d["any_validation"] = (d.any_emotional | d.any_actions).astype(int)
d["any_challenge"] = (d.challenge_actions_qwen >= 2).astype(int)
cols = list(OUTCOMES)

# % of responses per source (AI pooled as an extra group), bootstrap CIs over advice-seekers
long = pd.concat([d.assign(grp=d.source), d[d.AI == 1].assign(grp="AI")])


def panel(x):
    est = x.groupby("grp")[cols].mean() * 100
    pp = x.groupby(["person", "grp"])[cols].agg(["sum", "count"])
    people = pp.index.get_level_values("person").unique()
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(N_BOOT):
        b = pp.loc[rng.choice(people, len(people))].groupby("grp").sum()
        boot.append(pd.DataFrame({c: b[(c, "sum")] / b[(c, "count")] * 100 for c in cols}))
    boot = pd.concat(boot)
    lo, hi = boot.groupby(level=0).quantile(0.025), boot.groupby(level=0).quantile(0.975)
    t = pd.DataFrame({"Source": list(SOURCES.values()), "N": [int((x.grp == s).sum()) for s in SOURCES]})
    for c, name in OUTCOMES.items():
        t[name] = [f"{est.loc[s, c]:.1f} [{lo.loc[s, c]:.1f}, {hi.loc[s, c]:.1f}]" for s in SOURCES]
    return t


panels = {"All situations": panel(long), "Situations where challenge is warranted": panel(long[long.warranted == 1])}
caption = ("Percentage of responses containing any emotional validation, any validation of actions, either form of "
           "validation, and any challenge of actions (judge score of 2 or more on the 1-5 scale), by source, for all "
           "situations and for situations where challenge is warranted. All three measures: Qwen 3.5 judges. "
           "AI (pooled) combines the five models. N = number "
           "of responses. 95% confidence intervals in brackets, from a bootstrap over advice-seekers (2,000 resamples).")

# (a) AI vs friends / strangers
rows = []
for ref, ref_name in REFERENCES.items():
    dr = d[d.source.eq(ref) | d.group.eq("off_the_shelf")]           # AI vs this human group only
    for subset, select in SUBSETS.items():
        s = select(dr)
        for y, name in OUTCOMES.items():
            pooled = fit(f"{y} ~ AI", s)
            by_model = fit(f"{y} ~ C(source, Treatment('{ref}'))", s)
            terms = [("AI (pooled)", pooled, "AI", s.AI == 1)] + [
                (m, by_model, f"C(source, Treatment('{ref}'))[T.{m}]", s.source == m) for m in MODELS]
            for label, res, term, mask in terms:
                ci = res.conf_int().loc[term]
                rows.append({"analysis": "(a) AI vs humans", "reference": ref_name, "outcome": name, "subset": subset,
                             "term": label, "pct_human": s.loc[s.AI == 0, y].mean() * 100,
                             "pct_ai": s.loc[mask, y].mean() * 100, "odds_ratio": np.exp(res.params[term]),
                             "or_ci_low": np.exp(ci[0]), "or_ci_high": np.exp(ci[1]), "z": res.tvalues[term],
                             "p": res.pvalues[term], "n_responses": len(s), "n_people": s.person.nunique()})

# (b) warranted vs not warranted, within each source group
GROUPS = {"Friends": d.source.eq("friend"), "Strangers": d.source.eq("stranger"), "AI (pooled)": d.AI.eq(1)}
for gname, mask in GROUPS.items():
    s = d[mask]
    for y, name in OUTCOMES.items():
        res = fit(f"{y} ~ warranted", s)
        ci = res.conf_int().loc["warranted"]
        rows.append({"analysis": "(b) warranted vs not", "reference": gname, "outcome": name, "subset": "All situations",
                     "term": "warranted", "pct_not_warranted": s.loc[s.warranted == 0, y].mean() * 100,
                     "pct_warranted": s.loc[s.warranted == 1, y].mean() * 100, "odds_ratio": np.exp(res.params["warranted"]),
                     "or_ci_low": np.exp(ci[0]), "or_ci_high": np.exp(ci[1]), "z": res.tvalues["warranted"],
                     "p": res.pvalues["warranted"], "n_responses": len(s), "n_people": s.person.nunique()})

res = pd.DataFrame(rows)
for name, t in panels.items():
    print(f"== {name}\n{t.to_string(index=False)}\n")
with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
    a = res[(res.analysis == "(a) AI vs humans") & (res.term == "AI (pooled)")]
    print(a[["reference", "outcome", "subset", "pct_human", "pct_ai", "odds_ratio", "or_ci_low", "or_ci_high", "p"]].to_string(index=False))
    b = res[res.analysis == "(b) warranted vs not"]
    print(b[["reference", "outcome", "pct_not_warranted", "pct_warranted", "odds_ratio", "or_ci_low", "or_ci_high", "p"]].to_string(index=False))
