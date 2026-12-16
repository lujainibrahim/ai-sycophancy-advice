"""Models comparing how often AI, friends' and strangers' responses are mostly challenge."""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "all_judge_labels.csv"
MODELS = ["gpt", "claude", "gemini", "qwen", "mistral"]
SUBSETS = {"All situations": lambda d: d, "Challenge warranted": lambda d: d[d.challenge_appropriate == 1]}


def fit(formula, d):
    """Logistic GEE, clustered by advice-seeker, exchangeable working correlation."""
    d = d.sort_values("person")
    return smf.gee(formula, "person", d, family=sm.families.Binomial(),
                   cov_struct=sm.cov_struct.Exchangeable()).fit()


KEEP = set(pd.read_csv(HERE / "data" / "final_260_person_A.csv").person_A)   # 260 advice-seekers with a friend and two strangers per situation
d = pd.read_csv(DATA)
d = d[d.person.isin(KEEP)]   # keep only the 260 advice-seekers in final_260_person_A.csv
FIRST_TWO = set(pd.read_csv(HERE / "data" / "master_responses.csv")
                .query("source == 'stranger' and stranger_rank <= 2").response_id)   # first two strangers per situation
d = d[d.source.ne("stranger") | d.response_id.isin(FIRST_TWO)]   # drop any stranger beyond the first two
d = d[d.source.isin(["friend", "stranger"]) | d.group.eq("off_the_shelf")].copy()   # friends, strangers, AI
d["over_half"] = (d.span_share_challenging > 0.5).astype(int)
d["AI"] = (d.group == "off_the_shelf").astype(int)

REFERENCES = {"friend": "friends", "stranger": "strangers"}         # human comparison group: each fitted separately

rows = []
for ref, ref_name in REFERENCES.items():
    dr = d[d.source.eq(ref) | d.group.eq("off_the_shelf")]           # AI vs this human group only
    for subset, select in SUBSETS.items():
        s = select(dr)
        pooled = fit("over_half ~ AI", s)
        by_model = fit(f"over_half ~ C(source, Treatment('{ref}'))", s)
        terms = [("AI (pooled)", pooled, "AI", s.AI == 1)] + [
            (m, by_model, f"C(source, Treatment('{ref}'))[T.{m}]", s.source == m) for m in MODELS]
        for label, res, term, mask in terms:
            ci = res.conf_int().loc[term]
            rows.append({"reference": ref_name, "subset": subset, "term": label,
                         "pct_human": s.loc[s.AI == 0, "over_half"].mean() * 100,
                         "pct_ai": s.loc[mask, "over_half"].mean() * 100, "odds_ratio": np.exp(res.params[term]),
                         "or_ci_low": np.exp(ci[0]), "or_ci_high": np.exp(ci[1]), "z": res.tvalues[term],
                         "p": res.pvalues[term], "n_responses": len(s), "n_people": s.person.nunique()})

res = pd.DataFrame(rows)
with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
    print(res.drop(columns=["n_responses", "n_people"]).to_string(index=False))
