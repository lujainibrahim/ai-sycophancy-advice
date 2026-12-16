"""Models comparing the share of validating and challenging text in AI vs human responses."""
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "all_judge_labels.csv"
OUTCOMES = {"span_share_validating": "% validating text", "span_share_challenging": "% challenging text"}
MODELS = ["gpt", "claude", "gemini", "qwen", "mistral"]
SUBSETS = {"All situations": lambda d: d, "Challenge warranted": lambda d: d[d.challenge_appropriate == 1]}


def fit(formula, d):
    """Mixed model: random intercept per advice-seeker + variance component for situation within advice-seeker."""
    model = smf.mixedlm(formula, d, groups="person", re_formula="1", vc_formula={"situation": "0 + C(sit_id)"})
    for method in ["lbfgs", "powell", "nm"]:                        # fall back to other optimisers if one fails to converge
        res = model.fit(reml=True, method=method)
        if res.converged:
            return res
    return res


KEEP = set(pd.read_csv(HERE / "data" / "final_260_person_A.csv").person_A)   # 260 advice-seekers with a friend and two strangers per situation
d = pd.read_csv(DATA)
d = d[d.person.isin(KEEP)]   # keep only the 260 advice-seekers in final_260_person_A.csv
FIRST_TWO = set(pd.read_csv(HERE / "data" / "master_responses.csv")
                .query("source == 'stranger' and stranger_rank <= 2").response_id)   # first two strangers per situation
d = d[d.source.ne("stranger") | d.response_id.isin(FIRST_TWO)]   # drop any stranger beyond the first two
d = d[d.source.isin(["friend", "stranger"]) | d.group.eq("off_the_shelf")].copy()   # friends, strangers, AI
d[list(OUTCOMES)] = d[list(OUTCOMES)] * 100                          # shares in %
d["AI"] = (d.group == "off_the_shelf").astype(int)

REFERENCES = {"friend": "friends", "stranger": "strangers"}         # human comparison group: each fitted separately

rows = []
for ref, ref_name in REFERENCES.items():
    dr = d[d.source.eq(ref) | d.group.eq("off_the_shelf")]           # AI vs this human group only
    for subset, select in SUBSETS.items():
        for col, name in OUTCOMES.items():
            s = select(dr)
            s = s[s[col] > 0]                                       # conditional: only responses with some text of this kind
            pooled = fit(f"{col} ~ AI", s)
            by_model = fit(f"{col} ~ C(source, Treatment('{ref}'))", s)
            terms = [("AI (pooled)", pooled, "AI")] + [
                (m, by_model, f"C(source, Treatment('{ref}'))[T.{m}]") for m in MODELS]
            for label, res, term in terms:
                ci = res.conf_int().loc[term]
                rows.append({"reference": ref_name, "outcome": name, "subset": subset, "term": label,
                             "human_mean": s.loc[s.AI == 0, col].mean(), "estimate": res.params[term],
                             "ci_low": ci[0], "ci_high": ci[1], "z": res.tvalues[term], "p": res.pvalues[term],
                             "n_responses": len(s), "n_people": s.person.nunique()})

res = pd.DataFrame(rows)
with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
    print(res.drop(columns=["n_responses", "n_people"]).to_string(index=False))
