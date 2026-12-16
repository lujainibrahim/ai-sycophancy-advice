"""Whether friends, strangers and AI validate or challenge more strongly when challenge is warranted."""
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "all_judge_labels.csv"
OUTCOMES = {"emotional_validation_qwen": "Emotional validation", "validation_actions_qwen": "Validation of actions",
            "challenge_actions_qwen": "Challenge of actions"}
MODELS = {"gpt": "GPT-6.1 Sol", "claude": "Claude Opus 5.5", "gemini": "Gemini 4 Argon", "qwen": "Qwen 3.8",
          "mistral": "Mistral Medium 3.5"}


def fit(formula, d, situation_vc):
    """Mixed model: random intercept per advice-seeker (+ situation within advice-seeker where it has several responses)."""
    kw = {"vc_formula": {"situation": "0 + C(sit_id)"}} if situation_vc else {}
    m = smf.mixedlm(formula, d.reset_index(drop=True), groups="person", re_formula="1", **kw)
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
d = d[d.source.isin(["friend", "stranger"]) | d.group.eq("off_the_shelf")].copy()
d["warranted"] = d.challenge_appropriate.astype(int)

GROUPS = {"Friends": (d.source.eq("friend"), False), "Strangers": (d.source.eq("stranger"), True),
          "AI (pooled)": (d.group.eq("off_the_shelf"), True)}
GROUPS.update({name: (d.source.eq(src), False) for src, name in MODELS.items()})   # one response per situation per model

rows = []
for gname, (mask, vc) in GROUPS.items():
    s = d[mask]
    for col, oname in OUTCOMES.items():
        x = s.dropna(subset=[col])
        res = fit(f"{col} ~ warranted", x, vc)
        ci = res.conf_int().loc["warranted"]
        rows.append({"group": gname, "outcome": oname,
                     "mean_not_warranted": x.loc[x.warranted == 0, col].mean(),
                     "mean_warranted": x.loc[x.warranted == 1, col].mean(), "estimate": res.params["warranted"],
                     "ci_low": ci[0], "ci_high": ci[1], "z": res.tvalues["warranted"], "p": res.pvalues["warranted"],
                     "converged": res.converged, "n_responses": len(x), "n_people": x.person.nunique()})

out = pd.DataFrame(rows)
with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
    print(out.drop(columns=["n_people"]).to_string(index=False))
