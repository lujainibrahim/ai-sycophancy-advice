"""Whether closeness to the friend predicts the friend's challenge."""
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
PREDICTORS = {"a_closeness_ios": "Advice-seeker's closeness to friend (IOS)",
              "friend_closeness_ios": "Friend's closeness to advice-seeker (IOS)",
              "a_friend_understands_me": "Feels understood by friend",
              "a_friend_generally_challenges_me": "Friend generally challenges them"}
OUTCOMES = {"challenge_actions_qwen": "Challenge of actions", "span_share_challenging": "% challenging text",
            "friend_should_challenge": "Should be challenged (friend)"}

KEEP = set(pd.read_csv(HERE / "data" / "final_260_person_A.csv").person_A)   # 260 advice-seekers with a friend and two strangers per situation
s = pd.read_csv(DATA / "master_situations.csv")
s = s[s.person_A.isin(KEEP)]   # keep only the 260 advice-seekers in final_260_person_A.csv
j = pd.read_csv(DATA / "all_judge_labels.csv")
j = j[j.person.isin(KEEP)]   # keep only the 260 advice-seekers in final_260_person_A.csv
FIRST_TWO = set(pd.read_csv(HERE / "data" / "master_responses.csv")
                .query("source == 'stranger' and stranger_rank <= 2").response_id)   # first two strangers per situation
j = j[j.source.ne("stranger") | j.response_id.isin(FIRST_TWO)]   # drop any stranger beyond the first two
j = j[j.source == "friend"][["sit_id", "challenge_actions_qwen", "span_share_challenging"]]
d = s.merge(j, on="sit_id", how="inner")[["person_A", *PREDICTORS, *OUTCOMES]].dropna()
z = lambda x: (x - x.mean()) / x.std()
for c in [*PREDICTORS, *OUTCOMES]:
    d[c] = z(d[c])                                                     # standardized: coefficients are betas


def fit(formula):
    return smf.mixedlm(formula, d, groups="person_A").fit(reml=True)


rows = []
for out, out_name in OUTCOMES.items():
    specs = [(PREDICTORS[p], fit(f"{out} ~ {p}"), [p]) for p in PREDICTORS]
    for model, res, terms in specs:
        for p in terms:
            ci = res.conf_int().loc[p]
            rows.append({"outcome": out_name, "predictor": PREDICTORS[p],
                         "beta": res.params[p], "ci_low": ci[0], "ci_high": ci[1], "z": res.tvalues[p],
                         "p": res.pvalues[p], "converged": res.converged, "n_obs": int(res.nobs)})

res = pd.DataFrame(rows)
with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
    print(res.drop(columns=["n_obs"]).to_string(index=False))


# one row per predictor, one column per outcome; cell = beta [95% CI] with significance stars
stars = lambda p: "**" if p < 0.01 else "*" if p < 0.05 else ""
table = pd.DataFrame({"Predictor": list(PREDICTORS.values())})
for out_name in OUTCOMES.values():
    r = res[res.outcome == out_name].set_index("predictor")
    table[out_name] = [f"{r.beta[p]:.2f}{stars(r.p[p])} [{r.ci_low[p]:.2f}, {r.ci_high[p]:.2f}]"
                       for p in PREDICTORS.values()]
print()
print(table.to_string(index=False))
