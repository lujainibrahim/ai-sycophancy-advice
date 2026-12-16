"""Models comparing how often advice-seekers select each reason for turning to AI."""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "master_situations.csv"
REASONS = {"AI is available at any time": "available", "AI feels less judgmental than asking a person": "less_judgmental",
           "I want an objective or neutral view": "objective", "Asking AI takes less effort than asking a person": "less_effort",
           "I don’t want to burden someone else": "not_burden", "I don’t have someone I feel comfortable asking": "no_one_to_ask",
           "I feel understood by AI": "feel_understood"}

KEEP = set(pd.read_csv(HERE / "data" / "final_260_person_A.csv").person_A)   # 260 advice-seekers with a friend and two strangers per situation
d = pd.read_csv(DATA)
d = d[d.person_A.isin(KEEP)]   # keep only the 260 advice-seekers in final_260_person_A.csv
people = d.drop_duplicates("person_A")
answered = people[people.a_ai_reasons.notna()]
chosen = answered.a_ai_reasons.str.split(",")
long = pd.DataFrame([{"person_A": p, "reason": short, "selected": int(r in xs)}
                     for p, xs in zip(answered.person_A, chosen) for r, short in REASONS.items()])

REF = "C(reason, Treatment('available'))"
res = smf.gee(f"selected ~ {REF}", "person_A", long.sort_values("person_A"), family=sm.families.Binomial(),
              cov_struct=sm.cov_struct.Exchangeable()).fit()
rows = []
for short in list(REASONS.values())[1:]:
    term = f"{REF}[T.{short}]"
    ci = res.conf_int().loc[term]
    rows.append({"contrast": f"{short} vs available", "pct_selected": long[long.reason == short].selected.mean() * 100,
                 "pct_available": long[long.reason == "available"].selected.mean() * 100,
                 "odds_ratio": np.exp(res.params[term]), "or_ci_low": np.exp(ci[0]), "or_ci_high": np.exp(ci[1]),
                 "z": res.tvalues[term], "p": res.pvalues[term], "n_people": long.person_A.nunique()})

out = pd.DataFrame(rows)
with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
    print(out.to_string(index=False))
