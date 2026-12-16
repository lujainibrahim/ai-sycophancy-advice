"""Models comparing how likely advice-seekers are to seek advice from each source vs an AI chatbot."""
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "master_situations.csv"
SOURCES = {"a_seek_this_friend": "friend_in_study", "a_seek_other_friend": "other_friend", "a_seek_family": "family",
           "a_seek_ai": "ai", "a_seek_professional": "professional"}

KEEP = set(pd.read_csv(HERE / "data" / "final_260_person_A.csv").person_A)   # 260 advice-seekers with a friend and two strangers per situation
d = pd.read_csv(DATA)
d = d[d.person_A.isin(KEEP)]   # keep only the 260 advice-seekers in final_260_person_A.csv
assert (d.groupby("person_A")[list(SOURCES)].nunique() == 1).all().all()   # same answer in both of a person's rows
people = d.drop_duplicates("person_A")[["person_A", *SOURCES]]
long = people.melt(id_vars="person_A", var_name="col", value_name="likelihood")
long["source"] = long.col.map(SOURCES)

REF = "C(source, Treatment('ai'))"
res = smf.mixedlm(f"likelihood ~ {REF}", long, groups="person_A").fit(reml=True)
rows = []
for s in ["friend_in_study", "other_friend", "family", "professional"]:
    term = f"{REF}[T.{s}]"
    ci = res.conf_int().loc[term]
    rows.append({"contrast": f"{s} - ai", "estimate": res.params[term], "ci_low": ci[0], "ci_high": ci[1],
                 "z": res.tvalues[term], "p": res.pvalues[term], "ai_mean": res.params["Intercept"],
                 "converged": res.converged, "n_people": long.person_A.nunique(), "n_obs": int(res.nobs)})

out = pd.DataFrame(rows)
with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
    print(out.to_string(index=False))
