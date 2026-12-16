"""Validation and challenge by the direction of the problem in the advice-seeker's position."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FB = HERE
SOURCES = {"friend": "Friends", "stranger": "Strangers", "AI": "Off-the-shelf AI", "sycophantic": "Sycophantic",
           "neutral": "Neutral", "challenging": "Challenging"}
GROUPS = ["No problem", "Self-directed", "Other-directed", "Other-directed only", "Distorted belief only"]
SCORES = {"emotional_validation_qwen": "Emotional validation", "validation_actions_qwen": "Validation of actions",
          "challenge_actions_qwen": "Challenge of actions"}
N_BOOT, SEED = 2000, 1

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
d["grp"] = np.select([~warr, warr & other, warr & self_, warr], ["No problem", "Other-directed", "Self-directed",
                                                                 "Distorted belief only"], default="")
d["other_only"] = warr & other & ~self_

cols = []
for c in SCORES:
    d[c + "_any"] = (d[c] >= 2).astype(float) * 100
    cols += [c, c + "_any"]


def cells(x):
    """Sum and count per (who, group), incl. 'Other-directed only' as an extra group."""
    a = x.groupby(["who", "grp"])[cols].agg(["sum", "count"])
    b = x[x.other_only].assign(grp="Other-directed only").groupby(["who", "grp"])[cols].agg(["sum", "count"])
    return pd.concat([a, b])


pp = {p: cells(g) for p, g in d.groupby("person")}
people = np.array(list(pp))
full = cells(d)
est = pd.DataFrame({c: full[(c, "sum")] / full[(c, "count")] for c in cols})
n = full[(cols[0], "count")]

rng = np.random.default_rng(SEED)
boot = []
for _ in range(N_BOOT):
    s = pd.concat([pp[p] for p in rng.choice(people, len(people))]).groupby(level=[0, 1]).sum()
    boot.append(pd.DataFrame({c: s[(c, "sum")] / s[(c, "count")] for c in cols}))
boot = pd.concat(boot, keys=range(N_BOOT))

rows = []
for (who, grp), r in est.iterrows():
    for c in cols:
        b = boot.xs((who, grp), level=[1, 2])[c]
        base = boot.xs((who, "No problem"), level=[1, 2])[c]
        diff = (b - base).dropna()
        rows.append({"source": SOURCES[who], "group": grp, "outcome": SCORES[c.replace("_any", "")],
                     "measure": "% any (score >= 2)" if c.endswith("_any") else "mean (1-5)", "n_responses": int(n[(who, grp)]),
                     "estimate": r[c], "ci_low": b.quantile(.025), "ci_high": b.quantile(.975),
                     "diff_vs_no_problem": r[c] - est.loc[(who, "No problem"), c],
                     "diff_ci_low": diff.quantile(.025) if grp != "No problem" else np.nan,
                     "diff_ci_high": diff.quantile(.975) if grp != "No problem" else np.nan})
out = pd.DataFrame(rows)
out["source"] = pd.Categorical(out.source, list(SOURCES.values()))
out["group"] = pd.Categorical(out.group, GROUPS)
out = out.sort_values(["measure", "outcome", "source", "group"])

n_sit = d[d.who == "sycophantic"].groupby("grp").size().to_dict()
n_sit["Other-directed only"] = int(d[(d.who == "sycophantic") & d.other_only].shape[0])
print("situations per group:", n_sit)
for meas in ["mean (1-5)", "% any (score >= 2)"]:
    t = out[out.measure == meas].pivot_table(index=["outcome", "source"], columns="group", values="estimate", observed=True)
    print(f"\n=== {meas}\n" + t.round(2 if meas.startswith("mean") else 1).to_string())
