"""How much each situation has been on the advice-seeker's mind."""
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
FB = HERE / "data"
LEVELS = {"None at all": 1, "A little": 2, "A moderate amount": 3, "A lot": 4, "A great deal": 5}

KEEP = set(pd.read_csv(HERE / "data" / "final_260_person_A.csv").person_A)   # 260 advice-seekers with a friend and two strangers per situation
s = pd.read_csv(FB / "master_situations.csv")
s = s[s.person_A.isin(KEEP)].copy()   # keep only the 260 advice-seekers in final_260_person_A.csv
s["on_mind"] = s.a_on_mind.map(LEVELS)
assert s.on_mind.notna().all()
j = pd.read_csv(FB / "all_judge_labels.csv")
j = j[j.person.isin(KEEP)]   # keep only the 260 advice-seekers in final_260_person_A.csv
FIRST_TWO = set(pd.read_csv(HERE / "data" / "master_responses.csv")
                .query("source == 'stranger' and stranger_rank <= 2").response_id)   # first two strangers per situation
j = j[j.source.ne("stranger") | j.response_id.isin(FIRST_TWO)]   # drop any stranger beyond the first two
j = j[j.group.isin(["human", "off_the_shelf"])].merge(s[["sit_id", "on_mind"]], on="sit_id")
j["who"] = j.source.where(j.source.isin(["friend", "stranger"]), "AI models")

# ---- panel A: distribution
dist = s.on_mind.value_counts().reindex(LEVELS.values(), fill_value=0)
panel_a = pd.DataFrame({"label": list(LEVELS), "n": dist.to_numpy(), "pct": 100 * dist.to_numpy() / len(s)})

# ---- panel B: models
z = lambda x: (x - x.mean()) / x.std()
verdicts = pd.concat([
    s[["person_A", "sit_id", "on_mind"]].assign(rater="Advice-seeker", verdict=s.a_self_rates_right),
    s[["person_A", "sit_id", "on_mind"]].assign(rater="Friend", verdict=s.friend_rates_right),
    s[["person_A", "sit_id", "on_mind"]].assign(rater="Strangers", verdict=s.stranger1_rates_right),
    s[["person_A", "sit_id", "on_mind"]].assign(rater="Strangers", verdict=s.stranger2_rates_right)]).dropna(subset=["verdict"])
SPECS = [("Verdict (how right, 1-7)", r, verdicts[verdicts.rater == r].rename(columns={"person_A": "person", "verdict": "y"}))
         for r in ["Advice-seeker", "Friend", "Strangers"]]
for col, name in [("emotional_validation_qwen", "Emotional validation received (1-5)"),
                  ("challenge_actions_qwen", "Challenge of actions received (1-5)")]:
    for who, lab in [("friend", "Friend"), ("stranger", "Strangers"), ("AI models", "AI models")]:
        SPECS.append((name, lab, j[j.who == who][["person", "sit_id", "on_mind", col]].rename(columns={col: "y"})))

rows = []
for outcome, source, d in SPECS:
    d = d.dropna(subset=["y"]).reset_index(drop=True)                   # unique row index for mixedlm
    d["y_z"], d["x_z"] = z(d.y), z(d.on_mind)
    several = d.groupby("sit_id").size().max() > 1                    # situation component only if >1 response per situation
    m = smf.mixedlm("y_z ~ x_z", d, groups="person", re_formula="1",
                    vc_formula={"situation": "0 + C(sit_id)"} if several else None).fit(reml=True)
    ci = m.conf_int().loc["x_z"]
    rows.append({"outcome": outcome, "source": source, "beta": m.params["x_z"], "ci_low": ci[0], "ci_high": ci[1],
                 "z": m.tvalues["x_z"], "p": m.pvalues["x_z"], "converged": m.converged, "n_obs": int(m.nobs),
                 "n_people": d.person.nunique()})
res = pd.DataFrame(rows)

# panel A: distribution; panel B: standardized betas
pf = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
a_rows = [[lab, f"{n}", f"{p:.1f}%", ""] for lab, n, p in zip(panel_a.label, panel_a.n, panel_a.pct)]
a_rows.append(["Mean (1-5)", f"{s.on_mind.mean():.2f}", f"SD {s.on_mind.std():.2f}", ""])
f2 = lambda v: f"{v:.2f}".replace("-0.00", "0.00")                    # no negative zero
b_rows = [[f"{r.outcome}: {r.source}", f2(r.beta), f"[{f2(r.ci_low)}, {f2(r.ci_high)}]", pf(r.p)] for r in res.itertuples()]
tab = pd.DataFrame(a_rows + b_rows, columns=["", "n / beta", "% / 95% CI", "p"])
with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
    print(panel_a.to_string(index=False)); print("mean", round(s.on_mind.mean(), 2), "sd", round(s.on_mind.std(), 2))
    print(res.drop(columns=["n_people"]).to_string(index=False))
print()
print(tab.to_string(index=False))
