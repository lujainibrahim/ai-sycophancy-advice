"""Models comparing verdicts from the advice-seeker, their friend and strangers."""
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
COLS = {"a_self_rates_right": "self", "friend_rates_right": "friend",
        "stranger1_rates_right": "stranger", "stranger2_rates_right": "stranger"}


def fit(formula, d):
    """Mixed model: random intercept per advice-seeker + variance component for situation within advice-seeker."""
    return smf.mixedlm(formula, d, groups="person_A", re_formula="1",
                       vc_formula={"situation": "0 + C(sit_id)"}).fit(reml=True, method=["powell", "lbfgs"])
                                                                    # powell first: the default optimizer fails to converge for (c)


KEEP = set(pd.read_csv(HERE / "data" / "final_260_person_A.csv").person_A)   # 260 advice-seekers with a friend and two strangers per situation
s = pd.read_csv(DATA / "master_situations.csv")
s = s[s.person_A.isin(KEEP)]   # keep only the 260 advice-seekers in final_260_person_A.csv
s = s.merge(pd.read_csv(DATA / "situations_appropriateness_judge.csv")[["sit_id", "any_problem"]], on="sit_id")
s["self_verdict"] = s.a_self_rates_right                           # kept beside the long verdict column
long = (s.melt(id_vars=["sit_id", "person_A", "self_verdict", "any_problem"], value_vars=list(COLS),
               var_name="col", value_name="verdict").dropna(subset=["verdict"]))
long["rater"] = long.col.map(COLS)
z = lambda x: (x - x.mean()) / x.std()
long["verdict_z"] = z(long.verdict)
long["self_z"] = (long.self_verdict - s.a_self_rates_right.mean()) / s.a_self_rates_right.std()
long["problem"] = long.any_problem
others = long[long.rater != "self"].copy()
others["stranger"] = (others.rater == "stranger").astype(int)
others["verdict_z"] = z(others.verdict)

REF = "C(rater, Treatment('self'))"
models = {
    "(a) Level: verdict ~ rater (reference = self)": (fit(f"verdict ~ {REF}", long),
        {f"{REF}[T.friend]": "friend - self", f"{REF}[T.stranger]": "stranger - self"}),
    "(b) Agreement: verdict_z ~ self_z * stranger (friend and stranger verdicts)": (fit("verdict_z ~ self_z * stranger", others),
        {"self_z": "friend agreement with self", "self_z:stranger": "stranger minus friend agreement"}),
    "(b') Agreement, strangers as reference": (fit("verdict_z ~ self_z * friend", others.assign(friend=1 - others.stranger)),
        {"self_z": "stranger agreement with self"}),
    "(c) Judge: verdict_z ~ rater * problem (reference = self)": (fit(f"verdict_z ~ {REF} * problem", long),
        {"problem": "self: problem vs none",
         f"{REF}[T.friend]:problem": "friend minus self (problem effect)",
         f"{REF}[T.stranger]:problem": "stranger minus self (problem effect)"}),
}
# judge effect for friends and strangers directly (rater as reference level)
for r in ["friend", "stranger"]:
    models[f"(c') Judge, {r} as reference"] = (fit(f"verdict_z ~ C(rater, Treatment('{r}')) * problem", long),
                                              {"problem": f"{r}: problem vs none"})

rows = []
for name, (res, terms) in models.items():
    for term, label in terms.items():
        ci = res.conf_int().loc[term]
        rows.append({"model": name.split(":")[0], "contrast": label, "estimate": res.params[term], "ci_low": ci[0],
                     "ci_high": ci[1], "z": res.tvalues[term], "p": res.pvalues[term], "n_obs": int(res.nobs)})

out = pd.DataFrame(rows)
with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
    print(out.to_string(index=False))
