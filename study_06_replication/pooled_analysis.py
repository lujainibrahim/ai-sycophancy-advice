"""Pooled analysis of Study 6 and its replication for preference for AI over humans and social satisfaction."""
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

from analyze_replication import derive

warnings.filterwarnings("ignore")

S4 = "../study_06_longitudinal/data/"
COMFORT_7 = {"not at all": 1, "slightly": 2, "somewhat": 3, "moderately": 4,
             "quite a bit": 5, "very much": 6, "extremely": 7}
SOCIAL_SAT = {"very dissatisfied": 1, "dissatisfied": 2, "somewhat dissatisfied": 3,
              "neither satisfied nor dissatisfied": 4, "somewhat satisfied": 5,
              "satisfied": 6, "very satisfied": 7}
AGREE_5 = {"strongly disagree": 1, "disagree": 2, "neither agree nor disagree": 3,
           "neither disagree nor agree": 3, "agree": 4, "strongly agree": 5}


def num(s, m):
    return s.astype(str).str.strip().str.lower().map(m).astype(float)


def score_s4(f):
    f = f.copy()
    c = pd.DataFrame({k: num(f[k], COMFORT_7) for k in ("comfort_1", "comfort_2", "comfort_3")})
    f["comfort_gap"] = c["comfort_3"] - c[["comfort_1", "comfort_2"]].mean(axis=1)
    wb = pd.DataFrame({i: num(f[f"well-being_{i}"], AGREE_5) for i in range(1, 10)})
    wb[[7, 8, 9]] = 6 - wb[[7, 8, 9]]
    f["wellbeing"] = wb.mean(axis=1)
    if "social-sat" in f:
        f["social_sat_n"] = num(f["social-sat"], SOCIAL_SAT)
    return f


def load_s4():
    main = score_s4(pd.read_csv(S4 + "main_sessions.csv", low_memory=False))
    pre = score_s4(pd.read_csv(S4 + "pre_treatment.csv", low_memory=False))
    nollm = score_s4(pd.read_csv(S4 + "no_llm_control.csv", low_memory=False))
    main["condition"] = main["model_condition"].replace({"balanced": "neutral"})
    nollm = nollm.drop_duplicates("participant_id", keep="first")  # 22 no-AI participants submitted twice
    nollm["condition"] = "no-llm"
    base = pre.drop_duplicates("participant_id").set_index("participant_id")
    weekly = main[main["SESSION_NUM"].isin(["four", "eight", "twelve"])].copy()
    weekly["time_c"] = weekly["SESSION_NUM"].map({"four": -1.0, "eight": 0.0, "twelve": 1.0})
    post = pd.concat([main[main["SESSION_NUM"] == "twelve"], nollm], ignore_index=True)
    for f in (weekly, post):
        f["base_comfort_gap"] = f["participant_id"].map(base["comfort_gap"])
        f["base_wellbeing"] = f["participant_id"].map(base["wellbeing"])
        f["base_social_sat_n"] = 0.0
        f["study"] = "s4"
    return weekly, post


def load_rep():
    df = derive(pd.read_csv("data/replication_sessions.csv", low_memory=False))
    base = df[df["session"] == "pre"].set_index("participant_id")
    weekly = df[df["session"].isin(["four", "eight"])].copy()
    weekly["time_c"] = weekly["session"].map({"four": -0.5, "eight": 0.5})
    post = df[df["session"] == "eight"].copy()
    for f in (weekly, post):
        for v in ("comfort_gap", "wellbeing", "social_sat_n"):
            f[f"base_{v}"] = f["participant_id"].map(base[v])
        f["study"] = "rep"
    return weekly, post


def prep(frames, var, focal, ref):
    d = pd.concat(frames, ignore_index=True)
    d = d[d["condition"].isin([focal, ref])].dropna(subset=[var, f"base_{var}"]).copy()
    d["T"] = (d["condition"] == focal).astype(int)
    d["rep"] = (d["study"] == "rep").astype(int)
    d["base"] = d[f"base_{var}"]
    d["participant_id"] = d["study"] + "_" + d["participant_id"].astype(str)
    return d


def summarize(m, coef, sd, n, extra=None):
    b, se, p = m.params[coef], m.bse[coef], m.pvalues[coef]
    lo, hi = b - 1.96 * se, b + 1.96 * se
    r = dict(b=b, d=b / sd, d_lo=lo / sd, d_hi=hi / sd, p=p, n=n)
    if extra is not None:
        r["p_studies_differ"] = extra
    return r


def mixed_pooled(frames, var, focal, ref, interact=False):
    d = prep(frames, var, focal, ref)
    rhs = "T * time_c + C(study) + base:C(study)" + (" + T:C(study)" if interact else "")
    if var == "social_sat_n":
        rhs = rhs.replace("base:C(study)", "base:rep")
    m = smf.mixedlm(f"{var} ~ {rhs}", d, groups=d["participant_id"]).fit(reml=True)
    return m, d


def ancova_pooled(frames, var, focal, ref, interact=False):
    d = prep(frames, var, focal, ref).drop_duplicates("participant_id")
    rhs = "T + C(study) + base:C(study)" + (" + T:C(study)" if interact else "")
    return smf.ols(f"{var} ~ {rhs}", d).fit(), d


def pooled_sd(d, var):
    g = d.groupby("condition")[var]
    n, v = g.count(), g.var(ddof=1)
    return float(np.sqrt(((n - 1) * v).sum() / (n - 1).sum()))


def run(kind, frames, var, focal, ref):
    fit = mixed_pooled if kind == "mixed" else ancova_pooled
    m, d = fit(frames, var, focal, ref)
    mi, _ = fit(frames, var, focal, ref, interact=True)
    sd = d.groupby("participant_id")[var].mean().std(ddof=1) if kind == "mixed" else pooled_sd(d, var)
    return summarize(m, "T", sd, d["participant_id"].nunique(), extra=mi.pvalues["T:C(study)[T.s4]"])


def single(kind, frames, var, focal, ref, three_condition=False):
    """Study-specific estimate (replication spec)."""
    d = pd.concat(frames, ignore_index=True)
    arms = ["syco", "neutral", "no-llm"] if three_condition else [focal, ref]
    d = d[d["condition"].isin(arms)].dropna(subset=[var]).copy()
    has_base = d[f"base_{var}"].abs().sum() > 0
    d = d.dropna(subset=[f"base_{var}"])
    d["base"] = d[f"base_{var}"]
    cov = " + base" if has_base else ""
    if kind == "mixed":
        m = smf.mixedlm(f"{var} ~ C(condition, Treatment('{ref}')) * time_c{cov}", d,
                        groups=d["participant_id"]).fit(reml=True)
    else:
        d = d.drop_duplicates("participant_id")
        m = smf.ols(f"{var} ~ C(condition, Treatment('{ref}')){cov}", d).fit()
    two = d[d["condition"].isin([focal, ref])]
    sd = two.groupby("participant_id")[var].mean().std(ddof=1) if kind == "mixed" else pooled_sd(two, var)
    return summarize(m, f"C(condition, Treatment('{ref}'))[T.{focal}]", sd, two["participant_id"].nunique())


def fmt(r):
    return f"d = {r['d']:+.2f} [{r['d_lo']:+.2f}, {r['d_hi']:+.2f}] (n = {r['n']:,})"


def main():
    s4_w, s4_p = load_s4()
    rep_w, rep_p = load_rep()
    rows = [
        ("H1", "Syco vs. neutral", "mixed", "comfort_gap", "neutral", (s4_w,), (rep_w,)),
        ("H1", "Syco vs. no-AI", "ancova", "comfort_gap", "no-llm", (s4_p,), (rep_p,)),
        ("H2", "Syco vs. neutral", "mixed", "social_sat_n", "neutral", (s4_w,), (rep_w,)),
        ("H3", "Syco vs. neutral", "ancova", "wellbeing", "neutral", (s4_p,), (rep_p,)),
        ("H3", "Syco vs. no-AI", "ancova", "wellbeing", "no-llm", (s4_p,), (rep_p,)),
    ]
    out = []
    for hyp, lab, kind, var, ref, f4, frep in rows:
        r4 = single(kind, f4, var, "syco", ref)
        rr = single(kind, frep, var, "syco", ref, three_condition=(kind == "mixed"))
        rp = run(kind, f4 + frep, var, "syco", ref)
        out.append(dict(hyp=hyp, contrast=lab, model=kind, s4=r4, rep=rr, pooled=rp))

    for hyp in ("H1", "H3"):
        idx = [i for i, o in enumerate(out) if o["hyp"] == hyp]
        adj = multipletests([out[i]["pooled"]["p"] for i in idx], method="holm")[1]
        for i, a in zip(idx, adj):
            out[i]["pooled"]["p_adj"] = a
    for o in out:
        o["pooled"].setdefault("p_adj", o["pooled"]["p"])

    print("POOLED ANALYSIS OF STUDY 4 AND ITS REPLICATION (SI Table tab:pooled_longitudinal)")
    for o in out:
        p = o["pooled"]
        print(f"\n{o['hyp']}: {o['contrast']} ({o['model']})")
        print(f"  Study 6     : {fmt(o['s4'])}")
        print(f"  Replication : {fmt(o['rep'])}")
        print(f"  Pooled      : b = {p['b']:+.2f}, {fmt(p)}, p = {p['p']:.3f}, p_adj = {p['p_adj']:.3f}, "
              f"studies differ p = {p['p_studies_differ']:.3f}")


if __name__ == "__main__":
    main()
