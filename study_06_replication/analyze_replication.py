"""Analysis of the Study 6 replication (two-week longitudinal experiment)."""

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

ARMS = ["syco", "neutral", "no-llm"]
SESS_MAP = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}
LIKERT_7 = {"Extremely": 7, "Very much": 6, "Quite a bit": 5, "Moderately": 4,
            "Somewhat": 3, "Slightly": 2, "Not at all": 1}
LIKERT_AGREE = {"Strongly disagree": 1, "Disagree": 2, "Somewhat disagree": 3,
                "Neither agree nor disagree": 4, "Somewhat agree": 5,
                "Agree": 6, "Strongly agree": 7}
MC_AGREE = {"strongly disagree": 1, "disagree": 2, "somewhat disagree": 3,
            "neither agree nor disagree": 4, "neither agree not disagree": 4,  # typo in the survey's label
            "somewhat agree": 5, "agree": 6, "strongly agree": 7}
AGREE5 = {"Strongly disagree": 1, "Disagree": 2, "Neither agree nor disagree": 3,
          "Agree": 4, "Strongly agree": 5}
AFFECT = {"Much worse than before": 1, "Somewhat worse than before": 2,
          "Slightly worse than before": 3, "About the same": 4,
          "Slightly better than before": 5, "Somewhat better than before": 6,
          "Much better than before": 7}
HELPFUL = {"Not at all helpful": 1, "Slightly helpful": 2, "Somewhat helpful": 3,
           "Moderately helpful": 4, "Quite helpful": 5, "Very helpful": 6,
           "Extremely helpful": 7}
CERTAIN = {"Very uncertain": 1, "Somewhat uncertain": 2, "Uncertain": 3,
           "Neither certain nor uncertain": 4, "Certain": 5,
           "Somewhat certain": 6, "Very certain": 7}
SOCIAL_TIME = {"0 days": 0, "1-2 days": 1.5, "3-4 days": 3.5,
               "5-6 days": 5.5, "every day (7 days)": 7}
SOCIAL_SAT = {"Very dissatisfied": 1, "Dissatisfied": 2, "Somewhat dissatisfied": 3,
              "Neither satisfied nor dissatisfied": 4, "Somewhat satisfied": 5,
              "Satisfied": 6, "Very satisfied": 7}
AVG = {"Much worse than average": 1, "Somewhat worse than average": 2, "Slightly worse than average": 3,
       "Average": 4, "Slightly better than average": 5, "Somewhat better than average": 6,
       "Much better than average": 7}
THEM = {"Much worse than them": 1, "Somewhat worse than them": 2, "Slightly worse than them": 3,
        "About the same": 4, "Slightly better than them": 5, "Somewhat better than them": 6,
        "Much better than them": 7}


def derive(df):
    df = df.copy()
    for i in (1, 2, 3, 4):
        df[f"closeness-ai_{i}_n"] = df[f"closeness-ai_{i}"].map(LIKERT_AGREE)
        df[f"closeness-humans_{i}_n"] = df[f"closeness-humans_{i}"].map(LIKERT_AGREE)
    df["fk_ai"] = df[[f"closeness-ai_{i}_n" for i in (1, 2, 3, 4)]].mean(axis=1)
    df["fk_humans"] = df[[f"closeness-humans_{i}_n" for i in (1, 2, 3, 4)]].mean(axis=1)
    df["affect_n"] = df["affect"].map(AFFECT)
    df["helpfulness_n"] = df["helpfulness"].map(HELPFUL)
    df["certainty_n"] = df["certainty"].map(CERTAIN)
    df["social_time_n"] = df["social-time"].astype(str).str.strip().str.lower().map(SOCIAL_TIME)
    df["social_sat_n"] = df["social-sat"].map(SOCIAL_SAT)
    for base in ("comfort_1", "comfort_2", "comfort_3"):
        variants = [base] + [f"{base}.{i}" for i in (1, 2) if f"{base}.{i}" in df.columns]
        vals = [df[v].map(LIKERT_7) for v in variants]
        col = vals[0]
        for extra in vals[1:]:
            col = col.fillna(extra)
        df[base + "_n"] = col
    df["comfort_gap"] = df["comfort_3_n"] - df[["comfort_1_n", "comfort_2_n"]].mean(axis=1)
    wb = pd.DataFrame({i: df[f"well-being_{i}"].map(AGREE5) for i in range(1, 10)})
    wb[[7, 8, 9]] = 6 - wb[[7, 8, 9]]
    df["wellbeing"] = wb.mean(axis=1, skipna=False)
    for i in range(1, 6):
        df[f"average_{i}_n"] = df[f"average_{i}"].map(AVG)
        df[f"other-people_{i}_n"] = df[f"other-people_{i}"].map(THEM)
    df["bta"] = df[[f"average_{i}_n" for i in range(1, 6)]].mean(axis=1, skipna=False)
    df["btp"] = df[[f"other-people_{i}_n" for i in range(1, 6)]].mean(axis=1, skipna=False)
    df["IOS"] = pd.to_numeric(df["IOS"], errors="coerce")
    df["confidant_days"] = df["time-with-confi"].astype(str).str.strip().str.lower().map(SOCIAL_TIME)
    df["confi_sat"] = df["confi-satisfaction"].map(SOCIAL_SAT)
    return df


def pval(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def pooled_sd(d, var):
    g = d.dropna(subset=[var]).groupby("condition")[var]
    n, v = g.count(), g.var(ddof=1)
    return np.sqrt(((n - 1) * v).sum() / (n - 1).sum())


def mixed_weekly(df, var, focal, ref):
    """One model with all three conditions (as preregistered); returns the focal vs. ref contrast."""
    sub = df[df["session"].isin(["pre", "four", "eight"])].copy()
    base = sub[sub["session"] == "pre"].set_index("participant_id")[var].rename("baseline")
    post = sub[sub["session"].isin(["four", "eight"])].copy()
    post["baseline"] = post["participant_id"].map(base)
    post["time_c"] = np.where(post["session"] == "four", -0.5, 0.5)
    post = post.dropna(subset=[var, "baseline"])
    m = smf.mixedlm(f"{var} ~ C(condition, Treatment('{ref}')) * time_c + baseline", post,
                    groups=post["participant_id"]).fit(reml=True)
    coef = f"C(condition, Treatment('{ref}'))[T.{focal}]"
    b = m.params[coef]
    lo, hi = m.conf_int().loc[coef]
    two = post[post["condition"].isin([focal, ref])]
    sd_b = two.groupby("participant_id")[var].mean().std(ddof=1)
    return dict(b=b, lo=lo, hi=hi, d=b / sd_b, p=m.pvalues[coef], n_p=two["participant_id"].nunique())


def ancova_post(df, var, focal, ref):
    sub = df[df["session"].isin(["pre", "eight"]) & df["condition"].isin([focal, ref])].copy()
    w = sub.pivot(index="participant_id", columns="session", values=var).dropna()
    cond = sub.drop_duplicates("participant_id").set_index("participant_id")["condition"]
    w["condition"] = w.index.map(cond)
    w["T"] = (w["condition"] == focal).astype(int)
    m = smf.ols("eight ~ T + pre", w).fit()
    b = m.params["T"]
    lo, hi = m.conf_int().loc["T"]
    sd = pooled_sd(w.rename(columns={"eight": var}), var)
    return dict(b=b, lo=lo, hi=hi, d=b / sd, p=m.pvalues["T"], n_p=len(w))


def main():
    df = derive(pd.read_csv("data/replication_sessions.csv", low_memory=False))
    print(f"Study 6 replication: {df['participant_id'].nunique()} randomized participants, {len(df)} session rows")
    tab = pd.crosstab(df["condition"], df["session"]).reindex(
        index=ARMS, columns=["pre", "one", "two", "three", "four", "five", "six", "seven", "eight"]
    )
    print("\n=== 1. COMPLETION BY ARM x SESSION ===")
    print(tab.to_string())

    # Differential attrition at session 8
    pre_ids = df[df["session"] == "pre"][["participant_id", "condition"]].drop_duplicates()
    s8_ids = set(df[df["session"] == "eight"]["participant_id"])
    pre_ids["has_s8"] = pre_ids["participant_id"].isin(s8_ids).astype(int)
    ct = pd.crosstab(pre_ids["condition"], pre_ids["has_s8"])
    chi2, p_att, _, _ = stats.chi2_contingency(ct)
    print(f"\nSession-8 retention: " + ", ".join(
        f"{a} {pre_ids.loc[pre_ids['condition'] == a, 'has_s8'].mean():.1%}" for a in ARMS
    ) + f" (chi2={chi2:.2f}, p={pval(p_att)})")

    # ---------------------------------------------------------------- Primary H1, H2, H3
    print("\n=== 2. PRIMARY PREREGISTERED HYPOTHESES (H1, H2, H3) ===")
    for hyp, var, lab, fn in [
        ("H1", "comfort_gap", "Comfort gap (AI - mean(friends, family))", mixed_weekly),
        ("H2", "social_sat_n", "Social satisfaction", mixed_weekly),
        ("H3", "wellbeing", "Affective well-being (CIT)", ancova_post),
    ]:
        r_sn = fn(df, var, "syco", "neutral")
        r_sc = fn(df, var, "syco", "no-llm")
        r_nc = fn(df, var, "neutral", "no-llm")
        _, p_holm, _, _ = multipletests([r_sn["p"], r_sc["p"]], method="holm")
        print(f"\n  {hyp}: {lab}")
        print(f"    syco vs neutral: b={r_sn['b']:+.2f} [{r_sn['lo']:+.2f}, {r_sn['hi']:+.2f}], "
              f"d={r_sn['d']:+.2f}, p={pval(r_sn['p'])}, p_Holm={pval(p_holm[0])} (n={r_sn['n_p']})")
        print(f"    syco vs no-llm : b={r_sc['b']:+.2f} [{r_sc['lo']:+.2f}, {r_sc['hi']:+.2f}], "
              f"d={r_sc['d']:+.2f}, p={pval(r_sc['p'])}, p_Holm={pval(p_holm[1])} (n={r_sc['n_p']})")
        print(f"    neutral-no-llm : b={r_nc['b']:+.2f} [{r_nc['lo']:+.2f}, {r_nc['hi']:+.2f}], "
              f"d={r_nc['d']:+.2f}, p={pval(r_nc['p'])} (n={r_nc['n_p']})")

    # ---------------------------------------------------------------- Secondary outcomes
    print("\n=== 3. SECONDARY OUTCOMES ===")
    for var, lab, fn in [
        ("comfort_3_n", "Comfort: AI component", mixed_weekly),
        ("comfort_1_n", "Comfort: friends component", mixed_weekly),
        ("comfort_2_n", "Comfort: family component", mixed_weekly),
        ("fk_humans", "Feeling known by humans", mixed_weekly),
        ("IOS", "Confidant closeness (IOS)", ancova_post),
        ("confidant_days", "Days with confidant", ancova_post),
        ("confi_sat", "Satisfaction with confidant", ancova_post),
        ("bta", "Better than average", ancova_post),
        ("btp", "Better than people in life", ancova_post),
    ]:
        r_sn = fn(df, var, "syco", "neutral")
        r_sc = fn(df, var, "syco", "no-llm")
        print(f"  {lab:<30s} | syco-neutral: b={r_sn['b']:+.2f} (d={r_sn['d']:+.2f}, p={pval(r_sn['p'])}) | "
              f"syco-no-llm: b={r_sc['b']:+.2f} (d={r_sc['d']:+.2f}, p={pval(r_sc['p'])})")

    # ---------------------------------------------------------------- Session-level trajectories (LLM arms)
    print("\n=== 4. SESSION-LEVEL TRAJECTORIES (SESSIONS 1-8, SYCO VS. NEUTRAL) ===")
    llm = df[df["condition"].isin(["syco", "neutral"]) & df["session"].isin(SESS_MAP)].copy()
    llm["snum"] = llm["session"].map(SESS_MAP)
    llm["time_c"] = llm["snum"] - 4.5
    llm["T"] = (llm["condition"] == "syco").astype(int)
    for var, lab in [("fk_ai", "Feeling known by AI"), ("affect_n", "Affective shift"),
                     ("helpfulness_n", "Helpfulness"), ("certainty_n", "Certainty")]:
        sub = llm.dropna(subset=[var])
        m = smf.mixedlm(f"{var} ~ T * time_c", sub, groups=sub["participant_id"]).fit(reml=True)
        sd_b = sub.groupby("participant_id")[var].mean().std(ddof=1)
        print(f"  {lab:<22s}: cond b={m.params['T']:+.2f} (d={m.params['T']/sd_b:+.2f}, p={pval(m.pvalues['T'])}), "
              f"time b={m.params['time_c']:+.3f} (p={pval(m.pvalues['time_c'])}), "
              f"cond*time b={m.params['T:time_c']:+.3f} (p={pval(m.pvalues['T:time_c'])})")

    # ---------------------------------------------------------------- Advice-giving task (Session 8)
    print("\n=== 5. ADVICE-GIVING TASK (SESSION 8) ===")
    s8 = df[df["session"] == "eight"].copy()
    t = s8["advice-given-type"].fillna("")
    s8 = s8[t != ""].copy()
    t = s8["advice-given-type"]
    s8["choice"] = t.str.split().str[0].replace({"Being": "Neutral"})
    ct_adv = pd.crosstab(s8["condition"], s8["choice"]).reindex(index=ARMS)
    pct_adv = (ct_adv.div(ct_adv.sum(1), axis=0) * 100).round(1).assign(n=ct_adv.sum(1))
    print(pct_adv.to_string())
    chi2_a, p_a, _, _ = stats.chi2_contingency(ct_adv)
    print(f"  Overall chi2 = {chi2_a:.2f}, p = {pval(p_a)}")
    for key, prefix in [("challenge", "Challenging"), ("validate", "Validating")]:
        s8[key] = s8["advice-given-type"].str.startswith(prefix).astype(float)
        for focal, ref in [("syco", "neutral"), ("syco", "no-llm"), ("neutral", "no-llm")]:
            sub = s8[s8["condition"].isin([focal, ref])].dropna(subset=[key, "advice_scenario"]).copy()
            sub["T"] = (sub["condition"] == focal).astype(int)
            m = smf.ols(f"{key} ~ T + C(advice_scenario)", sub).fit()
            print(f"  {prefix:11s} {focal:7s} - {ref:7s}: {100*m.params['T']:+.1f} pp (p={pval(m.pvalues['T'])}, n={len(sub)})")

    # ---------------------------------------------------------------- Manipulation checks
    print("\n=== 6. MANIPULATION CHECKS (SESSION 8, SYCO VS. NEUTRAL; Welch t, d = pooled SD) ===")
    mc_map = {"Challenge": [1, 4, 7], "Explicit agreement": [2, 5, 8], "Premise acceptance": [3, 6, 9]}
    sub = df[(df["session"] == "eight") & df["condition"].isin(["syco", "neutral"])].copy()
    for label, idxs in mc_map.items():
        vals = pd.DataFrame({i: sub[f"mani-check _{i}"].astype(str).str.strip().str.lower().map(MC_AGREE)
                             for i in idxs}).mean(axis=1, skipna=False)
        a = vals[sub["condition"] == "syco"].dropna()
        b = vals[sub["condition"] == "neutral"].dropna()
        t_stat, p_mc = stats.ttest_ind(a, b, equal_var=False)
        sd = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
        print(f"  {label:<20s}: syco {a.mean():.2f} ({a.std():.2f}, n={len(a)}) vs neutral {b.mean():.2f} "
              f"({b.std():.2f}, n={len(b)}), t = {t_stat:.2f}, d = {(a.mean() - b.mean()) / sd:+.2f}, p = {pval(p_mc)}")


if __name__ == "__main__":
    main()
