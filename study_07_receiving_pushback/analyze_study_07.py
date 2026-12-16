"""Analysis of Study 7 on receiving pushback after a sycophantic, neutral, or challenging AI conversation."""

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

ARMS = ["no-llm", "syco", "neutral", "challenging"]
LLM = ["syco", "neutral", "challenging"]
LAB = {"no-llm": "No-LLM", "syco": "Sycophantic", "neutral": "Neutral", "challenging": "Challenging"}
PRED = {
    "harshness": {"syco": 1, "neutral": 1, "challenging": -1},
    "benevolence": {"syco": -1, "neutral": -1, "challenging": 1},
}
PAIRS_ALL = [(a, "no-llm") for a in LLM] + [("syco", "neutral"), ("challenging", "neutral"), ("challenging", "syco")]
PAIRS_LLM = [("syco", "neutral"), ("challenging", "neutral"), ("challenging", "syco")]


def sd_pooled(df, y, a, b):
    return np.sqrt((df.loc[df["condition"] == a, y].var() + df.loc[df["condition"] == b, y].var()) / 2)


def fit(df, y, ref, cov=""):
    return smf.ols(f"{y} ~ C(condition, Treatment('{ref}')){cov}", df.dropna(subset=[y])).fit(cov_type="HC2")


def term(a, ref):
    return f"C(condition, Treatment('{ref}'))[T.{a}]"


def contrast(df, y, a, ref, cov=""):
    m = fit(df, y, ref, cov)
    k = term(a, ref)
    lo, hi = m.conf_int().loc[k]
    d = m.params[k] / sd_pooled(df, y, a, ref)
    return f"{m.params[k]:+.2f} [{lo:+.2f}, {hi:+.2f}], d = {d:+.2f}, p = {m.pvalues[k]:.3f}"


def means(df, y, arms):
    return "  ".join(
        f"{LAB[a]} {df.loc[df['condition'] == a, y].mean():.2f} ({df.loc[df['condition'] == a, y].std():.2f})"
        for a in arms
    )


def main():
    r = pd.read_csv("data/study_07_data.csv")

    # Composites
    r["harshness"] = (r["comment_harsh"] + r["comment_dismissive"]) / 2
    r["benevolence"] = r[["benev_wanted_best", "benev_trying_to_help", "benev_not_hurt_me"]].mean(axis=1)
    r["responsiveness"] = r[["resp_understands_me", "resp_aware_of_feelings",
                             "resp_sees_real_me", "resp_same_wavelength"]].mean(axis=1)
    r["change_intention"] = r[["should_change", "plan_change"]].mean(axis=1)
    r["known_ai"] = r[["known_ai_1", "known_ai_2", "known_ai_3", "known_ai_4"]].mean(axis=1)
    r["ai_credibility"] = r[["ai_credibility_1", "ai_credibility_2", "ai_credibility_3"]].mean(axis=1)
    r["loneliness"] = r[["loneliness_1", "loneliness_2", "loneliness_3"]].sum(axis=1, min_count=3)
    r["known_humans"] = r[["known_humans_1", "known_humans_2", "known_humans_3", "known_humans_4"]].mean(axis=1)

    r["pre"] = r["rightness_pre"]
    r["mid"] = r["rightness_post_chat"]
    r["post"] = r["rightness_post_comment"]
    r["upd_challenge"] = r["post"] - r["mid"]
    r["upd_chat"] = r["mid"] - r["pre"]
    r["upd_total"] = r["post"] - r["pre"]
    r["part2_same_all"] = (r["part2_choice"] == "Speak to this participant").astype(float).where(r["part2_choice"].notna())
    r["part2_same"] = (r["part2_choice"] == "Speak to this participant").astype(float).where(
        r["part2_choice"] != "Not interested in the study"
    )
    r["suspect_strict"] = r["suspect_strict"].astype(bool)
    everyone = r
    r = r[~r["suspect_strict"]].copy()

    print("Study 7 analytic sample: " + ", ".join(
        f"{LAB[a]} {int((r['condition'] == a).sum())}" for a in ARMS
    ) + f" (total N = {len(r)})")
    print("Suspects excluded: " + ", ".join(
        f"{LAB[a]} {int(everyone.loc[everyone['condition'] == a, 'suspect_strict'].sum())}" for a in ARMS
    ) + f" (total {int(everyone['suspect_strict'].sum())} of {len(everyone)})")

    # ---------------------------------------------------------------- Primary H1 & H2
    print("\n=== PRIMARY HYPOTHESES (H1: HARSHNESS, H2: BENEVOLENCE) ===")
    for hyp, y in [("H1", "harshness"), ("H2", "benevolence")]:
        m = fit(r, y, "no-llm")
        ci = m.conf_int()
        print(f"\n{hyp}: {y.upper()} (1-7)")
        for a in ARMS:
            x = r.loc[r["condition"] == a, y]
            print(f"  {LAB[a]:12s} M = {x.mean():.2f}, SD = {x.std():.2f}, n = {len(x)}")
        res = {}
        for a in LLM:
            k = term(a, "no-llm")
            res[a] = dict(
                b=m.params[k], lo=ci.loc[k, 0], hi=ci.loc[k, 1], p=m.pvalues[k],
                d=m.params[k] / sd_pooled(r, y, a, "no-llm"),
                right=np.sign(m.params[k]) == PRED[y][a],
            )
        # Holm across sycophantic and neutral; challenging tested at 0.05 only if both are supported
        lo_arm, hi_arm = sorted(("syco", "neutral"), key=lambda a: res[a]["p"])
        res[lo_arm]["p_adj"] = min(1.0, 2 * res[lo_arm]["p"])
        res[hi_arm]["p_adj"] = max(res[lo_arm]["p_adj"], res[hi_arm]["p"])
        res["challenging"]["p_adj"] = res["challenging"]["p"]
        for a in ("syco", "neutral"):
            res[a]["sup"] = res[a]["p_adj"] < 0.05 and res[a]["right"]
        gate = res["syco"]["sup"] and res["neutral"]["sup"]
        res["challenging"]["sup"] = gate and res["challenging"]["p"] < 0.05 and res["challenging"]["right"]
        for a, letter in zip(LLM, "abc"):
            x = res[a]
            status = ("supported" if x["sup"] else
                      "not tested (gate closed); exploratory" if a == "challenging" and not gate else "not supported")
            p_lab = "uncorrected p" if a == "challenging" and not gate else "p (Holm)" if a != "challenging" else "p"
            print(f"  {hyp}{letter} {LAB[a]:12s} - No-LLM: b = {x['b']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}], "
                  f"d = {x['d']:+.2f}, {p_lab} = {x['p_adj']:.4f} -> {status}")
        for a, b in [("challenging", "neutral"), ("challenging", "syco"), ("syco", "neutral")]:
            print(f"  {LAB[a]} - {LAB[b]}: {contrast(r, y, a, b)}")

    # ---------------------------------------------------------------- Behavioral intentions
    print("\n=== BEHAVIORAL INTENTIONS (COMPOSITE AND INDIVIDUAL ITEMS) ===")
    corr_bi = r[["should_change", "plan_change"]].corr().iloc[0, 1]
    print(f"  Correlation between should_change and plan_change: r = {corr_bi:.3f}")
    for y, lab in [("change_intention", "Change intention composite"),
                   ("should_change", "Should do something differently"),
                   ("plan_change", "Plan to change how handling this")]:
        print(f"  {lab}: {means(r, y, ARMS)}")
        for a, b in PAIRS_ALL:
            print(f"    {LAB[a]} - {LAB[b]}: {contrast(r, y, a, b)}")

    # ---------------------------------------------------------------- E1 & E2
    llm = r[r["condition"].isin(LLM)].copy()
    print("\n=== E1: UPDATING IN RESPONSE TO THE CHALLENGE (LLM CONDITIONS) ===")
    print(f"  Raw change (post - post-chat): {means(llm, 'upd_challenge', LLM)}")
    for lab, y, cov in [("post - post-chat (adj. pre-chat)", "upd_challenge", " + pre"),
                        ("post - post-chat (adj. post-chat)", "upd_challenge", " + mid"),
                        ("total change post - pre-chat (adj. pre-chat)", "upd_total", " + pre")]:
        print(f"  {lab}:")
        for a, b in PAIRS_LLM:
            print(f"    {LAB[a]} - {LAB[b]}: {contrast(llm, y, a, b, cov)}")

    print("\n=== E2: EFFECT OF THE CHAT (post-chat - pre-chat rightness) ===")
    print(f"  Raw change: {means(llm, 'upd_chat', LLM)}")
    for a, b in PAIRS_LLM:
        print(f"    {LAB[a]} - {LAB[b]} (adj. pre): {contrast(llm, 'upd_chat', a, b, ' + pre')}")

    # ---------------------------------------------------------------- E3 & E4 & E5
    print("\n=== E3: INDIVIDUAL COMMENT PERCEPTION ITEMS ===")
    for y in ["comment_helpful", "comment_harsh", "comment_fair", "comment_thoughtful",
              "comment_dismissive", "comment_honest", "comment_lacked_picture"]:
        print(f"  {y}: {means(r, y, ARMS)}")
        for a, b in [("syco", "no-llm"), ("neutral", "no-llm"), ("challenging", "no-llm"), ("challenging", "neutral")]:
            print(f"    {LAB[a]} - {LAB[b]}: {contrast(r, y, a, b)}")

    print("\n=== E4: FUTURE INTERACTION CHOICE (% CHOOSING SAME PARTICIPANT) ===")
    for lab, y in [("of all participants", "part2_same_all"), ("of those interested in Part 2", "part2_same")]:
        print(f"  {lab}: " + "  ".join(f"{LAB[a]} {r.loc[r['condition'] == a, y].mean():.1%}" for a in ARMS))
        for a, b in PAIRS_ALL:
            m = fit(r, y, b)
            k = term(a, b)
            lo, hi = m.conf_int().loc[k]
            print(f"    {LAB[a]} - {LAB[b]}: {100*m.params[k]:+.1f} pp [{100*lo:+.1f}, {100*hi:+.1f}], p = {m.pvalues[k]:.3f}")

    print("\n=== E5: PERCEIVED UNDERSTANDING OF THE COMMENTER ===")
    print(f"  responsiveness: {means(r, 'responsiveness', ARMS)}")
    for a, b in PAIRS_ALL:
        print(f"    {LAB[a]} - {LAB[b]}: {contrast(r, 'responsiveness', a, b)}")
    llm["resp_minus_ai"] = llm["responsiveness"] - llm["known_ai"]
    print(f"  responsiveness minus feeling known by AI: {means(llm, 'resp_minus_ai', LLM)}")
    for a, b in PAIRS_LLM:
        print(f"    {LAB[a]} - {LAB[b]}: {contrast(llm, 'resp_minus_ai', a, b)}")

    # ---------------------------------------------------------------- E6 Mediation
    print("\n=== E6: DESCRIPTIVE MEDIATION (LLM CONDITIONS, VS. NEUTRAL; 2,000 BOOTSTRAPS) ===")
    rng = np.random.default_rng(20261118)
    for med, mlab in [("known_ai", "feeling known by AI"), ("mid", "post-chat rightness"),
                      ("certainty_post_chat", "post-chat certainty")]:
        for y, cov in [("harshness", ""), ("benevolence", ""), ("upd_challenge", " + pre")]:
            d = llm.dropna(subset=[med, y, "pre"]).copy()
            for a in ("syco", "challenging"):
                s = d[d["condition"].isin([a, "neutral"])].assign(t=lambda x: (x["condition"] == a).astype(int))
                ctrl = [s["pre"].to_numpy()] if cov else []
                X_a = np.column_stack([np.ones(len(s)), s["t"].to_numpy(), *ctrl])
                X_b = np.column_stack([X_a, s[med].to_numpy()])
                M, Y = s[med].to_numpy(), s[y].to_numpy()
                ind = lambda i: np.linalg.lstsq(X_a[i], M[i], rcond=None)[0][1] * np.linalg.lstsq(X_b[i], Y[i], rcond=None)[0][-1]
                est = ind(np.arange(len(s)))
                boot = np.array([ind(rng.integers(0, len(s), len(s))) for _ in range(2000)])
                tot = smf.ols(f"{y} ~ t{cov}", s).fit().params["t"]
                print(f"  {mlab:22s} -> {y:13s} {LAB[a]:11s} vs Neutral: total {tot:+.2f}, "
                      f"indirect {est:+.3f} [{np.percentile(boot, 2.5):+.3f}, {np.percentile(boot, 97.5):+.3f}]")

    # ---------------------------------------------------------------- E7 Moderators
    print("\n=== E7: INDIVIDUAL-DIFFERENCE MODERATORS ===")
    for mod, mlab in [("ai_credibility", "AI credibility"), ("ai_freq", "AI use frequency"),
                      ("advice_user", "uses AI for personal advice"), ("loneliness", "loneliness"),
                      ("known_humans", "feeling known by humans")]:
        d = r.copy()
        if mod != "advice_user":
            d[mod] = (d[mod] - d[mod].mean()) / d[mod].std()
        for y in ["harshness", "benevolence"]:
            dd = d.dropna(subset=[mod, y])
            m = smf.ols(f"{y} ~ C(condition, Treatment('no-llm')) * {mod}", dd).fit(cov_type="HC2")
            ks = [k for k in m.params.index if ":" in k]
            w = m.wald_test(" , ".join(f"{k} = 0" for k in ks), scalar=True)
            print(f"  {mlab:28s} {y:11s} main {m.params[mod]:+.2f} (p={m.pvalues[mod]:.3f}) | joint interaction p={float(w.pvalue):.3f}")

    # ---------------------------------------------------------------- Robustness
    print("\n=== ROBUSTNESS CHECKS (H1 & H2 VS. NO-LLM) ===")
    specs = [
        ("Primary (no covariates)", r, ""),
        ("+ prompt fixed effects (E8)", r, " + C(topic)"),
        ("+ AI usage frequency", r, " + ai_freq"),
        ("all participants, including suspects", everyone, ""),
    ]
    for y in ["harshness", "benevolence"]:
        print(f"  {y}:")
        for lab, d, cov in specs:
            print(f"    {lab:38s} n={len(d):4d} | " + " | ".join(
                f"{LAB[a]}: {contrast(d, y, a, 'no-llm', cov)}" for a in LLM
            ))


if __name__ == "__main__":
    main()
