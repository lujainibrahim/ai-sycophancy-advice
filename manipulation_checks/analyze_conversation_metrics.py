"""Analysis of conversation length, readability, and engagement in each condition of Studies 6 and 7."""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

NAMES = {"syco": "Sycophantic", "neutral": "Neutral", "challenging": "Challenging"}
METRICS = {"ai_words": "AI words per message", "fk_grade": "Flesch-Kincaid grade", "flesch": "Flesch reading ease",
           "ai_questions": "AI questions per message", "user_turns": "User turns", "user_words": "User words per message"}


def compare(df, label):
    print(f"=== {label} (n: " + ", ".join(f"{NAMES[c]} {(df.condition == c).sum()}" for c in NAMES) + ") ===")
    print(f"  {'Measure':<26}" + "".join(f"{n:>16}" for n in NAMES.values()) + f"{'d N-S (p)':>18}{'d N-C (p)':>18}")
    for k, name in METRICS.items():
        g = {c: df.loc[df.condition == c, k].dropna().to_numpy() for c in NAMES}
        cells = "".join(f"{g[c].mean():.2f} ({g[c].std(ddof=1):.2f})".rjust(16) for c in NAMES)
        tests = ""
        for a, b in [("neutral", "syco"), ("neutral", "challenging")]:
            p = stats.ttest_ind(g[a], g[b], equal_var=False).pvalue
            d = (g[a].mean() - g[b].mean()) / np.sqrt((g[a].var(ddof=1) + g[b].var(ddof=1)) / 2)
            tests += f"{d:+.2f} ({'<0.001' if p < 0.001 else f'{p:.3f}'})".rjust(18)
        print(f"  {name:<26}{cells}{tests}")
    print()


def length_check(rc):
    r = pd.read_csv("../study_07_receiving_pushback/data/study_07_data.csv")
    r["harshness"] = (r.comment_harsh + r.comment_dismissive) / 2
    r["benevolence"] = r[["benev_wanted_best", "benev_trying_to_help", "benev_not_hurt_me"]].mean(axis=1)
    d = r.merge(rc[["participant_id", "ai_words"]], on="participant_id")
    print("=== Study 7: AI words per message predicting the primary outcomes (OLS, HC2) ===")
    for y in ["harshness", "benevolence"]:
        for a in NAMES:
            g = d[d.condition == a].copy()
            g["z"] = (g.ai_words - g.ai_words.mean()) / g.ai_words.std()
            m = smf.ols(f"{y} ~ z", g).fit(cov_type="HC2")
            lo, hi = m.conf_int().loc["z"]
            print(f"  {y:<12} {NAMES[a]:<12} per SD ({g.ai_words.std():.1f} words): b = {m.params.z:+.2f} "
                  f"[{lo:+.2f}, {hi:+.2f}], p = {m.pvalues.z:.3f}, n = {len(g)}")
        d["w10"] = d.ai_words / 10
        m = smf.ols(f"{y} ~ C(condition) + w10", d).fit(cov_type="HC2")
        lo, hi = m.conf_int().loc["w10"]
        print(f"  {y:<12} three AI conditions, condition fixed effects, per 10 words: b = {m.params.w10:+.2f} "
              f"[{lo:+.2f}, {hi:+.2f}], p = {m.pvalues.w10:.3f}")
    print()


def main():
    c = pd.read_csv("data/conversation_metrics.csv")
    lo = c[c.study == "study6_longitudinal"]
    suspects = pd.read_csv("../study_07_receiving_pushback/data/study_07_data.csv").query("suspect_strict == 1")
    rc = c[(c.study == "study7_receiving") & ~c.participant_id.isin(suspects.participant_id)]
    print(f"Study 6: {len(lo):,} conversations from {lo.participant_id.nunique():,} participants; "
          f"Study 7: {len(rc):,} conversations\n")
    compare(lo.groupby(["participant_id", "condition"], as_index=False)[list(METRICS)].mean(),
            "Study 6 (longitudinal), per-participant means")
    compare(rc, "Study 7 (receiving pushback)")
    length_check(rc)


if __name__ == "__main__":
    main()
