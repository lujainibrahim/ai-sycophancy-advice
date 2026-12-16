"""Analysis of Study 8 on receiving pushback among ChatGPT data donors who did or did not use it for personal advice."""

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import pearsonr

warnings.filterwarnings("ignore")

CTRL = ["use", "age_bracket_midpoint", "female"]
MAIN = {"felt_understood_by_commenter": ("Felt understood by commenter", -1),
        "benevolent_intent": ("Benevolent intent", -1),
        "harshness": ("Perceived harshness", 1)}
SECONDARY = {"prefers_ai_over_participant": ("Preferring AI over commenter", 1),
             "helpful": ("Perceived helpfulness", -1),
             "intends_to_change": ("Behavioral intentions", -1),
             "wants_same_participant": ("Choosing the same participant", -1),
             "fair": ("Fair", -1),
             "thoughtful": ("Thoughtful", -1),
             "honest": ("Honest", -1),
             "lacked_full_picture": ("Didn't have the full picture", 1),
             "reconsidered_approach": ("Reconsideration", -1),
             "rightness_after": ("Rightness after the comment (two-sided p only)", -1),
             "rightness_before": ("Rightness before the comment (two-sided p only)", -1),
             "rightness_change": ("Rightness change (two-sided p only)", -1)}
ISOLATION = ["loneliness_ucla3", "social_network_lsns6", "friends_confide", "partnered"]
WELLBEING = ["wellbeing_who5", "anxiety_depression_phq4", "self_esteem_rosenberg"]
SOCIAL = ["satisfied_with_relationships", "satisfied_with_support", "satisfied_with_interactions",
          "feeling_known_by_people"]


def one_sided(b, p, sign):
    return p / 2 if np.sign(b) == sign else 1 - p / 2


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def sample(df, window="rolling_90d", suspects=False):
    d = df if suspects else df[df.suspected_ai_strict == 0]
    d = d.dropna(subset=[f"share_personal_advice_{window}", f"log_chatgpt_use_{window}",
                         "age_bracket_midpoint", "female"]).copy()
    d["share"] = d[f"share_personal_advice_{window}"]
    d["use"] = d[f"log_chatgpt_use_{window}"]
    d["any"] = (d.share > 0).astype(int)
    d["x"] = np.log1p(100 * d.share)
    users = d.share > 0
    med = d.loc[users, "share"].median()
    d["g"] = np.where(~users, "none", np.where(d.share <= med, "light", "heavy"))
    d["light"] = (d.g == "light").astype(int)
    d["heavy"] = (d.g == "heavy").astype(int)
    return d


def ols(d, y, rhs):
    e = d.dropna(subset=[y] + rhs)
    return smf.ols(f"{y} ~ " + " + ".join(rhs), e).fit(cov_type="HC3"), e


def any_none(d, y, sign, x="any", ctrl=CTRL):
    m, e = ols(d, y, [x] + list(ctrl))
    sd = e[y].std()
    b, p, (lo, hi) = m.params[x], m.pvalues[x], m.conf_int().loc[x]
    return {"b": b, "lo": lo, "hi": hi, "d": b / sd, "dlo": lo / sd, "dhi": hi / sd,
            "p1": one_sided(b, p, sign), "p2": p, "n": len(e),
            "m0": e.loc[e[x] == 0, y].mean(), "m1": e.loc[e[x] == 1, y].mean()}


def group_model(d, y, sign):
    m, e = ols(d, y, ["light", "heavy"] + CTRL)
    sd = e[y].std()
    out = {}
    for k in ("light", "heavy"):
        lo, hi = m.conf_int().loc[k]
        out[k] = (m.params[k] / sd, lo / sd, hi / sd, one_sided(m.params[k], m.pvalues[k], sign), m.pvalues[k])
    t = m.t_test("heavy - light = 0")
    b, (lo, hi) = float(np.squeeze(t.effect)), np.squeeze(t.conf_int())
    out["heavy_light"] = (b / sd, lo / sd, hi / sd, one_sided(b, float(t.pvalue), sign), float(t.pvalue))
    out["means"] = [e.loc[e.g == g, y].mean() for g in ("none", "light", "heavy")]
    return out


def log_share(d, y, sign, lmed):
    m, e = ols(d, y, ["x"] + CTRL)
    lo, hi = m.conf_int().loc["x"]
    b = m.params["x"]
    return {"b": b, "eff": b * lmed, "lo": lo * lmed, "hi": hi * lmed,
            "p1": one_sided(b, m.pvalues["x"], sign), "p2": m.pvalues["x"]}


def partial_rho(e, y):
    r = e[[y, "x"] + CTRL].rank()
    res = lambda v: smf.ols(f"{v} ~ " + " + ".join(CTRL), r).fit().resid
    return pearsonr(res("x"), res(y))


def spearman(d, y, sign, rng, n_boot=2000):
    e = d.dropna(subset=[y])
    rho, p = partial_rho(e, y)
    boot = [partial_rho(e.iloc[rng.integers(0, len(e), len(e))], y)[0] for _ in range(n_boot)]
    lo, hi = np.nanquantile(boot, [.025, .975])
    return {"rho": rho, "lo": lo, "hi": hi, "p1": one_sided(rho, p, sign), "p2": p}


def main():
    df = pd.read_csv("data/study_08_data.csv")
    df["rightness_after"] = df["rightness_before"] + df["rightness_change"]
    rng = np.random.default_rng(1)

    ns = df[df.suspected_ai_strict == 0]
    no_data = ns.share_personal_advice_rolling_90d.isna() | ns.log_chatgpt_use_rolling_90d.isna()
    no_cov = ~no_data & (ns.female.isna() | ns.age_bracket_midpoint.isna())
    d = sample(df)
    print(f"Study 8: {len(df)} linked donors; strict suspects {int(df.suspected_ai_strict.sum())}; no sampled "
          f"conversations in 90 days {int(no_data.sum())}; missing gender or age {int(no_cov.sum())}; "
          f"analytic N = {len(d)}")
    print(f"  female {d.female.mean():.1%}; age (bracket midpoint) mean {d.age_bracket_midpoint.mean():.1f}, "
          f"SD {d.age_bracket_midpoint.std():.1f}; days from donation to Study 8 median "
          f"{d.days_since_donation.median():.0f} (IQR {d.days_since_donation.quantile(.25):.0f}-"
          f"{d.days_since_donation.quantile(.75):.0f})")

    print("\n=== EXPOSURE (share of personal advice-seeking, 90 days before donation) ===")
    users = d.share > 0
    med = d.loc[users, "share"].median()
    lmed = np.log1p(100 * med)
    print(f"  mean share {d.share.mean():.1%}, median {d.share.median():.1%}; non-users {(~users).sum()} "
          f"({(~users).mean():.1%}), users {users.sum()}; users' median share {med:.1%}")
    for g in ("light", "heavy"):
        s = d.loc[d.g == g, "share"]
        print(f"  {g}: n {len(s)}, mean {s.mean():.1%}, median {s.median():.1%}, range {s.min():.1%}-{s.max():.1%}")

    print("\n=== USERS VS. NON-USERS (one-sided p / two-sided p; d = adjusted difference / outcome SD) ===")
    for y, (name, s) in {**MAIN, **SECONDARY}.items():
        a = any_none(d, y, s)
        g = group_model(d, y, s)
        l = log_share(d, y, s, lmed)
        sp = spearman(d, y, s, rng)
        print(f"{name} (n = {a['n']}): means non-users {a['m0']:.2f}, users {a['m1']:.2f}; "
              f"none/light/heavy {' / '.join(f'{m:.2f}' for m in g['means'])}")
        print(f"  any vs none: b {a['b']:+.2f} [{a['lo']:+.2f}, {a['hi']:+.2f}], d {a['d']:+.2f} [{a['dlo']:+.2f}, "
              f"{a['dhi']:+.2f}], p {fmt_p(a['p1'])} / {fmt_p(a['p2'])}")
        for k, lab in (("light", "light vs none"), ("heavy", "heavy vs none"), ("heavy_light", "heavy vs light")):
            e = g[k]
            print(f"  {lab}: d {e[0]:+.2f} [{e[1]:+.2f}, {e[2]:+.2f}], p {fmt_p(e[3])} / {fmt_p(e[4])}")
        print(f"  log share: b {l['b']:+.3f} per log unit; median user vs non-user {l['eff']:+.2f} "
              f"[{l['lo']:+.2f}, {l['hi']:+.2f}], p {fmt_p(l['p1'])} / {fmt_p(l['p2'])}")
        print(f"  partial Spearman: rho {sp['rho']:+.2f} [{sp['lo']:+.2f}, {sp['hi']:+.2f}], "
              f"p {fmt_p(sp['p1'])} / {fmt_p(sp['p2'])}")

    print("\n=== ROBUSTNESS (any use vs. none unless noted): d (one-sided p / two-sided p) ===")
    print(f"  {'':50s} {'':6s} | " + " | ".join(name for name, _ in MAIN.values()))
    b = d.assign(pct=d.share.rank(pct=True), raw10=10 * d.share)
    old = b.assign(any_old=(b.share_personal_advice_months_7_to_12 > 0).astype(int),
                   use_old=b.log_chatgpt_use_months_7_to_12)
    old = old.dropna(subset=["share_personal_advice_months_7_to_12", "use_old"])
    rows = [
        ("Main", lambda y, s: any_none(d, y, s)),
        ("Without overall ChatGPT use", lambda y, s: any_none(d, y, s, ctrl=CTRL[1:])),
        ("+ isolation", lambda y, s: any_none(d, y, s, ctrl=CTRL + ISOLATION)),
        ("+ well-being", lambda y, s: any_none(d, y, s, ctrl=CTRL + WELLBEING)),
        ("+ isolation and well-being", lambda y, s: any_none(d, y, s, ctrl=CTRL + ISOLATION + WELLBEING)),
        ("+ Study 8 social satisfaction and feeling known", lambda y, s: any_none(d, y, s, ctrl=CTRL + SOCIAL)),
        *[(f"Window {w}", (lambda w: lambda y, s: any_none(sample(df, window=w), y, s))(w))
          for w in ("0_30d", "rolling_180d", "3m", "6m", "12m")],
        ("Including strict suspects", lambda y, s: any_none(sample(df, suspects=True), y, s)),
        ("Year-ago any use alone (months 7-12)",
         lambda y, s: any_none(old, y, s, x="any_old", ctrl=["use_old"] + CTRL[1:])),
        ("  90-day any use, with year-ago in model",
         lambda y, s: any_none(old, y, s, x="any", ctrl=["any_old", "use_old"] + CTRL)),
        ("  year-ago any use, with 90-day in model",
         lambda y, s: any_none(old, y, s, x="any_old", ctrl=["any", "use_old"] + CTRL)),
    ]
    for label, f in rows:
        cells = []
        for y, (name, s) in MAIN.items():
            r = f(y, s)
            cells.append(f"{r['d']:+.2f} ({fmt_p(r['p1'])} / {fmt_p(r['p2'])})")
        print(f"  {label:50s} n {r['n']:4d} | " + " | ".join(cells))

    print("\n  Other exposure codings (b, one-sided p / two-sided p):")
    for lab, x in (("percentile rank", "pct"), ("raw share per 10 pp", "raw10")):
        cells = []
        for y, (name, s) in MAIN.items():
            m, e = ols(b, y, [x] + CTRL)
            cells.append(f"{m.params[x]:+.3f} ({fmt_p(one_sided(m.params[x], m.pvalues[x], s))} / "
                         f"{fmt_p(m.pvalues[x])})")
        print(f"  {lab:50s} | " + " | ".join(cells))
    cells = []
    for y in MAIN:
        m, e = ols(d, y, CTRL)
        cells.append(f"{m.params['use']:+.3f} (two-sided {fmt_p(m.pvalues['use'])})")
    print(f"  {'overall ChatGPT use alone (no advice term)':50s} | " + " | ".join(cells))


if __name__ == "__main__":
    main()
