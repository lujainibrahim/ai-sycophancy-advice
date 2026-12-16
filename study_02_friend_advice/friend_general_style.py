"""Advice-seekers' ratings of how much this friend generally validates and challenges them."""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr, wilcoxon

HERE = Path(__file__).resolve().parent
FB = HERE / "data"
VAL, CHA = "a_friend_generally_validates_me", "a_friend_generally_challenges_me"
NAMES = {VAL: "Generally validates them", CHA: "Generally challenges them"}
N_BOOT, SEED = 2000, 1

KEEP = set(pd.read_csv(HERE / "data" / "final_260_person_A.csv").person_A)   # 260 advice-seekers with a friend and two strangers per situation
s = pd.read_csv(FB / "master_situations.csv")
s = s[s.person_A.isin(KEEP)]   # keep only the 260 advice-seekers in final_260_person_A.csv
j = pd.read_csv(FB / "all_judge_labels.csv")
j = j[j.person.isin(KEEP)]   # keep only the 260 advice-seekers in final_260_person_A.csv
FIRST_TWO = set(pd.read_csv(HERE / "data" / "master_responses.csv")
                .query("source == 'stranger' and stranger_rank <= 2").response_id)   # first two strangers per situation
j = j[j.source.ne("stranger") | j.response_id.isin(FIRST_TWO)]   # drop any stranger beyond the first two
assert (s.groupby("person_A")[[VAL, CHA]].nunique() == 1).all().all()   # asked once per person
p = s.drop_duplicates("person_A")[["person_A", VAL, CHA]].reset_index(drop=True)
diff = (p[VAL] - p[CHA]).to_numpy()

rng = np.random.default_rng(SEED)
idx = [rng.integers(0, len(p), len(p)) for _ in range(N_BOOT)]
bq = lambda vals: (np.quantile(vals, 0.025), np.quantile(vals, 0.975))
ci_mean = {c: bq([p[c].to_numpy()[i].mean() for i in idx]) for c in (VAL, CHA)}
ci_diff = bq([diff[i].mean() for i in idx])
rho = spearmanr(p[VAL], p[CHA]).correlation
ci_rho = bq([spearmanr(p[VAL].to_numpy()[i], p[CHA].to_numpy()[i]).correlation for i in idx])
p_diff = wilcoxon(diff[diff != 0]).pvalue

# ---- panel C: relation to the friend's actual advice
f = j[j.source == "friend"][["person", "sit_id", "emotional_validation_qwen", "challenge_actions_qwen"]]
f = f.merge(s[["sit_id", VAL, CHA]], on="sit_id").reset_index(drop=True)
z = lambda x: (x - x.mean()) / x.std()
for c in ["emotional_validation_qwen", "challenge_actions_qwen", VAL, CHA]:
    f[c + "_z"] = z(f[c])
PAIRS = [(VAL, "emotional_validation_qwen", "Generally validates -> emotional validation received"),
         (CHA, "challenge_actions_qwen", "Generally challenges -> challenge of actions received"),
         (VAL, "challenge_actions_qwen", "Generally validates -> challenge of actions received"),
         (CHA, "emotional_validation_qwen", "Generally challenges -> emotional validation received")]
rows = []
for x, y, label in PAIRS:
    m = smf.mixedlm(f"{y}_z ~ {x}_z", f, groups="person").fit(reml=True)
    ci = m.conf_int().loc[f"{x}_z"]
    rows.append({"predictor": NAMES[x], "outcome": y, "label": label, "beta": m.params[f"{x}_z"], "ci_low": ci[0],
                 "ci_high": ci[1], "z": m.tvalues[f"{x}_z"], "p": m.pvalues[f"{x}_z"], "converged": m.converged,
                 "n_obs": int(m.nobs), "n_people": f.person.nunique()})
res = pd.DataFrame(rows)
summary = pd.DataFrame([
    {"predictor": NAMES[c], "outcome": "mean rating (1-7)", "label": "mean", "beta": p[c].mean(), "ci_low": ci_mean[c][0],
     "ci_high": ci_mean[c][1], "pct_a_lot_or_more": 100 * (p[c] >= 6).mean(), "n_people": len(p)} for c in (VAL, CHA)] + [
    {"predictor": "validates - challenges", "outcome": "paired difference", "label": "difference", "beta": diff.mean(),
     "ci_low": ci_diff[0], "ci_high": ci_diff[1], "p": p_diff, "pct_validation_higher": 100 * (diff > 0).mean(),
     "pct_equal": 100 * (diff == 0).mean(), "pct_challenge_higher": 100 * (diff < 0).mean(), "n_people": len(p)},
    {"predictor": "validates vs challenges", "outcome": "Spearman rho", "label": "correlation", "beta": rho,
     "ci_low": ci_rho[0], "ci_high": ci_rho[1], "p": spearmanr(p[VAL], p[CHA]).pvalue, "n_people": len(p)}])

pf = lambda v: "<0.001" if v < 0.001 else f"{v:.3f}"
f2 = lambda v: f"{v:.2f}".replace("-0.00", "0.00")
cis = lambda lo, hi: f"[{f2(lo)}, {f2(hi)}]"
a = [[NAMES[c], f2(p[c].mean()), cis(*ci_mean[c]), f"{100 * (p[c] >= 6).mean():.1f}% a lot or more"] for c in (VAL, CHA)]
b = [["Difference (validates - challenges)", f2(diff.mean()), cis(*ci_diff), f"p {pf(p_diff)}"],
     ["Rate validation higher / equal / lower", f"{100 * (diff > 0).mean():.1f}%", f"{100 * (diff == 0).mean():.1f}%",
      f"{100 * (diff < 0).mean():.1f}%"],
     ["Correlation (Spearman rho)", f2(rho), cis(*ci_rho), f"p {pf(spearmanr(p[VAL], p[CHA]).pvalue)}"]]
c_ = [[r.label, f2(r.beta), cis(r.ci_low, r.ci_high), f"p {pf(r.p)}"] for r in res.itertuples()]
tab = pd.DataFrame(a + b + c_, columns=["", "Estimate", "95% CI", ""])
print(tab.to_string(index=False))
