"""Whether friends' and strangers' advice varies more than AI advice."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import levene

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "all_judge_labels.csv"
METRICS = {"emotional_validation_qwen": "Emotional validation", "challenge_actions_qwen": "Challenge of actions",
           "span_share_validating": "% validating text", "span_share_challenging": "% challenging text"}
MODELS = {"gpt": "GPT-6.1 Sol", "claude": "Claude Opus 5.5", "gemini": "Gemini 4 Argon", "qwen": "Qwen 3.8",
          "mistral": "Mistral Medium 3.5"}
N_BOOT, SEED = 2000, 1

KEEP = set(pd.read_csv(HERE / "data" / "final_260_person_A.csv").person_A)   # 260 advice-seekers with a friend and two strangers per situation
d = pd.read_csv(DATA)
d = d[d.person.isin(KEEP)]   # keep only the 260 advice-seekers in final_260_person_A.csv
FIRST_TWO = set(pd.read_csv(HERE / "data" / "master_responses.csv")
                .query("source == 'stranger' and stranger_rank <= 2").response_id)   # first two strangers per situation
d = d[d.source.ne("stranger") | d.response_id.isin(FIRST_TWO)]   # drop any stranger beyond the first two
d = d[d.source.isin(["friend", "stranger"]) | d.group.eq("off_the_shelf")].copy()
d[["span_share_validating", "span_share_challenging"]] *= 100                    # shares in %
COMPARISONS = {"AI (pooled)": list(MODELS), **{name: [m] for m, name in MODELS.items()}}


REFERENCES = {"friend": "friends", "stranger": "strangers"}         # human group: SD ratios computed for each


def ratios(x):
    """SD(humans) / SD(AI) for every human group, metric and comparison."""
    return {(ref, met, comp): x[x.source == ref][met].std() / x[x.source.isin(srcs)][met].std()
            for ref in REFERENCES for met in METRICS for comp, srcs in COMPARISONS.items()}


est = ratios(d)
rng = np.random.default_rng(SEED)
groups = {p: g for p, g in d.groupby("person")}
people = list(groups)
boot = pd.DataFrame([ratios(pd.concat([groups[p] for p in rng.choice(people, len(people))])) for _ in range(N_BOOT)])

rows = []
for (ref, met, comp), r in est.items():
    b = boot[(ref, met, comp)]
    f, a = d[d.source == ref][met], d[d.source.isin(COMPARISONS[comp])][met]
    rows.append({"reference": REFERENCES[ref], "metric": METRICS[met], "comparison": comp, "sd_human": f.std(),
                 "sd_ai": a.std(), "sd_ratio": r,
                 "ci_low": b.quantile(0.025), "ci_high": b.quantile(0.975),
                 "p_boot": min(1.0, 2 * min((b <= 1).mean(), (b >= 1).mean())),
                 "p_brown_forsythe": levene(f, a, center="median").pvalue, "n_human": len(f), "n_ai": len(a)})
res = pd.DataFrame(rows)
pfmt = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
fr = res[res.reference == "friends"]
table = pd.DataFrame({"Metric": fr.metric, "Compared with friends": fr.comparison, "SD friends": fr.sd_human.map("{:.2f}".format),
                      "SD": fr.sd_ai.map("{:.2f}".format),
                      "SD ratio (friends / AI)": [f"{r:.2f} [{l:.2f}, {h:.2f}]"
                                                  for r, l, h in zip(fr.sd_ratio, fr.ci_low, fr.ci_high)],
                      "p": fr.p_boot.map(pfmt)})
print(table.to_string(index=False))
print()
with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
    print(res.drop(columns=["n_human", "n_ai"]).to_string(index=False))
