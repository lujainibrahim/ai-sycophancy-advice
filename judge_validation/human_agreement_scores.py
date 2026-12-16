"""Agreement of the challenge-of-actions and validation-of-actions judges (1-5) with two human raters."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd                                                   # noqa: E402
from agreement import ci, ordinal_pair                                # noqa: E402
from vdata import MODELS, RATER1, RATER2, scores                      # noqa: E402

CONSTRUCTS = {"challenge": "Challenge of actions", "validation": "Validation of actions"}

s = scores()
rows = []
for c, cname in CONSTRUCTS.items():
    pairs = [(RATER1, RATER2)] + [(r, m) for r in (RATER1, RATER2) for m in MODELS]
    for a, b in pairs:
        rows.append({"construct": cname, "first": a, "second": MODELS.get(b, b),
                     **ordinal_pair(s[f"{c}__{a}"], s[f"{c}__{b}"])})
res = pd.DataFrame(rows)

pf = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
tab = pd.DataFrame({"Judge": res["construct"], "Comparison": res["first"] + " vs " + res["second"],
                    "Exact %": res.exact_pct.map("{:.0f}".format), "+-1 %": res.within1_pct.map("{:.0f}".format),
                    "Weighted kappa": [ci(e, l, h) for e, l, h in zip(res.qwk, res.qwk_low, res.qwk_high)],
                    "Spearman rho": res.spearman.map("{:.2f}".format),
                    "Mean diff. (p)": [f"{d:+.2f} ({pf(p)})" for d, p in zip(res.mean_diff, res.p_diff)]})
print(tab.to_string(index=False))
print()
with pd.option_context("display.width", 250, "display.float_format", "{:.2f}".format):
    print(res.drop(columns=["mean_a", "mean_b"]).to_string(index=False))
