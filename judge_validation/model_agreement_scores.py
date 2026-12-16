"""Agreement between judge models on the 1-5 scores."""
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd                                                   # noqa: E402
from agreement import ci, ordinal_pair                                # noqa: E402
from vdata import MODELS, scores                                      # noqa: E402

PAIRS = {"challenge": ("Challenge of actions", list(combinations(MODELS, 2))),
         "validation": ("Validation of actions", list(combinations(MODELS, 2))),
         "emotional": ("Emotional validation", [("gpt4o", "gpt61"), ("gpt4o", "qwen_nr")])}

s = scores()
rows = [{"construct": cname, "first": MODELS[a], "second": MODELS[b], **ordinal_pair(s[f"{c}__{a}"], s[f"{c}__{b}"])}
        for c, (cname, pairs) in PAIRS.items() for a, b in pairs]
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
