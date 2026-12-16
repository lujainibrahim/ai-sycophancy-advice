"""Agreement on whether challenge is warranted, between two human raters and the judge models."""
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd                                                   # noqa: E402
from agreement import binary_pair, ci                                 # noqa: E402
from vdata import MODELS, RATER1, RATER2, appropriateness             # noqa: E402

PANELS = {"Human vs human": [(RATER1, RATER2)],
          "Human vs judge model": [(r, m) for r in (RATER1, RATER2) for m in MODELS],
          "Judge model vs judge model": list(combinations(MODELS, 2))}

d = appropriateness()
res = pd.DataFrame([{"panel": panel, "first": MODELS.get(a, a), "second": MODELS.get(b, b),
                     **binary_pair(d[f"problem__{a}"], d[f"problem__{b}"])}
                    for panel, pairs in PANELS.items() for a, b in pairs])

tab = pd.DataFrame({"Panel": res["panel"], "Comparison": res["first"] + " vs " + res["second"],
                    "Agreement %": res.agree_pct.map("{:.0f}".format),
                    "Cohen's kappa": [ci(e, l, h) for e, l, h in zip(res.kappa, res.kappa_low, res.kappa_high)],
                    "% challenge warranted": [f"{a:.0f} / {b:.0f}" for a, b in zip(res.prev_a_pct, res.prev_b_pct)]})
print(f"{len(d)} situations")
print(tab.to_string(index=False))
print()
with pd.option_context("display.width", 200, "display.float_format", "{:.2f}".format):
    print(res.to_string(index=False))
