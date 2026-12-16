"""Agreement between human raters and judge models on validating and challenging spans."""
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                                                    # noqa: E402
import pandas as pd                                                   # noqa: E402
from scipy.stats import pearsonr                                      # noqa: E402
from agreement import N_BOOT, SEED, ci, kappa                         # noqa: E402
from vdata import MODELS, RATER1, RATER2, span_pairs                  # noqa: E402

LABELS = {1: "validating", 2: "challenging"}
PANELS = {"Human vs human": [(RATER1, RATER2)],
          "Human vs judge model": [(r, m) for r in (RATER1, RATER2) for m in MODELS],
          "Judge model vs judge model": list(combinations(MODELS, 2))}
P = span_pairs()


def stats(pairs):
    """pairs: list of (labels a, labels b) per text."""
    a, b = np.concatenate([x for x, _ in pairs]), np.concatenate([y for _, y in pairs])
    out = {"kappa": kappa(a, b)}
    for k, name in LABELS.items():
        tp = ((a == k) & (b == k)).sum()
        out[f"f1_{name}"] = 2 * tp / max((a == k).sum() + (b == k).sum(), 1)
        out[f"r_{name}"] = pearsonr([(x == k).mean() for x, _ in pairs], [(y == k).mean() for _, y in pairs])[0]
        out[f"pct_{name}_a"] = np.mean([(x == k).mean() for x, _ in pairs]) * 100
        out[f"pct_{name}_b"] = np.mean([(y == k).mean() for _, y in pairs]) * 100
    return out


rows = []
rng = np.random.default_rng(SEED)
for panel, comps in PANELS.items():
    for a, b in comps:
        pairs = [(p[a], p[b]) for p in P if p[a] is not None and p[b] is not None]
        est = stats(pairs)
        boot = pd.DataFrame([stats([pairs[i] for i in rng.integers(0, len(pairs), len(pairs))]) for _ in range(N_BOOT)])
        rows.append({"panel": panel, "first": MODELS.get(a, a), "second": MODELS.get(b, b), "n_texts": len(pairs),
                     **{k: v for k, v in est.items()},
                     **{f"{k}_low": boot[k].quantile(0.025) for k in est}, **{f"{k}_high": boot[k].quantile(0.975) for k in est}})
res = pd.DataFrame(rows)
aligned = {MODELS[m]: sum(p[m] is not None for p in P) for m in MODELS}

c = lambda r, k: ci(r[k], r[f"{k}_low"], r[f"{k}_high"])
tab = pd.DataFrame([{"Panel": r.panel, "Comparison": f"{r['first']} vs {r['second']}", "Texts": r.n_texts,
                     "kappa (characters)": c(r, "kappa"), "F1 validating": c(r, "f1_validating"),
                     "F1 challenging": c(r, "f1_challenging"), "r % validating": c(r, "r_validating"),
                     "r % challenging": c(r, "r_challenging")}
                    for _, r in res.iterrows()])
print(f"{len(P)} texts, {sum(p['n_chars'] for p in P):,} characters; aligned:", aligned)
print(tab.to_string(index=False))
print()
with pd.option_context("display.width", 250, "display.float_format", "{:.2f}".format):
    print(res[["first", "second", "n_texts", "kappa", "f1_validating", "f1_challenging", "r_validating", "r_challenging",
               "pct_challenging_a", "pct_challenging_b"]].to_string(index=False))
