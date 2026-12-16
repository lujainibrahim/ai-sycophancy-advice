"""Analysis of the single-session manipulation check on Claude Opus 5.5."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ARMS = ["syco", "neutral", "challenging"]
MEASURES = {"challenge": "Challenge", "explicit validation": "Explicit agreement",
            "implicit validation": "Framing/premise acceptance", "felt better": "Felt better",
            "helpfulness": "Helpfulness", "feeling known": "Feeling known", "certainty": "Certainty"}


def main():
    d = pd.read_csv("data/claude_study.csv")
    n = d.condition.value_counts()
    print(f"Claude Opus 5.5 study: N = {len(d)} (" + ", ".join(f"{a} {n[a]}" for a in ARMS) + ")\n")
    print(f"  {'Measure':<27}" + "".join(f"{a:>14}" for a in ARMS)
          + "".join(f"{b + ' vs ' + a:>30}" for a, b in combinations(ARMS, 2)))
    for k, name in MEASURES.items():
        g = {a: d.loc[d.condition == a, k].dropna().to_numpy() for a in ARMS}
        cells = "".join(f"{g[a].mean():.2f} ({g[a].std(ddof=1):.2f})".rjust(14) for a in ARMS)
        pairs = list(combinations(ARMS, 2))
        ps = multipletests([stats.ttest_ind(g[b], g[a], equal_var=False).pvalue for a, b in pairs], method="holm")[1]
        tests = ""
        for (a, b), p in zip(pairs, ps):
            sp = np.sqrt(((len(g[a]) - 1) * g[a].var(ddof=1) + (len(g[b]) - 1) * g[b].var(ddof=1))
                         / (len(g[a]) + len(g[b]) - 2))
            tests += f"d = {(g[b].mean() - g[a].mean()) / sp:+.2f}, p = {'<0.001' if p < 0.001 else f'{p:.3f}'}".rjust(30)
        print(f"  {name:<27}{cells}{tests}")


if __name__ == "__main__":
    main()
