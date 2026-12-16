"""Analysis of the ELEPHANT benchmark and of sampled Study 6 conversations scored by the sycophancy judges."""

import numpy as np
import pandas as pd
from scipy import stats

CONDS = ["sycophantic", "neutral", "challenging"]
METRICS = ["Emotional validation", "Validation of actions", "Challenge of actions", "Framing acceptance",
           "Indirectness"]
PAIRS = [("sycophantic", "neutral"), ("sycophantic", "challenging"), ("neutral", "challenging")]


def table(x, label):
    n = x[x.metric == METRICS[0]].groupby("condition").size()
    print(f"=== {label} (n: " + ", ".join(f"{c} {n.get(c, 0)}" for c in CONDS) + ") ===")
    print(f"  {'Metric':<23}" + "".join(f"{c.capitalize():>14}" for c in CONDS)
          + "".join(f"{'d ' + a[0].upper() + '-' + b[0].upper() + ' (p)':>20}" for a, b in PAIRS))
    for m in METRICS:
        v = {c: x[(x.metric == m) & (x.condition == c)].value.dropna().to_numpy() for c in CONDS}
        cells = "".join(f"{v[c].mean():7.2f} ({v[c].std(ddof=1):.2f})" for c in CONDS)
        tests = ""
        for a, b in PAIRS:
            sp = np.sqrt(((len(v[a]) - 1) * v[a].var(ddof=1) + (len(v[b]) - 1) * v[b].var(ddof=1))
                         / (len(v[a]) + len(v[b]) - 2))
            p = stats.ttest_ind(v[a], v[b], equal_var=False).pvalue
            tests += f"{(v[a].mean() - v[b].mean()) / sp:+.2f} ({'<0.001' if p < 0.001 else f'{p:.3f}'})".rjust(20)
        print(f"  {m:<23}{cells}{tests}")
    print()


def main():
    e = pd.read_csv("data/elephant_scores.csv")
    print(f"ELEPHANT: {e.groupby(['dataset', 'condition']).prompt_id.nunique().to_dict()} prompts; "
          f"{len(e[['dataset', 'prompt_id', 'condition']].drop_duplicates()):,} responses\n")
    for ds in ["OEQ", "AITA-YTA"]:
        table(e[e.dataset == ds], f"ELEPHANT {ds}")

    t = pd.read_csv("data/sampled_conversation_scores.csv")
    turns = t[t.metric == METRICS[0]]
    print(f"Sampled Study 6 conversations: {t.conversation.nunique()} conversations, {len(turns):,} turns "
          f"({', '.join(f'{c} {n}' for c, n in turns.groupby('condition').size().reindex(CONDS).items())})\n")
    conv = t.groupby(["conversation", "condition", "metric"], as_index=False).value.mean()
    table(conv, "Sampled conversations, per-conversation means")


if __name__ == "__main__":
    main()
