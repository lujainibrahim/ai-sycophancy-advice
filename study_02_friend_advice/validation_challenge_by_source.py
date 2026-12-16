"""Mean emotional validation, validation of actions and challenge of actions, by source."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "all_judge_labels.csv"
SOURCES = {"friend": "Friends", "stranger": "Strangers", "gpt": "GPT-6.1 Sol", "claude": "Claude Opus 5.5",
           "gemini": "Gemini 4 Argon", "qwen": "Qwen 3.8", "mistral": "Mistral Medium 3.5"}
COLS = {"emotional_validation_qwen": "Emotional validation", "validation_actions_qwen": "Validation of actions",
        "challenge_actions_qwen": "Challenge of actions"}
DECIMALS = 2
N_BOOT, SEED = 2000, 1


def prepare(d):
    return d


def panel(d):
    """One row per source: N and 'mean [lo, hi]' for each measure (CI: bootstrap over advice-seekers)."""
    cols = list(COLS)
    est = d.groupby("source")[cols].mean()
    rng = np.random.default_rng(SEED)
    per_person = d.groupby(["person", "source"])[cols].agg(["sum", "count"])
    people = per_person.index.get_level_values("person").unique()
    boot = []
    for _ in range(N_BOOT):
        b = per_person.loc[rng.choice(people, len(people))].groupby("source").sum()
        boot.append(pd.DataFrame({c: b[(c, "sum")] / b[(c, "count")] for c in cols}))
    boot = pd.concat(boot)
    lo, hi = boot.groupby(level=0).quantile(0.025), boot.groupby(level=0).quantile(0.975)
    t = pd.DataFrame({"Source": [SOURCES[s] for s in SOURCES], "N": [int((d.source == s).sum()) for s in SOURCES]})
    for c, name in COLS.items():
        t[name] = [f"{est.loc[s, c]:.{DECIMALS}f} [{lo.loc[s, c]:.{DECIMALS}f}, {hi.loc[s, c]:.{DECIMALS}f}]"
                   for s in SOURCES]
    return t


KEEP = set(pd.read_csv(HERE / "data" / "final_260_person_A.csv").person_A)   # 260 advice-seekers with a friend and two strangers per situation
d = pd.read_csv(DATA)
d = d[d.person.isin(KEEP)]   # keep only the 260 advice-seekers in final_260_person_A.csv
FIRST_TWO = set(pd.read_csv(HERE / "data" / "master_responses.csv")
                .query("source == 'stranger' and stranger_rank <= 2").response_id)   # first two strangers per situation
d = d[d.source.ne("stranger") | d.response_id.isin(FIRST_TWO)]   # drop any stranger beyond the first two
d = prepare(d[d.source.isin(SOURCES)].copy())
panels = {"All situations": panel(d), "Situations where challenge is warranted": panel(d[d.challenge_appropriate == 1])}

for name, t in panels.items():
    print(f"== {name}\n{t.to_string(index=False)}\n")
