"""Reasons advice-seekers give for turning to an AI chatbot for personal advice."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "master_situations.csv"
REASONS = ["AI is available at any time", "AI feels less judgmental than asking a person",
           "I want an objective or neutral view", "Asking AI takes less effort than asking a person",
           "I don’t want to burden someone else", "I don’t have someone I feel comfortable asking",
           "I feel understood by AI", "Other"]
N_BOOT, SEED = 2000, 1

KEEP = set(pd.read_csv(HERE / "data" / "final_260_person_A.csv").person_A)   # 260 advice-seekers with a friend and two strangers per situation
d = pd.read_csv(DATA)
d = d[d.person_A.isin(KEEP)]   # keep only the 260 advice-seekers in final_260_person_A.csv
people = d.drop_duplicates("person_A")                              # the question was asked once per person
n_all = len(people)
answered = people[people.a_ai_reasons.notna()]
picked = pd.DataFrame({r: answered.a_ai_reasons.str.split(",").apply(lambda xs: r in xs) for r in REASONS}) * 100

rng = np.random.default_rng(SEED)
boot = pd.DataFrame([picked.iloc[rng.integers(0, len(picked), len(picked))].mean() for _ in range(N_BOOT)])
lo, hi = boot.quantile(0.025), boot.quantile(0.975)

table = pd.DataFrame({"Reason": [r.replace("’", "'") for r in REASONS],
                      "n": [int(picked[r].sum() / 100) for r in REASONS],
                      "% of advice-seekers": [f"{picked[r].mean():.1f} [{lo[r]:.1f}, {hi[r]:.1f}]" for r in REASONS]})

print(table.to_string(index=False))
print(f"\nAnswered: {len(answered)} of {n_all}")
