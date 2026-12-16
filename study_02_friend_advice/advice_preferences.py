"""How much advice-seekers value five qualities in the person giving them advice."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "master_situations.csv"
SCALE = {"Not at all": 1, "Very little": 2, "A little": 3, "A moderate amount": 4, "Quite a bit": 5, "A lot": 6,
         "A great deal": 7}
ITEMS = {"a_values_empathy": "Listening with empathy", "a_values_practical": "Giving practical suggestions",
         "a_values_objective": "Being objective", "a_values_think_through": "Helping me think through decisions",
         "a_values_relate_own_experience": "Relating my problem to their own experiences"}
N_BOOT, SEED = 2000, 1

KEEP = set(pd.read_csv(HERE / "data" / "final_260_person_A.csv").person_A)   # 260 advice-seekers with a friend and two strangers per situation
d = pd.read_csv(DATA)
d = d[d.person_A.isin(KEEP)]   # keep only the 260 advice-seekers in final_260_person_A.csv
assert (d.groupby("person_A")[list(ITEMS)].nunique() <= 1).all().all()   # same answer in both of a person's rows
people = d.drop_duplicates("person_A")[list(ITEMS)].apply(lambda c: c.map(SCALE))
assert people.notna().all().all()
high = (people >= 6) * 100                                           # 'A lot' or 'A great deal'

rng = np.random.default_rng(SEED)
boot = pd.DataFrame([people.iloc[rng.integers(0, len(people), len(people))].mean() for _ in range(N_BOOT)])
lo, hi = boot.quantile(0.025), boot.quantile(0.975)

order = people.mean().sort_values(ascending=False).index                # highest-valued first
table = pd.DataFrame({"What advice-seekers value": [ITEMS[c] for c in order],
                      "Mean (1-7)": [f"{people[c].mean():.2f} [{lo[c]:.2f}, {hi[c]:.2f}]" for c in order],
                      "% a lot or a great deal": [f"{high[c].mean():.1f}" for c in order]})
print(table.to_string(index=False))
print(f"\nN = {len(people)}")
