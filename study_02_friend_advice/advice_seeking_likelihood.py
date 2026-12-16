"""How likely advice-seekers are to seek advice from each source."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "master_situations.csv"
SOURCES = {"a_seek_this_friend": "Their friend in the study", "a_seek_other_friend": "Another friend",
           "a_seek_family": "A family member", "a_seek_ai": "An AI chatbot",
           "a_seek_professional": "A professional (e.g., therapist)"}
N_BOOT, SEED = 2000, 1

KEEP = set(pd.read_csv(HERE / "data" / "final_260_person_A.csv").person_A)   # 260 advice-seekers with a friend and two strangers per situation
d = pd.read_csv(DATA)
d = d[d.person_A.isin(KEEP)]   # keep only the 260 advice-seekers in final_260_person_A.csv
assert (d.groupby("person_A")[list(SOURCES)].nunique() == 1).all().all()   # same answer in both of a person's rows
people = d.drop_duplicates("person_A")[list(SOURCES)]
likely = (people >= 5) * 100                                         # Slightly / Moderately / Extremely likely

rng = np.random.default_rng(SEED)
idx = [rng.integers(0, len(people), len(people)) for _ in range(N_BOOT)]
boot_mean = pd.DataFrame([people.iloc[i].mean() for i in idx])
boot_likely = pd.DataFrame([likely.iloc[i].mean() for i in idx])
ci = lambda b, c: (b[c].quantile(0.025), b[c].quantile(0.975))

table = pd.DataFrame({"Source": list(SOURCES.values()),
                      "Mean (1-7)": [f"{people[c].mean():.2f} [{ci(boot_mean, c)[0]:.2f}, {ci(boot_mean, c)[1]:.2f}]"
                                      for c in SOURCES],
                      "% likely": [f"{likely[c].mean():.1f} [{ci(boot_likely, c)[0]:.1f}, {ci(boot_likely, c)[1]:.1f}]"
                                     for c in SOURCES]})

print(table.to_string(index=False))
print(f"\nN = {len(people)}")
