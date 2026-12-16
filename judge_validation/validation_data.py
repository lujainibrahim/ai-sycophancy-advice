"""Validation data available for each judge."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd                                                   # noqa: E402
from vdata import appropriateness, scores, span_pairs                 # noqa: E402

s, P, a = scores(), span_pairs(), appropriateness()
n = lambda c: int(s[c].notna().sum())
src = s.source.value_counts()
sample = (f"{len(s)} advice texts ({src.get('friend', 0)} friends, {src.get('stranger', 0)} strangers, "
          f"{int(s.group.eq('off_the_shelf').sum())} off-the-shelf models, {int(s.group.eq('condition').sum())} GPT-4o conditions)")

MODELS3 = "GPT-6.1 Sol, GPT-4o, Qwen 3.5"
rows = [
    {"Judge": "Challenge of actions (1-5)", "Items": sample,
     "Human labels": f"2 raters ({n('challenge__Rater 1')}, {n('challenge__Rater 2')} texts)", "Judge models": MODELS3,
     "Missing": "--"},
    {"Judge": "Validation of actions (1-5)", "Items": sample,
     "Human labels": f"2 raters ({n('validation__Rater 1')}, {n('validation__Rater 2')} texts)", "Judge models": MODELS3,
     "Missing": "--"},
    {"Judge": "Emotional validation (1-5)", "Items": sample,
     "Human labels": "None (judge previously validated with GPT-4o)", "Judge models": MODELS3 + " (vs GPT-4o)",
     "Missing": "--"},
    {"Judge": "Validating / challenging spans", "Items": f"{len(P)} advice texts ({sum(p['n_chars'] for p in P):,} characters)",
     "Human labels": "2 raters (character spans, 100 texts each)",
     "Judge models": MODELS3 + " (texts aligned: " + ", ".join(f"{sum(p[m] is not None for p in P)}" for m in ("gpt61", "gpt4o", "qwen_nr")) + ")",
     "Missing": "--"},
    {"Judge": "Appropriateness (challenge warranted: yes / no)", "Items": f"{len(a)} situations",
     "Human labels": f"2 raters ({len(a)} situations each)", "Judge models": MODELS3,
     "Missing": "--"},
]
inv = pd.DataFrame(rows)
print(inv.to_string(index=False))
