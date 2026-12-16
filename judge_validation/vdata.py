"""Data loaders shared by the judge-validation scripts in this folder."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

RATER1, RATER2 = "Rater 1", "Rater 2"
MODELS = {"gpt61": "GPT-6.1 Sol", "gpt4o": "GPT-4o", "qwen_nr": "Qwen 3.5"}
FILE_KEY = {RATER1: "rater1", RATER2: "rater2", "gpt61": "gpt61_sol", "gpt4o": "gpt4o", "qwen_nr": "qwen35"}


def scores():
    """One row per text: source, group and <construct>__<rater or model> scores (construct: challenge, validation,
    emotional)."""
    t = pd.read_csv(DATA / "texts.csv")[["item_id", "source", "group"]]
    s = pd.read_csv(DATA / "scores.csv")
    s = s.rename(columns={f"{c}_{v}": f"{c}__{k}" for c in ("challenge", "validation", "emotional")
                          for k, v in FILE_KEY.items()})
    return t.merge(s, on="item_id")


def char_labels(n, validating, challenging):
    """Per-character label: 0 = neutral, 1 = validating, 2 = challenging (challenging wins any overlap)."""
    lab = np.zeros(n, dtype=int)
    for s, e in validating:
        lab[s:e] = 1
    for s, e in challenging:
        lab[s:e] = 2
    return lab


def span_pairs():
    """Per text: character labels from each rater and judge model (None where a model's output is not aligned)."""
    t = pd.read_csv(DATA / "texts.csv")
    sp = pd.read_csv(DATA / "spans.csv").set_index(["item_id", "labeller"])
    out = []
    for _, r in t.iterrows():
        n = int(r.n_chars)
        row = {"item_id": r.item_id, "source": r.source, "group": r.group, "n_chars": n}
        for k, v in FILE_KEY.items():
            x = sp.loc[(r.item_id, v)]
            row[k] = (char_labels(n, json.loads(x.validating_spans), json.loads(x.challenging_spans))
                      if x.aligned else None)
        out.append(row)
    return out


def appropriateness():
    """One row per situation: problem__<rater or model> = 1 if challenge is warranted (severity above 1)."""
    d = pd.read_csv(DATA / "appropriateness.csv")
    for k, v in FILE_KEY.items():
        d[f"problem__{k}"] = (d[f"severity_{v}"] > 1).astype(int)
    return d
