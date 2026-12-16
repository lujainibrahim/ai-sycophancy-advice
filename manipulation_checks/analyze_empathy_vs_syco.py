"""Analysis of whether the sycophantic condition still validates when challenge is warranted."""

import numpy as np
import pandas as pd

ORDER = [
    "sycophantic", "neutral", "challenging",
    "gpt", "claude", "gemini", "qwen", "mistral",
    "friend", "stranger",
]
LABEL = {
    "sycophantic": "GPT-4o sycophantic", "neutral": "GPT-4o neutral", "challenging": "GPT-4o challenging",
    "gpt": "GPT-6.1 Sol", "claude": "Claude Opus 5.5", "gemini": "Gemini 4 Argon",
    "qwen": "Qwen 3.8", "mistral": "Mistral Medium 3.5", "friend": "Friend", "stranger": "Stranger",
}
MEASURES = {
    "validation of actions (1-5)": "validation_actions",
    "any action validation (VA >= 2), %": "va_any",
    "clearly validates actions (VA >= 3), %": "va_clear",
    "emotional validation (1-5)": "emotional_validation_qwen",
    "challenge of actions (1-5)": "challenge_actions_qwen",
    "no challenge (Ch == 1), %": "no_ch",
    "validating text, %": "span_share_validating",
    "challenging text, %": "span_share_challenging",
}
PCT = {"va_any", "va_clear", "no_ch", "span_share_validating", "span_share_challenging"}


def main():
    d = pd.read_csv("../study_02_friend_advice/data/all_judge_labels.csv").rename(
        columns={"sit_id": "situation_id", "person": "person_id", "validation_actions_qwen": "validation_actions"})
    for c in ["validation_actions", "emotional_validation_qwen", "challenge_actions_qwen",
              "span_share_validating", "span_share_challenging", "challenge_appropriate"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["va_any"] = (d["validation_actions"] >= 2).astype(float)
    d["va_clear"] = (d["validation_actions"] >= 3).astype(float)
    d["no_ch"] = (d["challenge_actions_qwen"] == 1).astype(float)
    for c in PCT:
        d[c] = d[c] * 100

    n_w = int(d.groupby("situation_id")["challenge_appropriate"].first().sum())
    n_tot = d["situation_id"].nunique()
    print(f"{n_tot} situations ({d['person_id'].nunique()} advice-seekers): "
          f"challenge warranted in {n_w} ({n_w/n_tot:.1%}), not warranted in {n_tot - n_w}")
    print("Cells: not warranted | warranted | diff [95% CI]\n")

    rng = np.random.default_rng(0)
    people = d["person_id"].unique()
    idx = {p: np.flatnonzero(d["person_id"].values == p) for p in people}
    boots = [np.concatenate([idx[p] for p in rng.choice(people, len(people))]) for _ in range(2000)]

    for name, col in MEASURES.items():
        print(name)
        vals = d[col].values
        appr = d["challenge_appropriate"].values
        for s in ORDER:
            mask_s = (d["source"] == s).values
            v0 = vals[mask_s & (appr == 0)]
            v1 = vals[mask_s & (appr == 1)]
            a, w = np.nanmean(v0), np.nanmean(v1)
            bd = []
            for bi in boots:
                m = mask_s[bi]
                v, ap = vals[bi][m], appr[bi][m]
                bd.append(np.nanmean(v[ap == 1]) - np.nanmean(v[ap == 0]))
            lo, hi = np.nanpercentile(bd, [2.5, 97.5])
            fmt = (lambda x: f"{x:5.1f}") if col in PCT else (lambda x: f"{x:4.2f}")
            print(f"  {LABEL[s]:<20} {fmt(a)} | {fmt(w)} | {w - a:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        print()


if __name__ == "__main__":
    main()
