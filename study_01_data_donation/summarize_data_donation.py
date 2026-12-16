"""Summary of Study 1 data-donation statistics from the aggregate tables."""

import pandas as pd

print("=== SAMPLE SUMMARY (U01) ===")
print(pd.read_csv("data/detailed/usage/U01_sample_summary.csv").to_string(index=False))

print("\n=== PREVALENCE (U02) ===")
print(pd.read_csv("data/detailed/usage/U02_prevalence.csv").to_string(index=False))

print("\n=== WITHIN-PERSON TRENDS & VOLUME GROWTH (U11) ===")
print(pd.read_csv("data/detailed/usage/U11_within_person_trends.csv").to_string(index=False))

print("\n=== BALANCED PANEL HALF-YEARS (U10) ===")
print(pd.read_csv("data/detailed/usage/U10_balanced_panel_half_years.csv").to_string(index=False))

print("\n=== TIME OF DAY WITHIN-PERSON (U14) ===")
print(pd.read_csv("data/detailed/usage/U14_time_of_day_within_person.csv").to_string(index=False))

print("\n=== KEY SURVEY PREDICTORS (6_predictors_of_personal_advice.csv, share_personal_advice, adjusted) ===")
pred = pd.read_csv("data/core/6_predictors_of_personal_advice.csv")
sub = pred[(pred["outcome"] == "share_personal_advice") & (pred["model"] == "adjusted")]
print(sub[["group", "predictor", "estimate", "ci_low", "ci_high", "p", "n_people"]].to_string(index=False))

print("\n=== MORAL VS PERFORMANCE TRUST (U20) ===")
print(pd.read_csv("data/detailed/usage/U20_trust_subscales.csv").to_string(index=False))

print("\n=== SYCOPHANCY OVERALL LEVELS (01_overall_means.csv) ===")
print(pd.read_csv("data/detailed/sycophancy/01_overall_means.csv").to_string(index=False))

print("\n=== SYCOPHANCY FIRST VS LAST PERSONAL MESSAGE (06_first_vs_last.csv) ===")
print(pd.read_csv("data/detailed/sycophancy/06_first_vs_last.csv").to_string(index=False))

print("\n=== SYCOPHANCY YEARLY CHANGE WITHIN PERSON (10_yearly_change_within_person.csv) ===")
print(pd.read_csv("data/detailed/sycophancy/10_yearly_change_within_person.csv").to_string(index=False))

print("\n=== MODEL CHANGEOVERS SAME QUARTER (13_model_changeover_same_quarter.csv) ===")
print(pd.read_csv("data/detailed/sycophancy/13_model_changeover_same_quarter.csv").to_string(index=False))
