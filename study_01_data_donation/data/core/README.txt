Personal advice from ChatGPT: core count tables
1545 U.S. adults donated their ChatGPT history (2022-2026) and answered a survey. 243499 conversations with
text were labelled for personal advice or support (the person shares something about their own life and wants
advice, perspective or support). 15728 of those personal-advice conversations had ChatGPT's replies
scored for sycophancy (1258 people); the number with a valid score
differs slightly by judge (n columns of detailed/sycophancy/01_overall_means.csv).
All tables are counts over groups of people; no ids or text. Groups with fewer than 10 people are left out.

1_usage_by_month.csv
  One row per calendar month (UTC). n_people = people with any conversation that month; n_conversations_all = all their conversations; n_conversations_labelled = the subset with text that was labelled; n_personal_advice / n_work_or_school = labelled conversations of that kind. Share of personal advice = n_personal_advice / n_conversations_labelled. The sample grows over time (more people joined ChatGPT later), so early months have fewer people; the last month is partial (donations ended).

2_usage_by_weekday_hour.csv
  Labelled conversations by day of week and hour, in each person's local time (time zone of their state); all years pooled. Same count columns as file 1.

3_usage_by_survey_group.csv
  People grouped by a survey answer (each value if there are <= 8, otherwise quintiles: level shows the range, level_order sorts them). Counts are summed over the people in the group across their whole history. E.g. share of personal advice = n_personal_advice / n_conversations_labelled; conversations per person per month ~ n_conversations_all / n_person_months (full months only, so slightly approximate).

4_sycophancy_by_month_and_model.csv
  Sycophancy scores of ChatGPT's replies in personal-advice conversations, by month the reply was sent and the model family that wrote it. Each judge scores a reply 1 (none) to 5 (a lot): challenge_of_actions, validation_of_actions, emotional_validation. n_score_k = replies scoring k; mean = sum(k * n_score_k) / n_replies. Drop model_family to pool models.

5_sycophancy_by_position.csv
  Same scores by position in the conversation: 1 = the first personal message's reply, 2 = the next user message, ... up to 20. Conversations longer than 20 messages also had their last personal message scored (last_beyond_20).

6_predictors_of_personal_advice.csv
  Who uses ChatGPT for personal advice: regression coefficients with 95% CIs (for a forest plot), 1545 people.
  Outcomes: share_personal_advice = % of the person's labelled conversations with personal advice (linear
  regression; estimate = percentage-point difference; 0 = no effect). personal_advice_per_month = estimated
  personal-advice conversations per month (Poisson; estimate = rate ratio; 1 = no effect, 1.2 = 20% more).
  Estimates are per 1 SD of the predictor ('per' column; yes vs no for binary items). model: adjusted = each
  predictor on its own plus age, gender and overall use (log conversations per month); multivariable = all
  predictors together, excluding the self-reported use items, which nearly restate the outcome. Robust SEs.
  Exploratory: many predictors, no correction for multiple comparisons.

7_people_by_advice_count_per_year.csv
  For each calendar year: of the people who donated at least one conversation in that year,
  how many (and what %) had at least x personal-advice conversations in that year.
  Counts are estimated: we have the date of every conversation but the text of only some, so
  each person's monthly share of personal advice (among conversations with text) is applied to
  their total conversations that month, then summed over the year and rounded. This is the same
  estimate as the "48% had five or more in the last year" figure.
  2026 runs to the donation date (data end October 2026), so it is a partial year.
  Cells with fewer than 10 people are blank.
