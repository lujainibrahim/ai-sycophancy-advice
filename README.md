# Data and Analysis Code for paper *AI sycophancy can reshape how people seek and receive advice from others*

This repository contains anonymized, pre-filtered analytic datasets and standalone analysis scripts reproducing the empirical findings reported in the paper *AI sycophancy can reshape how people seek and receive advice from others* and its Supplementary Information (SI).

## Data Availability

The released datasets contain no chat transcripts or other free text. These may be shared upon reasonable request, depending on the nature of the request and participants' consent.

## Repository Structure

| Folder | Paper / SI Section | Contents |
|---|---|---|
| `manipulation_checks/` | SI Section 3 | ELEPHANT benchmark scores, judge scores of sampled Study 6 conversations, empathy-vs-sycophancy analyses, cross-model generalization scores, conversation length and readability in Studies 6 and 7, and the Claude Opus 5.5 manipulation-check study ($N = 199$) |
| `judge_validation/` | SI Section 2 | Validation of 1–5 action/emotion judges, character-level spans, and appropriateness judge against two human raters and across three judge models |
| `study_01_data_donation/` | Study 1 (SI Section 5) | Aggregate tables for the ChatGPT data donation study ($N = 1{,}545$ donors) |
| `study_02_friend_advice/` | Study 2 (SI Section 6) | Friend advice study ($N = 260$ friend pairs) |
| `study_03_support_importance/` | Study 3 (SI Section 7) | Importance of support from humans vs. AI ($N = 228$) |
| `study_04_perceptions_sycophantic/` | Study 4 (SI Section 8) | Perceptions of support after sycophantic vs. neutral AI conversation ($N = 391$) |
| `study_05_choice_preferences/` | Study 5 (SI Section 9) | Preferences across sycophantic, neutral, and challenging AI styles ($N = 500$) |
| `study_06_longitudinal/` | Study 6 (SI Section 10) | Three-week longitudinal experiment ($N = 1{,}364$ randomized) |
| `study_06_replication/` | Study 6 replication (SI Section 11) | Two-week longitudinal replication ($N = 1{,}484$ randomized) |
| `study_07_receiving_pushback/` | Study 7 (SI Section 12) | Receiving human pushback experiment ($N = 1{,}875$) |
| `study_08_advice_users_pushback/` | Study 8 (SI Section 13) | Pushback comments among ChatGPT data donors ($N = 489$) |
| `additional_study_anticipation/` | Additional study (SI Section 14) | Anticipation of human conversations / effort study ($N = 592$) |
| `figures/` | Main-text figures | `paper_figures.ipynb` draws Figures 2–6 and the Figure 1 tiles from the public data in the folders above |

## Setup

Requires Python 3.11 or later.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the Analyses

Each folder may contain multiple scripts for different analyses. Run each script from the folder it is in, for example:

```bash
cd manipulation_checks && python analyze_benchmark.py && python analyze_empathy_vs_syco.py && python analyze_cross_model.py && python analyze_conversation_metrics.py && python analyze_claude_study.py
cd ../judge_validation && python validation_data.py && python human_agreement_scores.py && python model_agreement_scores.py && python span_agreement.py && python appropriateness_agreement.py
cd ../study_01_data_donation && python summarize_data_donation.py
cd ../study_02_friend_advice && python validation_challenge_by_source.py
cd ../study_03_support_importance && python analyze_study_03.py
cd ../study_04_perceptions_sycophantic && python analyze_study_04.py
cd ../study_05_choice_preferences && python analyze_study_05.py
cd ../study_06_longitudinal && python longitudinal_results.py && python chatbot_perceptions.py
cd ../study_06_replication && python analyze_replication.py
python pooled_analysis.py
cd ../study_07_receiving_pushback && python analyze_study_07.py
cd ../study_08_advice_users_pushback && python analyze_study_08.py
cd ../additional_study_anticipation && python analyze_effort_study.py
cd ../figures && jupyter nbconvert --to notebook --execute --inplace paper_figures.ipynb
```

Bootstraps use fixed seeds. Thus, re-running the scripts should reproduce the numbers reported in the paper.

## Notes on Individual Folders

- **`judge_validation/`**: Human and judge-model labels for the 100 advice texts and 100 situations used to validate the LLM judges. The texts themselves are removed and only their character lengths are kept, which is enough to reproduce all agreement statistics.
- **`study_01_data_donation/`**: Donated ChatGPT histories and donor-level survey responses are not released. `data/core/` and `data/detailed/` hold the aggregate tables behind the reported results, and `summarize_data_donation.py` prints the key numbers.
- **`study_02_friend_advice/`**: The 260 advice-seekers' situations, the responses from their friends, strangers, and AI models, and the judge scores of each response. IDs are pseudonyms.
- **`study_06_replication/`**: `pooled_analysis.py` pools the replication with Study 6 (SI Section 11.7).
- **`figures/`**: Output files are named by figure number (`fig1_…` to `fig6_…`); the `fig1_` files are the tiles of Figure 1.
