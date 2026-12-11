# Capstone Report — Refresh / Content Opportunity Scoring

- **Author:** nehaprasad1
- **Lane:** Refresh / Content Opportunity Scoring
- **Repo:** https://github.com/nehaprasad1/flyrank-ml-internship
- **Paper:** https://nehaprasad1.github.io/flyrank-ml-internship/
- **Date:** 2026-12-11

Every number below comes from a committed receipt in `work/outputs/*.json` and is reproduced
by the notebooks named next to it.

## 0. Abstract

We ask which content pages an editor should open first for review, using only what Search
Console shows by the middle of the month. We use six months (January–June 2026) of daily Search
Console data from the FlyRank ML Internship warehouse: 433,800 page-months across dozens of
pseudonymized sites (38 in March, 45 in June), labelled by whether a page's daily impressions in the second half of the
month fell more than 20% below the first half. We compare a transparent two-signal rule (the size
of the week-1 → week-2 drop, doubled when a page earns fewer clicks than pages at the same
position) with a 12-feature logistic regression, by precision in the top 10%, on held-out sites,
five client folds, three month-ahead tests and one sealed test month fixed in advance. The model
edged the rule on one held-out-site split (60.8% vs 56.0%, base rate 18%) but not over time; on
the sealed June test the rule ranked better (83.0% vs 78.3%, base rate 52%). The output is a ranked
review queue with one reason code, action and confidence label per page: decision support for
where to look first, not a promise that a refresh will recover traffic.

## 1. Problem framing

- **Decision:** which pages an editor reviews first, mid-month (`w02_ml_task_framing`).
- **Unit:** one page × one decision month (decision moment = end of day 15).
- **Output:** a ranked queue: score, one reason code, one action, one confidence label.
- **Action:** check indexing / refresh content and snippet / refresh content / rewrite title-meta / monitor.
- **Cost of a wrong call:** an editor hour on a healthy page (false alarm, the expensive error at
  the top of a short list) or a decaying page left alone (miss). Hence **precision@top 10%**,
  always next to the base rate.
- **Why data helps:** decline depends on several signals at once and differs by site and month.
  Whether a *learned* model beats a hand-written rule was the research question, not an assumption.

## 2. Data safety

- **Data:** warehouse `fact_content_daily_performance` (months 2025-12…2026-06), plus three static
  `dim_content` fields (content type, intent, creation date). Rows only where
  `gsc_data_available IS TRUE` (`w03_data_contract`).
- **Excluded:** GA4 (≈4% coverage in March); the query table (90-day window overlaps the
  April–June labels); update dates, word/char counts (a July 2026 snapshot that can hold future
  edits); keyword metrics; IDs as features (`w03_feature_leakage_check`).
- **Leakage risks handled:** label-window columns (deliberate-leak test → AUC 1.00, then removed);
  overlapping windows (timeline asserted in code; the AUC scan alone would have missed an overlap
  leak at 0.65); ID memorisation (client ID alone: 0.64 AUC on a random split, 0.50 on held-out
  clients); no product flags.
- **Privacy:** no client names, domains, URLs or queries anywhere in `work/` or `docs/`;
  pseudonyms are never printed in notebook outputs (checked by regex before each commit). Data
  files are gitignored; only aggregate JSON receipts are committed.

## 3. Baseline

`score = max(0, −momentum_d1_15) × (2 if CTR below the same-position median else 1)`, with ties
broken by impressions; cliffs (week 2 < 10% of week 1) → `check_indexing` (`w04_baseline_score`).
Built on two signals that were checked first (`w04_signal_audit`): early momentum CONFIRMED (5/5
months) and CTR-vs-position CONFIRMED (5/5 months; 12/12 visible tier-months). Frozen in week 4.
On March's 10 held-out clients: **56.0% precision@top10%, base rate 18.1% (3.10× lift)**.

## 4. Model / analysis

- **Method:** logistic regression (readable coefficients, ranks by probability); gradient-boosted
  trees as the stronger comparison (`w05_model`).
- **Features (12):** log impressions, CTR, impression-weighted position, active days, momentum
  (days 9–15 vs 1–7), CTR gap to same-position median, peak-day share, trend vs previous
  half-month, the site's own momentum (an aggregate, not an ID), page age, content type, intent.
- **Left out on purpose:** see §2.
- **Target:** `declining_with_demand` = average daily impressions in days 16–end more than 20%
  below days 1–15, for pages with ≥ 100 impressions in days 1–15.

## 5. Evaluation

| Design (`w06_validation_audit`) | Rule p@top10% | Model p@top10% | Base rate |
|---|---|---|---|
| March, 10 held-out clients (same split as baseline) | 56.0% | 60.8% | 18% |
| 5 client folds (March) | model ahead in 3/5; mean lift 2.07× vs 2.14× | | 22–41% |
| Month-ahead → March / April / May | 68.9 / 72.4 / 77.0% | 61.1 / 60.2 / 75.8% | 33 / 50 / 40% |
| **Sealed June 2026 (run once, pre-registered)** | **83.0%** | **78.3%** | **52%** |

- Grouped split because pages of one site share its sitewide trend; time split because that is
  how the queue is used; a ship rule (higher mean month-ahead lift → **rule**) was written to
  `preregistration.json` before June was opened.
- **Errors:** the model's most confident false alarms are week-2 dips that recovered: on day 15
  they look identical to the start of a slide. Within individual held-out sites the model beat
  the rule on only 1 of 10; its pooled edge came from allocating picks across sites.

## 6. Interpretation

- What predicts the top of the list, a page already sliding (especially with weak clicks for
  its position), is stable month to month. The model's extra features shift with the portfolio
  and the base rate (18% → 52% across months), so its edge did not survive time.
- **Negative results:** page age is **not** a decline-risk signal (0/5 months; FlyRank Finding #1's
  "declining pages are older" is a profile, not a forward risk); volume is flat (FALSE); spikes
  are MIXED (reverse in the high-decline month).
- Coefficients: CTR (−) with CTR gap (+) as a pair, momentum (−), feedly articles (−); none
  suspiciously dominant.

## 7. Recommendation

Rank by the rule; use the model only as a second opinion in the confidence label
(`w07_action_playbook`). Tomorrow an editor: (1) clears the `check_indexing` list; (2) works their
site's queue top-down, high confidence first: `refresh_content_and_snippet`, then
`refresh_content`; (3) glances, not rewrites, after a one-day spike; (4) never automates
deletions, merges or bulk rewrites. Confidence is meaningful (May: high 86%, medium 73%, low 64%,
base 40%). Re-check when the monthly decline rate jumps > 15 points (fired once, April 2026) or the
rule's lift drops below 1.3×. **Limits:** observational, two-week horizon, ≥ 100-impression pages
only (38% of pages with any June impressions), no causal or Google-algorithm claim.

## 8. Reproducibility

```
# one-time: request access to FlyRank/internship-warehouse on Hugging Face, then
pip install -r requirements.txt duckdb huggingface_hub nbclient ipykernel
hf auth login            # READ token; never typed into a notebook
# run in order (each writes its receipt to work/outputs/):
w03_data_contract → w03_feature_leakage_check → w04_signal_audit → w04_baseline_score
→ w05_model → w06_validation_audit → w07_action_playbook → capstone (builds docs/index.html)
```

- Shared definitions: `work/scripts/refresh_lane.py` (frame builder, frozen rule, metric);
  paper generator: `work/scripts/build_paper.py`.
- Seed 42 everywhere; scikit-learn 1.9.0, pandas 2.3, duckdb 2.0 (Colab's duckdb 1.x also works).
- **Sealed test receipts committed:** the frame builder (`refresh_lane.build_frame("2026-06")`),
  `preregistration.json` and `sealed_test_june2026.json`.
- Month aggregates are cached in `work/outputs/cache/` (gitignored, rebuilt on demand).

## 9. Acknowledgments & data credit

Built on the [FlyRank ML Internship dataset](https://flyrank.ai). The search-performance data is
real, pseudonymized and released by FlyRank for this internship.

---

> Claims checklist: observed / measured / directional / decision-support language throughout · no
> causal claims · no "predicted Google's algorithm" · no client-identifying details · every
> precision shown with its base rate · numbers match a fresh re-run (receipts in `work/outputs/`).
