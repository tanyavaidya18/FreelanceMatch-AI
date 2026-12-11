# Phase 23 - Budget prediction (A) and rule-based fake-job screening (B)

## A. Budget prediction
* Code: `ml/budget_model.py`, `ml/train_budget_model.py`, `services/budget_service.py`, `routes/budget.py`, `templates/budget_index.html`, `static/js/budget.js`.
* Train: `python ml/train_budget_model.py` (reads `dataset/upwork-jobs.csv` read-only; no database needed). Writes
  `ml/artifacts/budget_{fixed,hourly}.joblib` + `_meta.json` (gitignored) and `reports/budget_model_evaluation.{json,md}`.
  Smoke run: `--fast --limit 4000`.
* Two SEPARATE models: fixed-price budget (USD) and hourly rate (USD/hour; midpoint of a posted range). Units are never mixed.
* Features: title, cleaned description, skills from the posting trailer, category from the trailer (not the target), country, skill count, text length.
* **Target leakage control**: the description trailer ("Budget: $..", "Hourly Range: ..", "Posted On..") is removed and every money amount
  ("$500", "150$", "5k EUR", "25/hr", "3000 USD", "budget is 500") is masked before featurizing. Target columns are never features. `tests/test_budget.py` checks that no amount text survives.
* Target: `log1p`. Outlier rule: values below a marketplace minimum (fixed 5 USD, hourly 3 USD/h) and above the 99th percentile of the remaining rows are excluded; the counts are in the report.
* Models compared: Ridge (TF-IDF), RandomForest and GradientBoosting (TF-IDF reduced with TruncatedSVD), seed 42, 64/16/20 train/validation/test.
  Selection on validation RMSE (log); final model refit on train+validation; metrics on the untouched test split, original USD and log scale, next to a median baseline.
* Prediction range: 10th-90th percentile of test residuals (log space), applied multiplicatively. It describes typical spread, not a guarantee.
* `budget_service.estimate(...)` returns low/mid/high, unit, USD plus converted figures in `Config.DEFAULT_CURRENCY` (approximate configured `USD_TO_INR`), model, confidence note, limitations, `available`. With no artifacts it returns a median-by-category baseline labelled "baseline statistic" (`available=False`).
* `save_budget_report()` / `latest_budget_report()` use `evaluation_reports` with `kind="budget"`.
* Routes: `GET /budget/` (endpoint `budget.index`, CLIENT + FREELANCER), `POST /budget/api/estimate` (JSON, CSRF header, 30/min).
* Real metrics and their interpretation: `reports/budget_model_evaluation.md`.

## B. Fake-job screening (rule-based)
**No labelled fraud data exists, so no classifier is trained and none is claimed.** `services/fraud_service.py` applies transparent rules;
the score is the sum of triggered weights, capped at 100. Level: low < 30 <= medium < 60 <= high. `FLAG_THRESHOLD = 30`.

| Code | Weight | Trigger (summary) |
|---|---|---|
| unrealistic_pay | 25 | "earn $X per day", easy money, guaranteed income, hourly rate >= 500 |
| suspicious_link | 20 (10 if only http://) | link shorteners, non-HTTPS links |
| offplatform_contact | 20 | Telegram / WhatsApp / Discord / WeChat etc. |
| advance_payment | 35 | registration/training/security fee or deposit, "pay first" |
| odd_payment_method | 25 | gift cards, crypto, wire transfer, Western Union |
| sensitive_info | 35 | SSN, bank/card details, passport, OTP, password requests |
| spam_text | 15 | one dominant word, repeated phrases, low vocabulary variety |
| shouting | 10 | > 50 % capitals, many "!" |
| duplicate_text | 15 | same normalized text (hash) already in the flag queue |
| misleading_requirements | 15 | "no experience" + expert demands, remote + on-site, "within an hour", huge scope in hours |
| vague_with_contact | 15 | vague title / very short text plus off-platform contact |

* `assess(title, description, budget=None, budget_type=None, extra=None)` -> `{risk_score, level, reasons[{code,label,detail,weight}], method:"rule-based", flagged}`.
* `screen_project(project_or_id)` upserts one `flagged_jobs` row (`source:"project"`, status `PENDING_REVIEW`) when score >= `FLAG_THRESHOLD`. It never changes, closes or deletes a project and never bans a user. An admin decision is kept unless the text changed (different hash), then it reopens as PENDING_REVIEW. A pending flag is withdrawn if an edit drops the score below the threshold.
* `scan_projects(limit)`, `scan_api_jobs(limit, skip)` (bounded, read-only on `api_jobs`), `list_flags`, `get_flag`, `review_flag` (CONFIRMED_SUSPICIOUS / DISMISSED, audited, no automatic action), `flag_counts`.
* `project_service.create_project/update_project` call `screen_project` inside try/except; screening failure never blocks posting.
* Owner-only risk panel on the project detail page (`templates/_risk_badge.html`, via a context processor registered by `budget_bp`); `POST /budget/api/risk` (CLIENT only, CSRF, 30/min) previews `assess()`.

## Limitations
* Budget: posted budgets are not final prices; Upwork-centric USD data; feature set cannot see scope or seniority; see the report for the actual R2.
* Fraud: keyword rules produce false positives and are easy to evade; they only prioritise human review. Weights are judgment-based, not fitted.
* Env vars used: `DEFAULT_CURRENCY`, `USD_TO_INR` (display conversion only). No external credentials.
