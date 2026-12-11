# FreelanceMatch - Final testing checklist

How to read this file: **Passed** = an automated test ran and passed in the author's environment (no MongoDB available there).
**Not run here** = automated tests exist but need a running MongoDB, which the author's environment did not have.
**Pending manual** = nobody has checked it yet; do it on your machine. Nothing below is marked passed unless it was actually run.
The exact counts of the last automated run are in `reports/test_results.md` (regenerate with `python run_all_tests.py`).

## How to run
```text
python run_all_tests.py                  # everything; writes reports/test_results.md
python -m unittest test_phase12 -v       # one module
```
With MongoDB running, the database-backed classes use throw-away databases (`freelance_match_test_*`) and never write to
`freelance_match`; they only *read* `api_jobs` to prove it is unchanged.

## Checklist (17 areas)

| # | Area | Automated tests | Status here | Pending manual check |
|---|---|---|---|---|
| 1 | Registration and login | `test_phases_4_5_6.py` (smoke script, needs a running DB), `test_phase13_14` (CSRF, throttle, session, password limits) | Security parts **passed**; DB smoke **not run here** | Register a freelancer, a client; log in/out; wrong password; 6 wrong passwords -> blocked message |
| 2 | Role-based access | `test_phase12`, `test_phase13_14` (admin pages 403 for others) | Template/route-map parts **passed**; DB workflow **not run here** | Visit `/admin/dashboard` as freelancer and client (expect 403), `/applications/mine` as client |
| 3 | Freelancer profile | `test_phases_4_5_6.py` | **Not run here** | Edit and save every field; invalid rate / URL messages |
| 4 | Client profile | `test_phases_4_5_6.py` | **Not run here** | Edit and save company profile |
| 5 | Project CRUD | `test_phases_4_5_6.py`, `test_phase12` (delete leaves applications) | **Not run here** | Create, edit, delete a project; try editing someone else's (expect 403) |
| 6 | Search and filtering | `test_phases_4_5_6.py`, `test_phase12` (earlier pages still 200) | **Not run here** | Projects, freelancers and jobs filters; page 2 |
| 7 | ML data preprocessing | `test_phase7` | **Passed** (26; 1 DB class not run) | Run `python ml/preprocess_dataset.py --dry-run` and read the counts |
| 8 | TF-IDF vectorization | `ml/test_similarity`, `test_phase13_offline` | **Passed** (37 + 12; 1 DB class not run) | `python ml/train_model.py` on your data |
| 9 | Cosine similarity | `ml/test_similarity`, `test_phase13_offline` | **Passed** | `python ml/demo_similarity.py` |
| 10 | Client -> freelancer recommendations | `test_phase9` | Scoring/ranking **passed** (51); page tests **not run here** | Open *Recommended* on a project with real freelancer profiles |
| 11 | Freelancer -> project recommendations | `test_phase10` | Scoring/ranking **passed** (48); page tests **not run here** | Open *Recommended* as a freelancer, both tabs |
| 12 | Explainable AI | `test_phase11` | Explanations **passed** (51); page tests **not run here** | Open "How was this score calculated?" and check the points add up |
| 13 | Application and proposal workflow | `test_phase12` | Validation, transitions, templates **passed** (29); workflow tests **not run here** against real MongoDB | Apply, apply twice, shortlist / accept / reject, withdraw, check status history |
| 14 | Admin analytics | `test_phase13_14` | Helpers, template and chart-payload tests **passed**; aggregation tests **not run here** | Create the admin (`utils/create_admin.py`), open Overview and Analytics; compare totals with the database |
| 15 | ML evaluation metrics | `test_phase13_14` (metrics by hand), `test_phase13_offline` | Metric maths, split and leakage checks **passed**; DB evaluation run **not run here** | Run `python utils/run_evaluation.py --no-save` once real applications exist |
| 16 | Security and authorization | `test_phase13_14`, `test_phase12` | CSRF, headers, throttle, config, error pages **passed**; DB authorization tests **not run here** | Try a POST from another site / without token (expect 400); confirm Secure cookie on HTTPS |
| 17 | Deployment configuration | `test_phase13_14` (requirements, render.yaml, gunicorn config, env example, .gitignore, no `.env`) | **Passed** | Deploy to Render, check `/healthz` and `/healthz?deep=1`, log in on the live URL |

## Extra evidence and its limits
* The DB-backed Phase 12 and Phase 13/14 classes were additionally run once against **mongomock** (an in-memory stand-in, not MongoDB;
  two unsupported calls were shimmed). Phase 12: 73 of 73 passed, and that run found and led to fixing two real bugs (an old-style
  application without a proposal broke the client list page; a freelancer choosing a client-only status now gets 403-style refusal).
  The analytics and evaluation aggregations use operators mongomock does not implement (`$trim`, `$lookup` with `let`), so they
  could **not** be verified that way. **This is indicative only and not a substitute for running the suite on real MongoDB.**
* The offline TF-IDF evaluation (`reports/tfidf_offline_evaluation.md`) was actually computed on the original CSV; a test confirms the saved
  Markdown is exactly what the code renders from the saved JSON.
* The original CSV hash is checked by a test and was identical before and after all work. `api_jobs` itself was not accessible in the
  author's environment, so "exactly 53,058 records" in the database is a **pending manual check**: `python utils/verify_dataset_integrity.py`
  (the CSV itself has 53,058 rows, confirmed in the evaluation report).

## Dataset and database safety checklist (run on your machine)
- [ ] `python utils/verify_dataset_integrity.py` reports 53,058 = CSV rows
- [ ] `python -m unittest test_phase13_14.TestRealDataSafety -v` passes (needs MongoDB)
- [ ] Before and after `python utils/init_db.py`, counts of users / freelancers / clients / projects / applications are unchanged
- [ ] No `.env` inside the ZIP or the Git repository (`git ls-files | grep -i "^\.env"` shows only `.env.example`)
