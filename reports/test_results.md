# Automated test results

Run: 2026-12-04 02:27 UTC with Python 3.13.18.

| Module | What | Status | Passed | Failed | Skipped (not run) |
|---|---|---|---|---|---|
| `test_phase7` | Phase 7 - ML preprocessing | PASSED | 26 | 0 | 1 |
| `ml.test_similarity` | Phase 8 - TF-IDF and cosine similarity | PASSED | 37 | 0 | 1 |
| `test_phase9` | Phase 9 - client to freelancer recommendations | PASSED | 51 | 0 | 1 |
| `test_phase10` | Phase 10 - freelancer to project recommendations | PASSED | 48 | 0 | 1 |
| `test_phase11` | Phase 11 - explainable AI | PASSED | 51 | 0 | 1 |
| `test_phase12` | Phase 12 - applications and hiring workflow | PASSED | 29 | 0 | 1 |
| `test_phase13_14` | Phase 13/14 - analytics, evaluation, security, deployment | FAILED | 64 | 1 | 2 |
| `test_phase13_offline` | Phase 13 - offline TF-IDF evaluation | PASSED | 12 | 0 | 0 |

**Total: 318 passed, 1 failed, 8 skipped.**

## Failing tests

- `test_phase13_14`: test_no_template_marks_content_as_safe (test_phase13_14.TestAppSecurity.test_no_template_marks_content_as_safe)

Skipped tests are database-backed tests that skip themselves when MongoDB is not running. Each skip is a WHOLE test class (it can hold dozens of tests). They have NOT been run and are not counted as passed; start MongoDB and re-run to execute them.
