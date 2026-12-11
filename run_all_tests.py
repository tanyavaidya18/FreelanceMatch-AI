"""
Run every automated test module and write an honest summary (Phase 14).

    python run_all_tests.py            # prints a table and writes reports/test_results.md

For each module it runs `python -m unittest <module>` in a separate process and records what unittest itself
reports: tests run, failures, errors and SKIPPED tests. Database-backed test classes skip themselves when
MongoDB is not running, and the summary lists those skips as "not run" - they are NOT counted as passed.
Nothing is written to your real database (the DB tests use throw-away databases named freelance_match_test_*).
"""

import os
import re
import subprocess
import sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.abspath(__file__))
MODULES = [
    ("test_phase7", "Phase 7 - ML preprocessing"),
    ("ml.test_similarity", "Phase 8 - TF-IDF and cosine similarity"),
    ("test_phase9", "Phase 9 - client to freelancer recommendations"),
    ("test_phase10", "Phase 10 - freelancer to project recommendations"),
    ("test_phase11", "Phase 11 - explainable AI"),
    ("test_phase12", "Phase 12 - applications and hiring workflow"),
    ("test_phase13_14", "Phase 13/14 - analytics, evaluation, security, deployment"),
    ("test_phase13_offline", "Phase 13 - offline TF-IDF evaluation"),
]


def run_module(name):
    proc = subprocess.run([sys.executable, "-m", "unittest", name], cwd=ROOT, capture_output=True, text=True, timeout=900)
    text = proc.stderr + proc.stdout
    ran = re.search(r"Ran (\d+) tests?", text)
    ran = int(ran.group(1)) if ran else 0
    numbers = {key: int(value) for key, value in re.findall(r"(failures|errors|skipped)=(\d+)", text)}
    failed, errors, skipped = numbers.get("failures", 0), numbers.get("errors", 0), numbers.get("skipped", 0)
    if ran == 0 and "NO TESTS RAN" in text:
        status = "NO TESTS"
    elif proc.returncode != 0:
        status = "FAILED"
    else:
        status = "PASSED"
    failing = re.findall(r"^(?:FAIL|ERROR): (.+)$", text, re.M)
    return {"module": name, "ran": ran, "passed": max(ran - failed - errors - skipped, 0), "failed": failed + errors,
            "skipped": skipped, "status": status, "failing": failing}


def main():
    rows = []
    for module, title in MODULES:
        print(f"running {module} ...", flush=True)
        result = run_module(module)
        result["title"] = title
        rows.append(result)

    lines = ["# Automated test results", "",
             f"Run: {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC with Python {sys.version.split()[0]}.", "",
             "| Module | What | Status | Passed | Failed | Skipped (not run) |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| `{r['module']}` | {r['title']} | {r['status']} | {r['passed']} | {r['failed']} | {r['skipped']} |")
    total = {key: sum(r[key] for r in rows) for key in ("passed", "failed", "skipped")}
    lines += ["", f"**Total: {total['passed']} passed, {total['failed']} failed, {total['skipped']} skipped.**", ""]
    if any(r["failing"] for r in rows):
        lines += ["## Failing tests", ""] + [f"- `{r['module']}`: {name}" for r in rows for name in r["failing"]] + [""]
    if total["skipped"]:
        lines += ["Skipped tests are database-backed tests that skip themselves when MongoDB is not running. "
                  "Each skip is a WHOLE test class (it can hold dozens of tests). They have NOT been run and are not counted "
                  "as passed; start MongoDB and re-run to execute them.", ""]
    report = "\n".join(lines)
    print("\n" + report)
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    with open(os.path.join(ROOT, "reports", "test_results.md"), "w", encoding="utf-8") as handle:
        handle.write(report)
    return 1 if total["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
