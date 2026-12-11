"""
Run the recommendation-model evaluation from the command line (Phase 13).

    python utils/run_evaluation.py              # run, store the report in MongoDB, write reports/*.md and *.json
    python utils/run_evaluation.py --no-save    # run and print only (nothing is written to MongoDB)
    python utils/run_evaluation.py --max-queries 100 --k 1 3 5 10

SAFETY: reads users, freelancers, projects, applications and the saved TF-IDF model. The ONLY write to
MongoDB is one new document in `evaluation_reports` (skipped with --no-save). It never stores or
replaces recommendations, never touches `api_jobs`, and never deletes anything.

The numbers come from real applications in YOUR database. With little data the report says
"not reliable" instead of presenting figures as performance. See services/evaluation_service.py.
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services import evaluation_service as ev
from utils.db import get_db, test_connection

REPORT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-save", action="store_true", help="do not store the report in MongoDB or write files")
    parser.add_argument("--max-queries", type=int, default=ev.MAX_QUERIES, help="queries ranked per direction")
    parser.add_argument("--k", type=int, nargs="+", default=list(ev.DEFAULT_KS), help="cut-offs K")
    args = parser.parse_args()

    connected, message = test_connection(verbose=False)
    if not connected:
        print(message)
        return 1

    db = get_db()
    print(f"Evaluating on database '{db.name}' ...")
    report = ev.run_evaluation(db, ks=tuple(args.k), max_queries=args.max_queries)
    markdown = ev.render_markdown(report)
    print(markdown)

    if args.no_save:
        print("(--no-save: nothing was stored)")
        return 0

    report_id = ev.save_report(report, db)
    os.makedirs(REPORT_DIR, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    with open(os.path.join(REPORT_DIR, f"model_evaluation_{stamp}.md"), "w", encoding="utf-8") as handle:
        handle.write(markdown)
    with open(os.path.join(REPORT_DIR, f"model_evaluation_{stamp}.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)
    print(f"Saved report {report_id} and reports/model_evaluation_{stamp}.md / .json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
