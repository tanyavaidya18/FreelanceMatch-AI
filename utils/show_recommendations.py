"""
Print the recommended freelancers for a project that exists in YOUR database.

    python utils/show_recommendations.py <project_id>
    python utils/show_recommendations.py <project_id> --top 5
    python utils/show_recommendations.py <project_id> --store    # also save to `recommendations`

Find a project id on the "My Projects" page URL (/client/projects/<project_id>) or
with:  mongosh freelance_match --eval "db.projects.find({}, {title:1})"

By default this is READ-ONLY (nothing is written). It never creates data: if there
are no freelancer profiles yet, it says so. Register freelancer accounts through the
website (Phases 3-4) to try it with real profiles.
"""

import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    parser = argparse.ArgumentParser(description="Show recommended freelancers for a project")
    parser.add_argument("project_id")
    parser.add_argument("--top", type=int, default=10, help="how many to show (default 10)")
    parser.add_argument("--store", action="store_true", help="also save the result in the recommendations collection")
    args = parser.parse_args()

    from bson import ObjectId
    from bson.errors import InvalidId
    from utils.db import get_db, test_connection
    from services.recommendation_service import build_recommendations

    ok, message = test_connection(verbose=False)
    if not ok:
        print(message)
        sys.exit(1)
    db = get_db()

    try:
        project = db.projects.find_one({"_id": ObjectId(args.project_id)})
    except (InvalidId, TypeError):
        project = None
    if project is None:
        print(f"No project found with id {args.project_id!r}.")
        sys.exit(1)

    print(f"Project : {project.get('title')}")
    print(f"Skills  : {', '.join(project.get('required_skills') or []) or '(none listed)'}")
    print(f"Budget  : {project.get('budget')} ({project.get('budget_type') or 'N/A'})   "
          f"Level: {project.get('experience_level') or 'N/A'}")

    result = build_recommendations(project, db=db, store=args.store)
    for warning in result["warnings"]:
        print(f"NOTE    : {warning}")
    print(f"\n{result['total_eligible']} matching of {result['total_candidates']} freelancer profile(s) "
          f"(excluded: {result['excluded']}).  Weights: {result['weights']}")
    if not result["recommendations"]:
        print("\nNo matching freelancers.")
        return

    for rec in result["recommendations"][:args.top]:
        print(f"\n#{rec['rank']}  {rec['name']}  -  {rec['match_percent']}%   "
              f"({rec['professional_title'] or 'no title'})")
        print(f"    matching: {', '.join(rec['matching_skills']) or '-'}   |   not listed: {', '.join(rec['missing_skills']) or '-'}")
        print(f"    based on: {', '.join(rec['components_used'])}")
        print(f"    why     : {rec['explanation']}")
    if args.store:
        print(f"\nSaved to 'recommendations': {result['storage']}")


if __name__ == "__main__":
    main()
