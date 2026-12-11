"""
Print the recommended projects for a freelancer that exists in YOUR database.

    python utils/show_project_recommendations.py --email freelancer@example.com
    python utils/show_project_recommendations.py <freelancer_user_id> --top 5
    python utils/show_project_recommendations.py --email freelancer@example.com --jobs   # real Upwork postings
    python utils/show_project_recommendations.py --email freelancer@example.com --store  # also save to `recommendations`

READ-ONLY by default (nothing is written). It never creates data: it needs a real freelancer
account (register through the website, Phases 3-4) and real projects (posted by clients, Phase 5).
`--jobs` needs the trained TF-IDF model (python ml/train_model.py).
"""

import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    parser = argparse.ArgumentParser(description="Show recommended projects for a freelancer")
    parser.add_argument("user_id", nargs="?", help="the freelancer's user id")
    parser.add_argument("--email", help="look the freelancer up by e-mail instead of id")
    parser.add_argument("--top", type=int, default=10, help="how many to show (default 10)")
    parser.add_argument("--jobs", action="store_true", help="recommend real Upwork postings instead of platform projects")
    parser.add_argument("--store", action="store_true", help="save platform-project results in the recommendations collection")
    args = parser.parse_args()
    if not args.user_id and not args.email:
        parser.error("give a user id or --email")

    from utils.db import get_db, test_connection
    from services.freelancer_recommendation_service import build_job_recommendations, build_project_recommendations

    ok, message = test_connection(verbose=False)
    if not ok:
        print(message)
        sys.exit(1)
    db = get_db()

    user_id = args.user_id
    if args.email:
        user = db.users.find_one({"email": args.email.strip().lower(), "role": "FREELANCER"}, {"_id": 1, "name": 1})
        if user is None:
            print(f"No freelancer account found for {args.email!r}.")
            sys.exit(1)
        user_id = str(user["_id"])

    result = build_job_recommendations(user_id, db=db) if args.jobs else build_project_recommendations(user_id, db=db, store=args.store)
    if result["profile"] is None:
        print("No freelancer profile found for that id.")
        sys.exit(1)

    profile = result["profile"]
    print(f"Freelancer: {profile['professional_title'] or '(no title)'}   skills: {', '.join(profile['skills']) or '(none listed)'}")
    print(f"Experience: {profile['experience_years'] or 'N/A'} yrs   rate: {profile['hourly_rate'] or 'N/A'}   category: {profile['category'] or 'N/A'}")
    for warning in result["warnings"]:
        print(f"NOTE: {warning}")
    if not result["profile_ready"]:
        print("\nThis profile has no skills or text yet, so there is nothing to match. Fill in the profile first.")
        return
    if args.jobs:
        print(f"\n{len(result['recommendations'])} real postings recommended (from the {result['pool_size']} closest by wording).")
    else:
        print(f"\n{result['total_eligible']} of {result['total_candidates']} open projects recommended "
              f"(excluded: {result['excluded']}, already applied: {result['already_applied']}).")

    for rec in result["recommendations"][:args.top]:
        title = rec["title"]
        extra = f"{rec['country'] or 'country n/a'}, {rec['budget_label'] or 'budget n/a'}" if args.jobs else \
            f"{rec['category'] or 'no category'}"
        print(f"\n#{rec['rank']}  {title}  -  {rec['match_percent']}%   ({extra})")
        print(f"    matching: {', '.join(rec['matching_skills']) or '-'}   |   missing: {', '.join(rec['missing_skills']) or '-'}")
        print(f"    based on: {', '.join(rec['components_used'])}")
        print(f"    why     : {rec['explanation']}")
    if args.store and not args.jobs:
        print(f"\nSaved to 'recommendations': {result['storage']}")


if __name__ == "__main__":
    main()
