"""
Smoke test for Phases 4, 5 & 6 - run this against your OWN running MongoDB.

Safe to run: it only creates test user/project data (clearly labelled
test1_/test2_ prefixed emails), and NEVER touches api_jobs. It verifies
api_jobs is untouched at the end.

Run:
    python test_phases_4_5_6.py
"""

from utils.db import get_db, test_connection
from services.auth_service import register_user, EmailAlreadyExistsError
from services.freelancer_service import update_freelancer_profile
from services.client_service import update_client_profile
from services.project_service import create_project, search_projects
from services.freelancer_service import search_freelancers
from services.job_service import search_jobs
from utils.import_dataset import CSV_PATH, read_dataset


def run():
    print("=" * 60)
    print("STEP 1: MongoDB connection")
    print("=" * 60)
    success, _ = test_connection()
    if not success:
        print("Aborting - MongoDB is not reachable.")
        return
    db = get_db()
    print()

    print("=" * 60)
    print("STEP 2: api_jobs integrity BEFORE running anything else")
    print("=" * 60)
    before_count = db.api_jobs.count_documents({})
    csv_rows = len(read_dataset(CSV_PATH))
    print(f"api_jobs documents: {before_count}")
    print(f"CSV rows:           {csv_rows}")
    print("MATCH" if before_count == csv_rows else "MISMATCH - stopping.", "\n")
    if before_count != csv_rows:
        return

    print("=" * 60)
    print("STEP 3: Register test users (Phase 4/5 setup)")
    print("=" * 60)
    try:
        register_user("Smoke Test Client", "smoketest_client@example.com", "TestPass1", "CLIENT")
        print("Created smoketest_client@example.com")
    except EmailAlreadyExistsError:
        print("smoketest_client@example.com already exists - reusing it")
    try:
        register_user("Smoke Test Freelancer", "smoketest_freelancer@example.com", "TestPass1", "FREELANCER")
        print("Created smoketest_freelancer@example.com")
    except EmailAlreadyExistsError:
        print("smoketest_freelancer@example.com already exists - reusing it")

    client_user = db.users.find_one({"email": "smoketest_client@example.com"})
    freelancer_user = db.users.find_one({"email": "smoketest_freelancer@example.com"})
    print()

    print("=" * 60)
    print("STEP 4: Phase 4 - freelancer profile update")
    print("=" * 60)
    ok = update_freelancer_profile(str(freelancer_user["_id"]), {
        "professional_title": "Smoke Test Developer",
        "bio": "Testing.", "skills": "Python, Flask",
        "experience_years": "2", "hourly_rate": "30",
        "location": "Testville", "availability": "Full-time",
        "category": "Web Development", "portfolio": "https://example.com",
    })
    print("Freelancer profile update:", "OK" if ok else "FAILED")
    print()

    print("=" * 60)
    print("STEP 5: Phase 5 - client profile + project CRUD")
    print("=" * 60)
    ok = update_client_profile(str(client_user["_id"]), {
        "company_name": "Smoke Test Co", "bio": "Testing.",
        "industry": "Software", "location": "Testville",
    })
    print("Client profile update:", "OK" if ok else "FAILED")

    project_id = create_project(str(client_user["_id"]), {
        "title": "Smoke Test Project", "description": "For testing search.",
        "required_skills": "Python, Flask", "budget": "500",
        "budget_type": "FIXED", "experience_level": "ENTRY",
        "category": "Web Development", "location": "Remote", "deadline": "",
    })
    print("Project created:", "OK" if project_id else "FAILED", f"(id={project_id})")
    print()

    print("=" * 60)
    print("STEP 6: Phase 6 - search & pagination")
    print("=" * 60)
    results, total = search_projects({"keyword": "Smoke Test"}, page=1, per_page=20)
    print(f"Project search 'Smoke Test' -> {total} result(s)")

    results, total = search_freelancers({"skill": "Flask"}, page=1, per_page=20)
    print(f"Freelancer search skill='Flask' -> {total} result(s)")

    results, total = search_jobs({"job_type": "hourly"}, page=1, per_page=20)
    print(f"Job search job_type='hourly' -> {total} result(s) (against real api_jobs)")
    print()

    print("=" * 60)
    print("STEP 7: api_jobs integrity AFTER everything above")
    print("=" * 60)
    after_count = db.api_jobs.count_documents({})
    print(f"api_jobs documents: {after_count}")
    print("MATCH - untouched" if after_count == before_count else "MISMATCH - investigate!")


if __name__ == "__main__":
    run()
