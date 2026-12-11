"""Shared fixture for Phase 21/22 tests: a client, a freelancer and an ACCEPTED application (contract created)."""
from tests.helpers import fresh_db, logged_in_client, make_client, register, login
import utils.db as dbm


def setup_hired(csrf=False):
    db = fresh_db()
    cc, cid = logged_in_client("Cara Client", "cara@example.com", "CLIENT", csrf=csrf)
    fc, fid = logged_in_client("Frank Free", "frank@example.com", "FREELANCER", csrf=csrf)
    from services import project_service as ps, application_service as aps
    aps._SCHEMA_READY.add(db.name)      # mongomock cannot create validated collections
    pid = ps.create_project(cid, {"title": "Build site", "description": "A site " * 10, "required_skills": "python",
                                  "budget_min": "100", "budget_max": "500", "budget_type": "FIXED"})
    aid = aps.create_application(fid, pid, {"proposal": "I can do this " * 5, "proposed_rate": 300,
                                            "estimated_duration_value": 10, "estimated_duration_unit": "DAYS",
                                            "estimated_duration_days": 10})
    aps.change_status(aid, "ACCEPTED", cid, "CLIENT")
    return db, cc, cid, fc, fid, pid, aid
