"""Phase 20 tests: notifications centre and deadline reminders. mongomock only, no network."""
import unittest
from datetime import timedelta

from tests.helpers import fresh_db, logged_in_client, make_client, post_json


class NotificationTests(unittest.TestCase):
    def setUp(self):
        self.db = fresh_db()
        self.c, self.cid = logged_in_client("Cara Client", "cara@example.com", "CLIENT")
        self.f, self.fid = logged_in_client("Frank Free", "frank@example.com", "FREELANCER")

    def test_notify_types_and_scoping(self):
        from services.notification_service import notify, unread_count
        self.assertIsNotNone(notify(self.cid, "system", "Hello"))
        self.assertIsNone(notify(self.cid, "bogus", "Nope"))
        self.assertEqual(unread_count(self.cid), 1)
        self.assertEqual(unread_count(self.fid), 0)

    def test_mark_read_only_own(self):
        from services.notification_service import notify
        nid = notify(self.cid, "system", "Mine")
        self.assertEqual(post_json(self.f, f"/notifications/{nid}/read").status_code, 404)
        r = post_json(self.c, f"/notifications/{nid}/read")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["unread"], 0)
        self.assertEqual(post_json(self.c, "/notifications/zzz/read").status_code, 404)

    def test_center_and_recent_api(self):
        from services.notification_service import notify
        notify(self.cid, "system", "Alpha title")
        self.assertIn("Alpha title", self.c.get("/notifications/").get_data(as_text=True))
        self.assertNotIn("Alpha title", self.f.get("/notifications/").get_data(as_text=True))
        data = self.c.get("/notifications/api/recent").get_json()
        self.assertEqual(data["unread"], 1)
        r = post_json(self.c, "/notifications/read-all")
        self.assertEqual(r.get_json()["unread"], 0)

    def test_deadline_reminders_once_per_day(self):
        from datetime import datetime, timezone
        from bson import ObjectId
        from services import notification_extras as ne
        from utils.common import utcnow
        pid = ObjectId()
        self.db.projects.insert_one({"_id": pid, "title": "P", "description": "d", "status": "IN_PROGRESS",
                                     "created_at": utcnow()})
        self.db.project_contracts.insert_one({"project_id": pid, "client_id": ObjectId(self.cid),
                                              "freelancer_id": ObjectId(self.fid), "status": "IN_PROGRESS",
                                              "title": "P", "created_at": utcnow()})
        due = (utcnow() + timedelta(days=1)).strftime("%Y-%m-%d")
        self.db.milestones.insert_one({"project_id": pid, "title": "M1", "status": "PENDING", "due_date": due,
                                       "created_at": utcnow()})
        first = ne.send_deadline_reminders()
        self.assertGreaterEqual(first, 1)
        self.assertEqual(ne.send_deadline_reminders(), 0)

    def test_unread_filter_pagination_mark_unread_and_all(self):
        from services.notification_service import notify
        ids = [notify(self.cid, "system", f"T{i}") for i in range(25)]
        self.assertEqual(post_json(self.c, f"/notifications/{ids[0]}/read").status_code, 200)
        html = self.c.get("/notifications/?filter=unread").get_data(as_text=True)
        self.assertNotIn(">T0<", html)
        self.assertEqual(self.c.get("/notifications/?page=2").status_code, 200)
        r = post_json(self.c, f"/notifications/{ids[0]}/unread")
        self.assertEqual(r.get_json()["unread"], 25)
        self.assertEqual(post_json(self.f, f"/notifications/{ids[0]}/unread").status_code, 404)
        self.assertEqual(post_json(self.c, "/notifications/read-all").get_json()["unread"], 0)

    def test_notification_csrf_and_login(self):
        c = make_client(csrf=True)
        self.assertIn(c.get("/notifications/").status_code, (302, 401))
        from tests.helpers import login
        login(c, "cara@example.com")
        self.assertEqual(c.post("/notifications/read-all").status_code, 400)

    def test_notification_text_inert(self):
        from services.notification_service import notify
        notify(self.cid, "system", "<img src=x onerror=alert(1)>")
        self.assertNotIn("<img src=x", self.c.get("/notifications/").get_data(as_text=True))


if __name__ == "__main__":
    unittest.main()
