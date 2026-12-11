"""Phase 22 tests: contract hook, workspace access, milestones, Kanban, completion, cancellation."""
import unittest
from bson import ObjectId

from tests._wsfix import setup_hired
from tests.helpers import create_admin, login, make_client, register, post_json


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.db, self.cc, self.cid, self.fc, self.fid, self.pid, self.aid = setup_hired()
        self.w = f"/workspace/{self.pid}"

    def test_contract_created_once_and_notifications(self):
        c = self.db.project_contracts.find_one({"project_id": ObjectId(self.pid)})
        self.assertEqual(c["status"], "IN_PROGRESS")
        self.assertFalse(c["agreement_accepted_by_freelancer"])
        self.assertEqual(self.db.projects.find_one({"_id": ObjectId(self.pid)})["status"], "IN_PROGRESS")
        from services import workspace_service as ws
        app = self.db.applications.find_one({"_id": ObjectId(self.aid)})
        proj = self.db.projects.find_one({"_id": ObjectId(self.pid)})
        _, created = ws.create_contract_for_application(app, proj)
        self.assertFalse(created)
        self.assertEqual(self.db.project_contracts.count_documents({}), 1)
        self.assertEqual(self.db.notifications.count_documents({"type": "hired", "user_id": ObjectId(self.fid)}), 1)
        self.assertGreaterEqual(self.db.notifications.count_documents({"type": "application"}), 2)

    def test_access_control(self):
        self.assertEqual(self.fc.get(self.w).status_code, 200)
        self.assertEqual(self.cc.get(self.w).status_code, 200)
        self.assertEqual(self.cc.get("/workspace/").status_code, 200)
        out = make_client(csrf=False)
        register("Oscar", "o@example.com", "FREELANCER")
        login(out, "o@example.com")
        self.assertEqual(out.get(self.w).status_code, 403)
        self.assertEqual(out.get(f"/workspace/{ObjectId()}").status_code, 404)
        self.assertEqual(out.get("/workspace/not-an-id").status_code, 404)
        create_admin()
        adm = make_client(csrf=False)
        login(adm, "admin@example.com")
        self.assertEqual(adm.get(self.w).status_code, 200)
        r = adm.post(self.w + "/milestones", data={"title": "x"})
        self.assertEqual(r.status_code, 403)

    def _milestone(self):
        r = self.cc.post(self.w + "/milestones", data={"title": "M1", "amount": "100"})
        self.assertEqual(r.status_code, 302)
        return self.db.milestones.find_one({"title": "M1"})

    def test_milestone_flow_and_progress(self):
        m = self._milestone()
        mid = str(m["_id"])
        base = f"{self.w}/milestones/{mid}"
        # freelancer cannot create milestones
        self.assertEqual(self.fc.post(self.w + "/milestones", data={"title": "no"}).status_code, 403)
        # must confirm agreement before submitting
        self.fc.post(base + "/submit", data={"note": "done"})
        self.assertEqual(self.db.milestones.find_one({"_id": m["_id"]})["status"], "PENDING")
        self.fc.post(self.w + "/agreement")
        self.assertTrue(self.db.project_contracts.find_one({})["agreement_accepted_by_freelancer"])
        # client cannot submit; freelancer cannot approve
        self.cc.post(base + "/submit", data={"note": "x"})
        self.assertEqual(self.db.milestones.find_one({"_id": m["_id"]})["status"], "PENDING")
        self.fc.post(base + "/approve")
        self.assertEqual(self.db.milestones.find_one({"_id": m["_id"]})["status"], "PENDING")
        import io
        self.fc.post(base + "/submit", data={"note": "done", "file": (io.BytesIO(b"hello"), "w.txt")},
                     content_type="multipart/form-data")
        row = self.db.milestones.find_one({"_id": m["_id"]})
        self.assertEqual(row["status"], "SUBMITTED")
        self.assertEqual(self.db.files.count_documents({"kind": "submission"}), 1)
        self.cc.post(base + "/revise", data={"note": "fix it"})
        self.assertEqual(self.db.milestones.find_one({"_id": m["_id"]})["status"], "REVISION_REQUIRED")
        self.fc.post(base + "/submit", data={"note": "again"})
        self.cc.post(base + "/approve", data={"note": "good"})
        self.assertEqual(self.db.milestones.find_one({"_id": m["_id"]})["status"], "APPROVED")
        self.assertEqual(self.db.project_contracts.find_one({})["status"], "UNDER_REVIEW")
        self.assertEqual(self.db.projects.find_one({"_id": ObjectId(self.pid)})["status"], "UNDER_REVIEW")
        self.assertGreater(self.db.user_activity.count_documents({"project_id": ObjectId(self.pid)}), 3)
        self.assertIn(b"100", self.cc.get(self.w).data)

    def test_complete_counts_once_and_cancel(self):
        m = self._milestone()
        base = f"{self.w}/milestones/{m['_id']}"
        self.fc.post(self.w + "/agreement")
        self.fc.post(base + "/submit", data={"note": "d"})
        self.assertEqual(self.fc.post(self.w + "/complete").status_code in (302, 403), True)
        self.assertNotEqual(self.db.project_contracts.find_one({})["status"], "COMPLETED")
        self.cc.post(base + "/approve")
        self.cc.post(self.w + "/complete")
        self.cc.post(self.w + "/complete")
        self.assertEqual(self.db.project_contracts.find_one({})["status"], "COMPLETED")
        self.assertEqual(self.db.freelancers.find_one({"user_id": ObjectId(self.fid)}).get("completed_projects"), 1)
        self.assertEqual(self.db.clients.find_one({"user_id": ObjectId(self.cid)}).get("total_projects"), 1)
        self.cc.post(self.w + "/cancel", data={"reason": "changed my mind"})
        self.assertEqual(self.db.project_contracts.find_one({})["status"], "COMPLETED")

    def test_cancel_requires_reason(self):
        self.fc.post(self.w + "/cancel", data={"reason": "x"})
        self.assertEqual(self.db.project_contracts.find_one({})["status"], "IN_PROGRESS")
        self.fc.post(self.w + "/cancel", data={"reason": "no longer available"})
        c = self.db.project_contracts.find_one({})
        self.assertEqual(c["status"], "CANCELLED")
        self.assertEqual(self.db.projects.find_one({"_id": ObjectId(self.pid)})["status"], "CANCELLED")

    def test_kanban_move_and_child_ids(self):
        self.cc.post(self.w + "/tasks", data={"title": "T1"})
        t = self.db.tasks.find_one({"title": "T1"})
        url = f"{self.w}/tasks/{t['_id']}/move"
        r = post_json(self.fc, url, {"status": "IN_PROGRESS"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.db.tasks.find_one({"_id": t["_id"]})["status"], "IN_PROGRESS")
        self.assertEqual(post_json(self.fc, url, {"status": "BOGUS"}).status_code, 400)
        self.assertEqual(post_json(self.fc, f"{self.w}/tasks/{ObjectId()}/move", {"status": "DONE"}).status_code, 404)
        out = make_client(csrf=False)
        register("Oscar", "o@example.com", "CLIENT")
        login(out, "o@example.com")
        self.assertEqual(post_json(out, url, {"status": "DONE"}).status_code, 403)
        self.assertEqual(self.db.tasks.find_one({"_id": t["_id"]})["status"], "IN_PROGRESS")

    def test_move_requires_csrf(self):
        from tests.helpers import make_client as mk, login as lg
        self.cc.post(self.w + "/tasks", data={"title": "T2"})      # before CSRF is switched on app-wide
        t = self.db.tasks.find_one({"title": "T2"})
        c = mk(csrf=True)
        lg(c, "frank@example.com")
        r = c.post(f"{self.w}/tasks/{t['_id']}/move", json={"status": "DONE"})
        self.assertIn(r.status_code, (400, 403))
        self.assertEqual(self.db.tasks.find_one({"_id": t["_id"]})["status"], "TODO")


if __name__ == "__main__":
    unittest.main()
