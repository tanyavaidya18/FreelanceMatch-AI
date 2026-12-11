"""Phase 23B tests: rule-based fraud scoring. These are RULE unit tests on hand-written examples, not an accuracy claim."""
import unittest

from tests.helpers import create_admin, fresh_db, logged_in_client, make_client, post_form, post_json  # noqa: F401
from services import fraud_service as fs

SCAMS = {
    "advance": ("Data entry - earn $500 per day!!!", "No experience needed. Pay a registration fee of $20 first. Contact us on Telegram."),
    "sensitive": ("Online assistant", "Send your SSN and bank account details and passport copy so we can set up payroll."),
    "giftcard": ("Personal assistant needed", "You will be paid in gift cards or bitcoin. Details at http://bit.ly/abc123"),
}
LEGIT = {
    "flask": ("Build a Flask REST API", "We need a backend developer to build a REST API with Flask and MongoDB, including authentication, tests and documentation. Deliver within four weeks."),
    "logo": ("Logo design for a bakery", "Looking for a designer to create a simple logo and colour palette for our local bakery. Please share portfolio samples via the platform."),
}


class RuleTests(unittest.TestCase):
    def setUp(self):
        fresh_db()

    def test_scams_flagged_legit_not(self):
        for k, (t, d) in SCAMS.items():
            r = fs.assess(t, d)
            self.assertTrue(r["flagged"], k)
            self.assertGreaterEqual(r["risk_score"], fs.FLAG_THRESHOLD, k)
            self.assertEqual(r["method"], "rule-based")
            self.assertTrue(r["reasons"])
        for k, (t, d) in LEGIT.items():
            r = fs.assess(t, d, 500, "FIXED")
            self.assertFalse(r["flagged"], (k, r["reasons"]))
            self.assertEqual(r["level"], "low")

    def test_contract_shape(self):
        r = fs.assess("x", "y")
        self.assertEqual(set(r), {"risk_score", "level", "reasons", "method", "flagged"})
        for reason in fs.assess(*SCAMS["advance"])["reasons"]:
            self.assertEqual(set(reason), {"code", "label", "detail", "weight"})

    def test_individual_rules(self):
        codes = lambda t, d: {x["code"] for x in fs.assess(t, d)["reasons"]}
        self.assertIn("advance_payment", codes("Job", "You must pay a training fee before starting work today."))
        self.assertIn("suspicious_link", codes("Job", "Apply at http://bit.ly/xyz now"))
        self.assertIn("offplatform_contact", codes("Job", "Message me on WhatsApp to continue"))
        self.assertIn("odd_payment_method", codes("Job", "Payment by wire transfer or crypto"))
        self.assertIn("sensitive_info", codes("Job", "Please send your passport and OTP"))
        self.assertIn("shouting", codes("URGENT HIRING NOW ALL CAPS TEXT HERE!!!", "APPLY NOW AND EARN QUICKLY WITH US!!!"))
        self.assertIn("spam_text", codes("Job", "work from home work from home work from home work from home work from home work from home"))
        self.assertIn("misleading_requirements", codes("Job", "No experience needed but you need 10 years experience as an expert."))
        self.assertIn("unrealistic_pay", [x["code"] for x in fs.assess("Job", "ok", 900, "HOURLY")["reasons"]])

    def test_cap_at_100(self):
        text = ("Pay a registration fee. Send SSN and bank account and password. gift card bitcoin. Telegram. "
                "http://bit.ly/a earn $1000 per day guaranteed income!!!! within 1 hour no experience needed expert required")
        r = fs.assess("EARN EASY MONEY", text)
        self.assertEqual(r["risk_score"], 100)
        self.assertEqual(r["level"], "high")

    def test_duplicate_text(self):
        t, d = SCAMS["giftcard"]
        fs.screen_project({"_id": __import__("bson").ObjectId(), "title": t, "description": d})
        r = fs.assess(t, d, extra={"ref_id": "other"})
        self.assertIn("duplicate_text", [x["code"] for x in r["reasons"]])


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.db = fresh_db()

    def _project(self, title, desc):
        from bson import ObjectId
        pid = self.db.projects.insert_one({"title": title, "description": desc, "status": "OPEN", "client_id": ObjectId()}).inserted_id
        return pid

    def test_flag_lifecycle_and_no_auto_ban(self):
        pid = self._project(*SCAMS["advance"])
        r = fs.screen_project(pid)
        self.assertTrue(r["flagged"])
        fs.screen_project(pid)
        self.assertEqual(self.db.flagged_jobs.count_documents({}), 1)       # upsert, not duplicate
        flag = self.db.flagged_jobs.find_one()
        self.assertEqual(flag["status"], "PENDING_REVIEW")
        self.assertEqual(flag["source"], "project")
        admin = create_admin()
        self.assertTrue(fs.review_flag(str(flag["_id"]), admin, "CONFIRMED_SUSPICIOUS", "looks bad"))
        flag = fs.get_flag(str(flag["_id"]))
        self.assertEqual(flag["status"], "CONFIRMED_SUSPICIOUS")
        self.assertEqual(flag["review_note"], "looks bad")
        self.assertIsNotNone(flag["reviewed_at"])
        self.assertEqual(self.db.audit_logs.count_documents({"action": "fraud.review"}), 1)
        # decision kept on rescreen with unchanged text
        fs.screen_project(pid)
        self.assertEqual(fs.get_flag(str(flag["_id"]))["status"], "CONFIRMED_SUSPICIOUS")
        # material text change reopens it
        self.db.projects.update_one({"_id": pid}, {"$set": {"description": "Pay a registration fee first. Message on Telegram. Send your passport."}})
        fs.screen_project(pid)
        self.assertEqual(fs.get_flag(str(flag["_id"]))["status"], "PENDING_REVIEW")
        # project untouched, no user banned
        self.assertEqual(self.db.projects.find_one({"_id": pid})["status"], "OPEN")
        self.assertEqual(self.db.users.count_documents({"banned": True}) + self.db.users.count_documents({"is_banned": True}), 0)

    def test_review_validation_and_counts(self):
        pid = self._project(*SCAMS["sensitive"])
        fs.screen_project(pid)
        fid = str(self.db.flagged_jobs.find_one()["_id"])
        self.assertFalse(fs.review_flag(fid, create_admin(), "BAN_USER"))
        self.assertFalse(fs.review_flag("nothex", "x", "DISMISSED"))
        self.assertEqual(fs.flag_counts()["PENDING_REVIEW"], 1)
        fs.review_flag(fid, create_admin("a2@example.com"), "DISMISSED")
        c = fs.flag_counts()
        self.assertEqual((c["DISMISSED"], c["PENDING_REVIEW"], c["total"]), (1, 0, 1))
        items, total = fs.list_flags(status="DISMISSED")
        self.assertEqual(total, 1)

    def test_legit_not_flagged_and_scans(self):
        self._project(*LEGIT["flask"])
        self._project(*SCAMS["advance"])
        res = fs.scan_projects()
        self.assertEqual((res["scanned"], res["flagged"]), (2, 1))
        self.db.api_jobs.insert_many([{"title": SCAMS["giftcard"][0], "description": SCAMS["giftcard"][1]},
                                      {"title": LEGIT["logo"][0], "description": LEGIT["logo"][1]}])
        before = self.db.api_jobs.count_documents({})
        res = fs.scan_api_jobs(limit=10)
        self.assertEqual((res["scanned"], res["flagged"]), (2, 1))
        self.assertEqual(self.db.api_jobs.count_documents({}), before)
        items, total = fs.list_flags(source="api_job")
        self.assertEqual(items[0]["ref_id"], str(self.db.api_jobs.find_one({"title": SCAMS["giftcard"][0]})["_id"]))

    def test_posting_never_blocked(self):
        import services.project_service as ps
        import services.fraud_service as f
        orig = f.screen_project
        f.screen_project = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
        try:
            ps._screen_safely("x")
        finally:
            f.screen_project = orig


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.db = fresh_db()

    def test_owner_only_badge_and_preview(self):
        owner, oid = logged_in_client("Owner", "o@example.com", "CLIENT")
        other, _ = logged_in_client("Other", "c@example.com", "CLIENT")
        free, _ = logged_in_client("Free", "f@example.com", "FREELANCER")
        from bson import ObjectId
        pid = self.db.projects.insert_one({"title": SCAMS["advance"][0], "description": SCAMS["advance"][1], "status": "OPEN",
                                           "client_id": ObjectId(oid), "required_skills": [], "budget": 10, "budget_type": "FIXED"}).inserted_id
        html = owner.get(f"/client/projects/{pid}").get_data(as_text=True)
        self.assertIn("Posting check", html)
        self.assertIn("Rule-based check", html)
        for c in (other, free):
            self.assertNotIn("Posting check", c.get(f"/projects/{pid}").get_data(as_text=True))
        # preview endpoint: client only
        r = post_json(owner, "/budget/api/risk", {"title": SCAMS["advance"][0], "description": SCAMS["advance"][1]})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["risk"]["method"], "rule-based")
        self.assertEqual(post_json(free, "/budget/api/risk", {"title": "a", "description": "b"}).status_code, 403)
        self.assertEqual(post_json(owner, "/budget/api/risk", {}).status_code, 400)

    def test_csrf_required(self):
        c, _ = logged_in_client("Owner", "o@example.com", "CLIENT")
        r = c.post("/budget/api/risk", json={"title": "a", "description": "b"})
        self.assertIn(r.status_code, (400, 403))


if __name__ == "__main__":
    unittest.main()
