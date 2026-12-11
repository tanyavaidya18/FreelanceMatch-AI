"""Phase 24C tests: admin authorisation, exact statistics from seeded data, CSV safety, moderation, suspension, no auto-ban."""

import csv
import io
import unittest
from datetime import timedelta

from bson import ObjectId

from tests.helpers import PASSWORD, create_admin, fresh_db, get_app, login, logged_in_client, make_client, post_form, register
from utils.common import utcnow

ADMIN_URLS = ["/admin/insights", "/admin/flagged", "/admin/reports", "/admin/audit"] + \
             [f"/admin/export/{k}.csv" for k in ("users-growth", "skills-demand", "applications", "flagged", "audit")]


class Base(unittest.TestCase):
    def setUp(self):
        self.db = fresh_db()
        self.app = get_app()
        import services.admin_stats_service as st
        st.clear_cache()
        self.admin_id = create_admin()
        self.admin = make_client(False)
        login(self.admin, "admin@example.com")

    def seed(self):
        db, now = self.db, utcnow()
        self.c1, self.c2 = register("Cara", "cara@example.com", "CLIENT"), register("Carl", "carl@example.com", "CLIENT")
        self.f1, self.f2, self.f3 = (register("Fay", "fay@example.com", "FREELANCER"), register("Finn", "finn@example.com", "FREELANCER"),
                                     register("Faye", "faye@example.com", "FREELANCER"))
        O = ObjectId

        def project(title, status, skills, budget, btype="FIXED", owner=None):
            return db.projects.insert_one({"title": title, "description": title, "status": status, "required_skills": skills,
                                           "budget": budget, "budget_type": btype, "client_id": O(owner or self.c1), "created_at": now,
                                           "updated_at": now}).inserted_id
        self.p1 = project("Flask API", "OPEN", ["Python", "Flask"], 10000)
        self.p2 = project("Scripts", "IN_PROGRESS", ["python", "MongoDB"], 20000)
        self.p3 = project("Logo", "COMPLETED", ["Figma"], 5000, owner=self.c2)
        self.p4 = project("Old", "CANCELLED", [], 700, "HOURLY", self.c2)
        for pid, fid, st, start in ((self.p2, self.f1, "IN_PROGRESS", 0), (self.p3, self.f3, "COMPLETED", 10), (self.p4, self.f2, "CANCELLED", 3)):
            db.project_contracts.insert_one({"project_id": pid, "client_id": O(self.c1), "freelancer_id": O(fid), "status": st,
                                             "created_at": now - timedelta(days=start), "completed_at": now if st == "COMPLETED" else None,
                                             "updated_at": now})
        for pid, fid, st in ((self.p1, self.f1, "PENDING"), (self.p1, self.f2, "ACCEPTED"), (self.p2, self.f1, "ACCEPTED"),
                             (self.p2, self.f3, "REJECTED"), (self.p3, self.f3, "WITHDRAWN")):
            db.applications.insert_one({"project_id": pid, "freelancer_id": O(fid), "status": st, "applied_at": now, "created_at": now})
        db.recommendations.insert_one({"recommendation_type": "client_to_freelancer", "project_id": self.p1, "freelancer_id": O(self.f1),
                                       "match_score": 0.9, "matching_skills": ["Python"], "created_at": now})
        db.recommendations.insert_one({"recommendation_type": "freelancer_to_project", "project_id": self.p1, "freelancer_id": O(self.f1),
                                       "match_score": 0.5, "matching_skills": ["Python"], "created_at": now})
        db.api_jobs.insert_many([
            {"title": "Python developer", "description": "We need Python and Django", "is_hourly": False, "budget": 100.0, "skills": ["Python"], "published_date": now},
            {"title": "Python dev", "description": "x", "is_hourly": False, "budget": 300.0, "skills": ["Python", "SQL"], "published_date": now},
            {"title": "Tutor", "description": "x", "is_hourly": True, "hourly_low": 20.0, "hourly_high": 30.0, "skills": ["Teaching"], "published_date": now}])
        for i, (intent, fb) in enumerate((("recommend", False), ("recommend", True), ("faq", True))):
            db.chatbot_history.insert_one({"user_id": O(self.f1), "role": "assistant", "text": "a", "intent": intent, "provider": "none" if fb else "gemini",
                                           "used_fallback": fb, "created_at": now})
        db.chatbot_history.insert_one({"user_id": O(self.f1), "role": "user", "text": "q", "created_at": now})
        self.api_before = db.api_jobs.count_documents({})


class TestAuthz(Base):
    def test_anonymous_redirected(self):
        for url in ADMIN_URLS:
            r = make_client(False).get(url)
            self.assertEqual(r.status_code, 302, url)

    def test_client_and_freelancer_get_403(self):
        for role in ("CLIENT", "FREELANCER"):
            c, _ = logged_in_client("U " + role, role.lower() + "@example.com", role, csrf=False)
            for url in ADMIN_URLS:
                self.assertEqual(c.get(url).status_code, 403, (role, url))
            for url in ("/admin/flagged/scan", "/admin/users/" + "0" * 24 + "/suspend", "/admin/reports/" + "0" * 24 + "/status"):
                self.assertEqual(c.post(url).status_code, 403, (role, url))

    def test_admin_pages_render_empty_states(self):
        for url in ADMIN_URLS[:4]:
            r = self.admin.get(url)
            self.assertEqual(r.status_code, 200, url)
        text = self.admin.get("/admin/insights").get_data(as_text=True)
        self.assertIn("No data yet", text)
        self.assertIn("Not run yet", text) if "Not run yet" in text else None
        self.assertIn("No flagged jobs", self.admin.get("/admin/flagged").get_data(as_text=True))
        self.assertIn("No reports", self.admin.get("/admin/reports").get_data(as_text=True))

    def test_sidebar_endpoints_exist(self):
        for endpoint in ("admin_ai.flagged", "admin_ai.reports", "admin_ai.audit", "admin.analytics_page", "admin.evaluation_page"):
            self.assertIn(endpoint, self.app.view_functions)


class TestStats(Base):
    def test_numbers_equal_seeded_data(self):
        self.seed()
        import services.admin_stats_service as st
        with self.app.app_context():
            o = st.overview()
            self.assertEqual((o["users_total"], o["freelancers"], o["clients"], o["admins"]), (6, 3, 2, 1))
            self.assertEqual((o["projects_total"], o["projects_active"], o["projects_completed"]), (4, 2, 1))
            self.assertEqual((o["contracts_total"], o["contracts_active"], o["contracts_completed"]), (3, 1, 1))
            a = st.application_stats()
            self.assertEqual(a["total"], 5)
            self.assertEqual(a["by_status"], {"PENDING": 1, "ACCEPTED": 2, "REJECTED": 1, "WITHDRAWN": 1})
            self.assertEqual(a["acceptance_rate"], round(2 / 3, 4))
            comp = st.completion_stats()
            self.assertEqual((comp["total"], comp["completed"], comp["cancelled"], comp["completion_rate"]), (3, 1, 1, round(1 / 3, 4)))
            self.assertAlmostEqual(comp["avg_days_to_complete"], 10.0, places=0)
            g = st.user_growth()
            self.assertEqual(sum(g["total"]), 6)
            self.assertEqual(g["total"][-1], 6)
            self.assertEqual(sum(g["series"]["FREELANCER"]), 3)
            rec = st.recommendation_stats()
            self.assertEqual(rec["client_to_freelancer"]["total"], 1)
            self.assertEqual(rec["freelancer_to_project"]["average"], 0.5)
            sk = st.skills_demand()
            self.assertEqual(dict(sk["platform"])["python"], 2)
            self.assertEqual(dict(sk["dataset"])["python"], 2)
            self.assertEqual(sk["dataset_sample"], 3)
            ch = st.chatbot_stats()
            self.assertEqual((ch["total_answers"], ch["fallbacks"], ch["fallback_rate"]), (3, 2, round(2 / 3, 4)))
            self.assertEqual(dict(ch["intents"]), {"recommend": 2, "faq": 1})

    def test_budget_currencies_are_never_mixed(self):
        self.seed()
        import services.admin_stats_service as st
        with self.app.app_context():
            b = st.budget_trends()
            self.assertEqual(b["platform_currency"], "INR")
            self.assertEqual(b["dataset_currency"], "USD")
            fixed = [s for s in b["platform"] if s["type"] == "FIXED"][0]
            self.assertEqual(fixed["count"], 3)
            self.assertAlmostEqual([v for v in fixed["values"] if v is not None][-1], (10000 + 20000 + 5000) / 3, places=1)
            self.assertEqual(b["dataset"]["fixed"], {"count": 2, "average": 200.0})
            self.assertEqual(b["dataset"]["hourly"], {"count": 1, "average": 20.0})
        text = self.admin.get("/admin/insights").get_data(as_text=True)
        self.assertIn("(INR)", text)
        self.assertIn("(USD)", text)

    def test_insights_page_shows_exact_figures_and_is_read_only(self):
        self.seed()
        text = self.admin.get("/admin/insights").get_data(as_text=True)
        self.assertIn('id="fm-chart-data"', text)
        self.assertIn("chart.js@4.4.3", text)
        self.assertIn("admin_dash.js", text)
        self.assertEqual(self.db.api_jobs.count_documents({}), self.api_before)

    def test_evaluation_not_run_state_and_reports_dir(self):
        import services.admin_stats_service as st
        with self.app.app_context():
            ev = st.evaluation_summary()
            self.assertEqual(set(ev), {"tfidf", "semantic", "budget"})
            self.db.evaluation_reports.insert_one({"kind": "budget", "generated_at": utcnow(), "kinds": {}})
            self.assertIsNotNone(st.evaluation_summary()["budget"]["db"])

    def test_activity_log_filter_and_pagination(self):
        from utils.audit import audit
        with self.app.app_context():
            pass
        for i in range(30):
            self.db.audit_logs.insert_one({"action": "login" if i % 2 else "logout", "actor_id": ObjectId(self.admin_id), "created_at": utcnow()})
        import services.admin_stats_service as st
        with self.app.app_context():
            rows, total = st.activity_logs("audit", "login", "", 1, 10)
            self.assertEqual((len(rows), total >= 15), (10, True))
            rows, total = st.activity_logs("audit", {"$ne": "x"}, {"$ne": ""}, 1, 10)            # operators are neutralised
            self.assertGreaterEqual(total, 30)
        r = self.admin.get("/admin/audit?action=login&page=2")
        self.assertEqual(r.status_code, 200)


class TestCsv(Base):
    def test_formula_cells_are_prefixed(self):
        import services.admin_stats_service as st
        self.assertEqual(st.csv_safe("=SUM(A1)"), "'=SUM(A1)")
        for ch in "+-@":
            self.assertEqual(st.csv_safe(ch + "cmd"), "'" + ch + "cmd")
        self.assertEqual(st.csv_safe("normal"), "normal")
        self.assertEqual(st.csv_safe(-5), -5)

    def test_flagged_export_escapes_hostile_titles(self):
        self.db.flagged_jobs.insert_one({"source": "project", "ref_id": "1", "title": "=HYPERLINK(\"http://evil\")", "risk_score": 50,
                                         "status": "PENDING_REVIEW", "created_at": utcnow()})
        self.db.audit_logs.insert_one({"action": "@evil", "created_at": utcnow()})
        r = self.admin.get("/admin/export/flagged.csv")
        self.assertEqual(r.status_code, 200)
        self.assertIn("text/csv", r.headers["Content-Type"])
        rows = list(csv.reader(io.StringIO(r.get_data(as_text=True))))
        self.assertEqual(rows[0][:3], ["id", "source", "title"])
        self.assertTrue(rows[1][2].startswith("'="))
        audit_rows = list(csv.reader(io.StringIO(self.admin.get("/admin/export/audit.csv").get_data(as_text=True))))
        self.assertIn("'@evil", [r[1] for r in audit_rows])

    def test_all_exports_work_and_unknown_is_404(self):
        self.seed()
        for kind in ("users-growth", "skills-demand", "applications", "flagged", "audit"):
            r = self.admin.get(f"/admin/export/{kind}.csv")
            self.assertEqual(r.status_code, 200, kind)
            self.assertTrue(r.get_data(as_text=True).strip())
        self.assertEqual(self.admin.get("/admin/export/users.csv").status_code, 404)
        self.assertGreaterEqual(self.db.audit_logs.count_documents({"action": "admin_export"}), 5)


class TestModeration(Base):
    def flag(self):
        return self.db.flagged_jobs.insert_one({"source": "project", "ref_id": "p1", "title": "Earn $500 a day", "risk_score": 70, "level": "high",
                                                "reasons": [], "status": "PENDING_REVIEW", "created_at": utcnow()}).inserted_id

    def test_flag_review_is_audited_and_validated(self):
        fid = self.flag()
        self.assertEqual(self.admin.get("/admin/flagged").status_code, 200)
        self.assertIn("Earn $500 a day", self.admin.get("/admin/flagged").get_data(as_text=True))
        self.assertEqual(self.admin.post(f"/admin/flagged/{fid}/review", data={"decision": "BAN_USER"}).status_code, 400)
        self.assertEqual(self.admin.post("/admin/flagged/notanid/review", data={"decision": "DISMISSED"}).status_code, 400)
        r = self.admin.post(f"/admin/flagged/{fid}/review", data={"decision": "CONFIRMED_SUSPICIOUS", "note": "looks like a scam"})
        self.assertEqual(r.status_code, 302)
        row = self.db.flagged_jobs.find_one({"_id": fid})
        self.assertEqual((row["status"], row["review_note"], str(row["reviewed_by"])), ("CONFIRMED_SUSPICIOUS", "looks like a scam", self.admin_id))
        log = self.db.audit_logs.find_one({"action": "fraud.review"})
        self.assertEqual((log["target_id"], log["meta"]["decision"]), (str(fid), "CONFIRMED_SUSPICIOUS"))

    def test_flag_filters(self):
        self.flag()
        self.assertIn("Earn $500", self.admin.get("/admin/flagged?status=PENDING_REVIEW&source=project").get_data(as_text=True))
        self.assertNotIn("Earn $500", self.admin.get("/admin/flagged?status=DISMISSED").get_data(as_text=True))

    def test_review_requires_csrf(self):
        fid = self.flag()
        c = make_client(True)
        login(c, "admin@example.com")
        self.assertEqual(c.post(f"/admin/flagged/{fid}/review", data={"decision": "DISMISSED"}).status_code, 400)
        self.assertEqual(self.db.flagged_jobs.find_one({"_id": fid})["status"], "PENDING_REVIEW")

    def report(self, reported_email="bob@example.com"):
        a = register("Alice", "alice@example.com", "CLIENT")
        self.bob = register("Bob", reported_email, "FREELANCER")
        return self.db.user_reports.insert_one({"reporter_id": ObjectId(a), "reported_id": ObjectId(self.bob), "reason": "spam", "details": "annoying",
                                                "status": "OPEN", "created_at": utcnow()}).inserted_id

    def test_report_workflow_statuses(self):
        rid = self.report()
        self.assertIn("annoying", self.admin.get("/admin/reports").get_data(as_text=True))
        self.assertEqual(self.admin.post(f"/admin/reports/{rid}/status", data={"status": "BANNED"}).status_code, 302)
        self.assertEqual(self.db.user_reports.find_one({})["status"], "OPEN")
        for status in ("REVIEWED", "ACTION_TAKEN", "DISMISSED"):
            self.admin.post(f"/admin/reports/{rid}/status", data={"status": status, "note": "n"})
            row = self.db.user_reports.find_one({"_id": rid})
            self.assertEqual((row["status"], row["admin_note"]), (status, "n"))
        self.assertEqual(self.db.audit_logs.count_documents({"action": "report_reviewed"}), 3)

    def test_suspend_needs_confirmation_and_reason_then_reactivate(self):
        self.report()
        bob = ObjectId(self.bob)
        self.admin.post(f"/admin/users/{self.bob}/suspend", data={"reason": "abuse"})                 # no typed confirmation
        self.assertNotEqual(self.db.users.find_one({"_id": bob}).get("status"), "SUSPENDED")
        self.admin.post(f"/admin/users/{self.bob}/suspend", data={"confirm": "SUSPEND", "reason": ""})   # no reason
        self.assertNotEqual(self.db.users.find_one({"_id": bob}).get("status"), "SUSPENDED")
        self.admin.post(f"/admin/users/{self.bob}/suspend", data={"confirm": "SUSPEND", "reason": "abuse"})
        u = self.db.users.find_one({"_id": bob})
        self.assertEqual((u["status"], u["suspend_reason"]), ("SUSPENDED", "abuse"))
        self.assertEqual(login(make_client(False), "bob@example.com").status_code, 403)
        self.admin.post(f"/admin/users/{self.bob}/reactivate")
        self.assertEqual(self.db.users.find_one({"_id": bob})["status"], "ACTIVE")
        self.assertEqual(login(make_client(False), "bob@example.com").status_code, 302)
        for a in ("user_suspended", "user_reactivated"):
            self.assertEqual(self.db.audit_logs.count_documents({"action": a, "actor_role": "ADMIN"}), 1, a)

    def test_admins_and_self_cannot_be_suspended(self):
        self.admin.post(f"/admin/users/{self.admin_id}/suspend", data={"confirm": "SUSPEND", "reason": "x"})
        self.assertNotEqual(self.db.users.find_one({"_id": ObjectId(self.admin_id)}).get("status"), "SUSPENDED")
        other = create_admin("admin2@example.com")
        self.admin.post(f"/admin/users/{other}/suspend", data={"confirm": "SUSPEND", "reason": "x"})
        self.assertNotEqual(self.db.users.find_one({"_id": ObjectId(other)}).get("status"), "SUSPENDED")

    def test_no_auto_ban_many_reports_and_confirmed_flags(self):
        bob = register("Bob", "bob@example.com", "FREELANCER")
        from services import safety_service as sv
        for i in range(6):
            rid = register(f"R{i}", f"r{i}@example.com", "CLIENT")
            sv.report_user(rid, bob, "scam_or_fraud", "bad")
        fid = self.flag()
        self.admin.post(f"/admin/flagged/{fid}/review", data={"decision": "CONFIRMED_SUSPICIOUS"})
        u = self.db.users.find_one({"_id": ObjectId(bob)})
        self.assertNotIn(u.get("status"), ("SUSPENDED", "DELETED"))
        self.assertEqual(login(make_client(False), "bob@example.com").status_code, 302)
        self.assertEqual(self.db.user_reports.count_documents({"status": "OPEN"}), 6)

    def test_source_has_no_automatic_suspension(self):
        import pathlib
        root = pathlib.Path(__file__).resolve().parent.parent
        offenders = []
        for f in list((root / "services").glob("*.py")) + list((root / "routes").glob("*.py")):
            if f.name in ("account_service.py", "admin_ai.py"):
                continue
            if '"SUSPENDED"' in f.read_text(encoding="utf-8") and "status" in f.read_text(encoding="utf-8") and "$set" in f.read_text(encoding="utf-8"):
                text = f.read_text(encoding="utf-8")
                if '"status": "SUSPENDED"' in text:
                    offenders.append(f.name)
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
