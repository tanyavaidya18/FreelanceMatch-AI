import unittest

from bson import ObjectId

from tests.helpers import fresh_db, logged_in_client, make_client, post_form, login

from services import skillgap_service as sg


class GapTests(unittest.TestCase):
    def setUp(self):
        self.db = fresh_db()
        sg.clear_cache()

    def test_fifty_percent_example(self):
        g = sg.analyze_gap(["Python", "Flask", "MongoDB"], ["Python", "Flask", "Docker", "AWS"])
        self.assertEqual(g["matching"], ["Python", "Flask"])
        self.assertEqual(g["missing"], ["Docker", "AWS"])
        self.assertEqual(g["match_percent"], 50)

    def test_canonical_aliases(self):
        g = sg.analyze_gap(["Node", "ReactJS", "postgres"], ["Node.js", "React", "PostgreSQL", "Go"])
        self.assertEqual(g["match_percent"], 75)
        self.assertEqual(sg.analyze_gap([], [])["match_percent"], 0)

    def test_demand_stats_seeded_and_cached(self):
        self.db.ml_processed_jobs.insert_many(
            [{"extracted_skills": ["Python", "Docker"], "skill_count": 2} for _ in range(3)] + [{"extracted_skills": ["Python"], "skill_count": 1}]
            + [{"extracted_skills": [], "skill_count": 0}])
        d = sg.demand_stats()
        self.assertEqual(d["source"], "ml_processed_jobs")
        self.assertEqual(d["skills"][0]["skill"], "Python")
        self.assertEqual(d["skills"][0]["count"], 4)
        self.db.ml_processed_jobs.insert_one({"extracted_skills": ["Rust"], "skill_count": 1})
        self.assertTrue(sg.demand_stats()["cached"])
        self.assertFalse(sg.demand_stats(force=True)["cached"])

    def test_demand_falls_back_to_projects(self):
        self.db.projects.insert_one({"title": "x", "required_skills": ["Flask", "Python"]})
        d = sg.demand_stats()
        self.assertEqual(d["source"], "platform_projects")
        self.assertEqual(sg.demand_stats(sample_size=5, force=True)["sample_size"], 1)

    def test_resources_only_official(self):
        self.assertEqual(sg.resource_for("Python")["kind"], "official")
        r = sg.resource_for("Zapier")
        self.assertIsNone(r["url"])

    def test_roadmap_and_readiness(self):
        plan = sg.roadmap(["Python", "SQL"], "Backend Developer")
        self.assertIn("Python", plan["known"])
        self.assertIn("Docker", plan["to_learn"])
        self.assertIsNone(sg.roadmap([], "Nope"))
        r = sg.readiness(["Python"], sg.analyze_gap(["Python"], ["Python", "Go"]), {"skills": []}, {"bio": "x"})
        self.assertIsNotNone(r["score"])


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.db = fresh_db()
        sg.clear_cache()
        self.client, self.uid = logged_in_client("Jane", "jane@example.com", "FREELANCER")
        self.db.freelancers.update_one({"user_id": ObjectId(self.uid)}, {"$set": {"skills": ["Python", "Flask", "MongoDB"]}})
        self.pid = self.db.projects.insert_one({"title": "Cloud API", "description": "d", "status": "OPEN",
                                                "required_skills": ["Python", "Flask", "Docker", "AWS"]}).inserted_id

    def test_dashboard_project_and_manual(self):
        html = self.client.get(f"/skills/?target=project&ref={self.pid}&interest=Backend+Developer").get_data(as_text=True)
        self.assertIn("50.0%", html)
        self.assertIn("Docker", html)
        self.assertIn("Roadmap", html)
        html = self.client.get("/skills/?target=manual&manual=Python,Go").get_data(as_text=True)
        self.assertIn("50.0%", html)
        self.assertEqual(self.client.get("/skills/").status_code, 200)
        self.assertEqual(self.client.get("/skills/api/demand").status_code, 200)

    def test_save_view_delete_report(self):
        r = post_form(self.client, "/skills/save", {"target": "project", "ref": str(self.pid)})
        self.assertEqual(r.status_code, 302)
        rep = self.db.skill_gap_reports.find_one()
        self.assertEqual(rep["match_percent"], 50)
        self.assertEqual(self.client.get(f"/skills/reports/{rep['_id']}").status_code, 200)
        self.assertIn("Cloud API", self.client.get("/skills/reports").get_data(as_text=True))
        other, _ = logged_in_client("Bob", "bob@example.com", "FREELANCER")
        self.assertEqual(other.get(f"/skills/reports/{rep['_id']}").status_code, 404)
        post_form(other, f"/skills/reports/{rep['_id']}/delete")
        self.assertEqual(self.db.skill_gap_reports.count_documents({}), 1)
        post_form(self.client, f"/skills/reports/{rep['_id']}/delete")
        self.assertEqual(self.db.skill_gap_reports.count_documents({}), 0)

    def test_roles_and_csrf(self):
        c, _ = logged_in_client("Cli", "cli@example.com", "CLIENT")
        self.assertEqual(c.get("/skills/").status_code, 403)
        strict = make_client(csrf=True)
        login(strict, "jane@example.com")
        self.assertIn(strict.post("/skills/save", data={"target": "manual", "manual": "Go"}).status_code, (400, 403))
        self.assertEqual(self.db.skill_gap_reports.count_documents({}), 0)
        self.assertEqual(make_client().get("/skills/").status_code, 302)


if __name__ == "__main__":
    unittest.main()
