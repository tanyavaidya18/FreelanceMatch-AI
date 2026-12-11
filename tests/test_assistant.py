"""Phase 19 writing assistant tests. No network; in-memory database."""
import re
import unittest
from datetime import datetime, timezone
from unittest import mock

from config import Config
from services import assistant_service as asv
from tests.helpers import fresh_db, logged_in_client, post_json


def now():
    return datetime.now(timezone.utc)


PLACEHOLDER = re.compile(r"\[[^\]\n]{1,50}\]|\{\{?[^}\n]{1,50}\}?\}|<[A-Z][A-Za-z ]{1,30}>")


class Base(unittest.TestCase):
    def setUp(self):
        self.db = fresh_db()
        self.c, self.cid = logged_in_client("Cara Client", "cara@example.com", "CLIENT")
        self.f, self.fid = logged_in_client("Fred Freelancer", "fred@example.com", "FREELANCER")
        self.f2, self.fid2 = logged_in_client("Zed Other", "zed@example.com", "FREELANCER")
        oid = self.db.users.find_one({"email": "fred@example.com"})["_id"]
        self.db.freelancers.update_one({"user_id": oid}, {"$set": {"skills": ["Python", "Flask"], "professional_title": "Backend Developer",
                                                                    "experience_years": 3, "bio": "I build APIs for small teams."}}, upsert=True)
        client_oid = self.db.users.find_one({"email": "cara@example.com"})["_id"]
        self.proj = self.db.projects.insert_one({"title": "Inventory API", "description": "Build a Flask REST API with Docker and PostgreSQL",
                                                 "required_skills": ["Python", "Flask", "Docker"], "budget": 30000, "status": "OPEN",
                                                 "budget_type": "FIXED", "client_id": client_oid, "created_at": now()}).inserted_id

    def gen(self, http, kind, **params):
        r = post_json(http, "/assistant/generate", {"kind": kind, **params})
        return r.status_code, r.get_json()


class GenerationTests(Base):
    def test_page_roles(self):
        for http in (self.f, self.c):
            r = http.get("/assistant/")
            self.assertEqual(r.status_code, 200)
        self.assertIn("Proposal", self.f.get("/assistant/").get_data(as_text=True))
        self.assertIn("Interview questions", self.c.get("/assistant/").get_data(as_text=True))
        self.assertNotIn("Interview questions", self.f.get("/assistant/").get_data(as_text=True))

    def test_proposal_template_uses_only_profile(self):
        for tone in asv.TONES:
            st, d = self.gen(self.f, "proposal", target_type="project", project_id=str(self.proj), tone=tone)
            self.assertEqual(st, 200)
            self.assertEqual(d["origin"], "template"); self.assertIn("Template", d["origin_label"])
            self.assertFalse(PLACEHOLDER.search(d["text"]), d["text"])
            self.assertNotRegex(d["text"], r"(?i)certif|degree|award")
            self.assertNotRegex(d["text"], r"(?i)\b(?:[4-9]|\d\d)\+?\s*years")
            self.assertIn("Python", d["text"]); self.assertEqual(d["warnings"], [])
            self.assertEqual(d["target"]["id"], str(self.proj))

    def test_all_freelancer_and_client_tools_no_placeholders(self):
        cases_f = {"cover_letter": dict(target_type="paste", pasted="We need a Python developer to build a Flask API."),
                   "improve_bio": {}, "portfolio_desc": dict(title="Shop API", details="Built an API for a shop", skills="Python"),
                   "improve_proposal": dict(draft="Hi, I can do this. I have 10 years of experience and am certified.")}
        for kind, p in cases_f.items():
            st, d = self.gen(self.f, kind, **p)
            self.assertEqual(st, 200, (kind, d)); self.assertFalse(PLACEHOLDER.search(d["text"]), kind)
        cases_c = {"project_description": dict(title="Online store", skills="Python, Flask", details="Needs payments"),
                   "requirements": dict(title="Online store", skills="Python"), "skills_list": dict(title="Flask web app with MongoDB"),
                   "improve_posting": dict(draft="need website fast"), "interview_questions": dict(title="Online store", skills="Python")}
        for kind, p in cases_c.items():
            st, d = self.gen(self.c, kind, **p)
            self.assertEqual(st, 200, (kind, d)); self.assertFalse(PLACEHOLDER.search(d["text"]), kind)

    def test_claim_check_flags_unsupported(self):
        st, d = self.gen(self.f, "improve_proposal", draft="I am a certified expert with 10 years of experience in Rust and a master's degree.")
        self.assertEqual(d["origin"], "rules")
        joined = " ".join(d["warnings"])
        self.assertIn("10 years", joined); self.assertIn("certification", joined); self.assertIn("degree", joined)
        self.assertTrue(d["suggestions"])

    def test_llm_output_post_checked_and_prompt_private(self):
        fake = mock.Mock(); fake.status_code = 200
        fake.json.return_value = {"choices": [{"message": {"content": "I am a certified engineer with 12 years of Python experience. Regards"}}]}
        with mock.patch.multiple(Config, AI_PROVIDER="openai", OPENAI_API_KEY="sk-x"), mock.patch("requests.post", return_value=fake) as post:
            st, d = self.gen(self.f, "proposal", target_type="project", project_id=str(self.proj))
        self.assertEqual(d["origin"], "llm"); self.assertIn("openai", d["origin_label"])
        self.assertTrue(any("12 years" in w for w in d["warnings"])); self.assertTrue(any("certification" in w for w in d["warnings"]))
        sent = str(post.call_args)
        self.assertNotIn("fred@example.com", sent); self.assertNotIn("Fred", sent); self.assertIn("Backend Developer", sent)
        self.assertIn("do not mention any", sent)

    def test_llm_failure_falls_back_to_template(self):
        for status in (429, 500):
            fake = mock.Mock(); fake.status_code = status
            with mock.patch.multiple(Config, AI_PROVIDER="gemini", GEMINI_API_KEY="k"), mock.patch("requests.post", return_value=fake):
                st, d = self.gen(self.f, "proposal", target_type="project", project_id=str(self.proj))
            self.assertEqual((st, d["origin"]), (200, "template")); self.assertTrue(d["note"])

    def test_placeholder_from_llm_rejected(self):
        fake = mock.Mock(); fake.status_code = 200
        fake.json.return_value = {"choices": [{"message": {"content": "Dear [Client Name], hello"}}]}
        with mock.patch.multiple(Config, AI_PROVIDER="openai", OPENAI_API_KEY="k"), mock.patch("requests.post", return_value=fake):
            st, d = self.gen(self.f, "proposal", target_type="project", project_id=str(self.proj))
        self.assertEqual(d["origin"], "template")

    def test_role_gating_and_validation(self):
        self.assertEqual(self.gen(self.c, "proposal", target_type="paste", pasted="x" * 40)[0], 403)
        self.assertEqual(self.gen(self.f, "interview_questions", title="x")[0], 403)
        self.assertEqual(self.gen(self.f, "proposal", target_type="project", project_id="nope")[0], 400)
        self.assertEqual(self.gen(self.f, "nonsense")[0], 403)

    def test_profile_required_no_invention(self):
        st, d = self.gen(self.f2, "proposal", target_type="paste", pasted="We need a Python developer for our API work.")
        self.assertEqual(st, 400); self.assertIn("profile", d["error"])

    def test_rate_limit_and_csrf(self):
        raw = self.f.post("/assistant/generate", json={"kind": "improve_bio"})
        self.assertIn(raw.status_code, (400, 403))
        codes = [self.gen(self.f, "improve_bio")[0] for _ in range(17)]
        self.assertEqual(codes[-1], 429)


class SavedTests(Base):
    def test_save_list_delete_authorisation(self):
        st, d = self.gen(self.f, "proposal", target_type="project", project_id=str(self.proj))
        r = post_json(self.f, "/assistant/save", {"kind": "proposal", "text": d["text"] + " edited", "origin": d["origin"], "target": d["target"]})
        sid = r.get_json()["id"]
        self.assertEqual(self.db.saved_content.count_documents({}), 1)
        self.assertEqual(len(self.f.get("/assistant/saved").get_json()["items"]), 1)
        self.assertEqual(self.f2.get("/assistant/saved").get_json()["items"], [])
        self.assertEqual(post_json(self.f2, f"/assistant/saved/{sid}/delete").status_code, 404)
        self.assertEqual(self.db.saved_content.count_documents({}), 1)
        self.assertEqual(post_json(self.f, f"/assistant/saved/{sid}/delete").status_code, 200)
        self.assertEqual(self.db.saved_content.count_documents({}), 0)

    def test_save_role_kind_gating_and_csrf(self):
        self.assertEqual(post_json(self.c, "/assistant/save", {"kind": "proposal", "text": "hello there"}).status_code, 403)
        self.assertEqual(post_json(self.f, "/assistant/save", {"kind": "proposal", "text": ""}).status_code, 400)
        self.assertIn(self.f.post("/assistant/save", json={"kind": "proposal", "text": "x"}).status_code, (400, 403))
        self.assertEqual(self.db.saved_content.count_documents({}), 0)

    def test_use_in_application_form_prefills_owned_draft_only(self):
        sid = post_json(self.f, "/assistant/save", {"kind": "proposal", "text": "My saved proposal text for the form " * 2,
                                                     "target": {"type": "project", "id": str(self.proj)}}).get_json()["id"]
        html = self.f.get(f"/applications/apply/{self.proj}?draft={sid}").get_data(as_text=True)
        self.assertIn("My saved proposal text for the form", html)
        self.assertEqual(self.db.applications.count_documents({}), 0)           # never auto-submitted
        other = self.f2.get(f"/applications/apply/{self.proj}?draft={sid}").get_data(as_text=True)
        self.assertNotIn("My saved proposal text", other)


if __name__ == "__main__":
    unittest.main()
