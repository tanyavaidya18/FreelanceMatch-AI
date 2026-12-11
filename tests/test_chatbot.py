"""Phase 17 chatbot tests. No network (requests is mocked), in-memory mongomock database."""
import unittest
from datetime import datetime, timezone
from unittest import mock

from tests.helpers import fresh_db, logged_in_client, make_client, post_json, register, login, create_admin
from config import Config
from services import chatbot_service as cb, llm_service


def now():
    return datetime.now(timezone.utc)


class Base(unittest.TestCase):
    def setUp(self):
        self.db = fresh_db()
        self.client_http, self.cid = logged_in_client("Cara Client", "cara@example.com", "CLIENT")
        self.cid_oid = self.db.users.find_one({"email": "cara@example.com"})["_id"]
        self.f_http, self.fid = logged_in_client("Fred Freelancer", "fred@example.com", "FREELANCER")
        self.f_oid = self.db.users.find_one({"email": "fred@example.com"})["_id"]
        self.db.freelancers.update_one({"user_id": self.f_oid}, {"$set": {
            "skills": ["Python", "Flask"], "professional_title": "Backend Developer", "experience_years": 3,
            "bio": "I build APIs.", "hourly_rate": 20, "category": "Web Development"}}, upsert=True)
        g_http, gid = logged_in_client("Gina Dev", "gina@example.com", "FREELANCER")
        g_oid = self.db.users.find_one({"email": "gina@example.com"})["_id"]
        self.db.freelancers.update_one({"user_id": g_oid}, {"$set": {
            "skills": ["Flask", "MongoDB", "Python"], "professional_title": "API Engineer", "experience_years": 5,
            "hourly_rate": 30, "phone": "999", "bio": "x"}}, upsert=True)
        self.db.freelancers.update_one({"user_id": self.f_oid}, {"$set": {"phone": "123"}})
        self.p_cheap = self.db.projects.insert_one({"title": "Python scraper", "description": "Scrape sites with Python", "required_skills": ["Python"],
                                                    "budget": 15000, "budget_type": "FIXED", "status": "OPEN", "client_id": self.cid_oid,
                                                    "category": "Web Development", "created_at": now()}).inserted_id
        self.p_dear = self.db.projects.insert_one({"title": "Python platform", "description": "Big", "required_skills": ["Python", "Docker", "AWS"],
                                                   "budget": 90000, "budget_type": "FIXED", "status": "OPEN", "client_id": self.cid_oid,
                                                   "created_at": now()}).inserted_id
        other = self.db.users.insert_one({"name": "Other", "email": "o@example.com", "role": "CLIENT"}).inserted_id
        self.p_other = self.db.projects.insert_one({"title": "Other client secret", "description": "d", "required_skills": ["Python"],
                                                    "budget": 1000, "status": "OPEN", "client_id": other, "created_at": now()}).inserted_id
        self.job = self.db.api_jobs.insert_one({"title": "Remote Machine Learning Engineer", "description": "Remote machine learning work with Python",
                                                "is_hourly": False, "budget": 500, "published_date": now()}).inserted_id
        self.db.ml_processed_jobs.insert_one({"source_id": self.job, "listed_skills": ["Machine Learning", "Python"]})


class ParserTests(unittest.TestCase):
    def test_budget_formats(self):
        for text, exp in [("under ₹20,000", (20000, "INR")), ("below Rs 20k", (20000, "INR")), ("less than 2 lakh", (200000, "INR")),
                          ("up to INR 50000", (50000, "INR")), ("under $500", (500, "USD")), ("max 1.5k usd", (1500, "USD"))]:
            b = cb.parse_budget(text)
            self.assertEqual((b["max"], b["currency"]), (exp[0], exp[1]), text)
        self.assertEqual(cb.parse_budget("over ₹5k")["min"], 5000)
        self.assertIsNone(cb.parse_budget("I have 5 years"))

    def test_intents(self):
        self.assertEqual(cb.parse("Find Python projects under ₹20,000")["intent"], "find_listings")
        self.assertEqual(cb.parse("Recommend remote Machine Learning jobs")["intent"], "find_listings")
        p = cb.parse("Recommend remote Machine Learning jobs")["entities"]
        self.assertTrue(p["remote"]); self.assertEqual(p["scope"], "jobs"); self.assertIn("Machine Learning", p["skills"])
        self.assertEqual(cb.parse("Find freelancers with Flask and MongoDB experience")["intent"], "find_freelancers")
        self.assertEqual(cb.parse("What skills am I missing for this project?")["intent"], "skill_gap")
        self.assertEqual(cb.parse("Which skills should I learn next?")["intent"], "skills_to_learn")
        self.assertEqual(cb.parse("Tips to improve my profile")["intent"], "profile_tips")
        self.assertEqual(cb.parse("Estimate a budget for my project")["intent"], "budget")
        self.assertEqual(cb.parse("Explain my recommendation score")["intent"], "explain_score")


class ChatTests(Base):
    def ask(self, http, text, **kw):
        r = post_json(http, "/chatbot/message", {"message": text, **kw})
        return r.status_code, r.get_json()

    def test_python_under_budget(self):
        st, d = self.ask(self.f_http, "Find Python projects under ₹20,000")
        self.assertEqual(st, 200)
        ids = [c["id"] for c in d["cards"]]
        self.assertEqual(set(ids), {str(self.p_cheap), str(self.p_other)})      # p_dear (₹90,000) is over budget
        self.assertNotIn(str(self.p_dear), ids)
        self.assertIn("₹15,000", [c["budget_text"] for c in d["cards"]])   # order between equally relevant cards is not guaranteed
        self.assertEqual(d["mode"], "rules")
        self.assertEqual(set(d["cards"][0]), {"type", "id", "title", "url", "budget_text", "skills", "score"})

    def test_remote_ml_jobs_converted(self):
        st, d = self.ask(self.f_http, "Recommend remote Machine Learning jobs")
        self.assertEqual([c["id"] for c in d["cards"]], [str(self.job)])
        self.assertIn("$500", d["cards"][0]["budget_text"]); self.assertIn("41,500", d["cards"][0]["budget_text"])
        self.assertTrue(any("approximate" in n for n in d["notes"]))

    def test_only_real_docs(self):
        st, d = self.ask(self.f_http, "Find Python projects")
        real = {str(x["_id"]) for x in self.db.projects.find()} | {str(x["_id"]) for x in self.db.api_jobs.find()}
        self.assertTrue(d["cards"])
        self.assertTrue(all(c["id"] in real for c in d["cards"]))
        st, d = self.ask(self.f_http, "Find Cobol projects")
        self.assertEqual(d["cards"], [])

    def test_find_freelancers_client_public_only(self):
        st, d = self.ask(self.client_http, "Find freelancers with Flask and MongoDB experience")
        self.assertEqual(len(d["cards"]), 1)
        self.assertEqual(d["cards"][0]["title"], "Gina Dev - API Engineer")
        blob = str(d)
        self.assertNotIn("gina@example.com", blob); self.assertNotIn("999", blob)

    def test_role_gating(self):
        st, d = self.ask(self.f_http, "Find freelancers with Flask and MongoDB experience")
        self.assertEqual(d["cards"], []); self.assertIn("client", d["text"])
        st, d = self.ask(self.client_http, "What skills am I missing for this project?")
        self.assertIn("freelancer", d["text"])
        admin = make_client(); create_admin(); login(admin, "admin@example.com")
        self.assertEqual(post_json(admin, "/chatbot/message", {"message": "hi"}).status_code, 403)
        self.assertNotIn("fmBotFab", admin.get("/").get_data(as_text=True))
        self.assertIn("fmBotFab", self.f_http.get("/").get_data(as_text=True))

    def test_skill_gap_context_and_ask(self):
        st, d = self.ask(self.f_http, "What skills am I missing for this project?")
        self.assertIn("Which project", d["text"])
        st, d = self.ask(self.f_http, "What skills am I missing for this project?", context={"project_id": str(self.p_dear)})
        self.assertIn("Docker", d["text"]); self.assertIn("AWS", d["text"]); self.assertIn("33.3", d["text"])
        # now remembered from history
        st, d = self.ask(self.f_http, "What skills am I missing for this project?")
        self.assertIn("Docker", d["text"])

    def test_client_cannot_resolve_other_clients_project(self):
        st, d = self.ask(self.client_http, "Recommend freelancers", context={"project_id": str(self.p_other)})
        self.assertNotIn("Other client secret", d["text"])

    def test_client_recommend_freelancers_own_project(self):
        st, d = self.ask(self.client_http, "Recommend freelancers for Python scraper")
        self.assertEqual(st, 200)
        self.assertTrue(all(c["type"] == "freelancer" for c in d["cards"]))

    def test_other_intents(self):
        for who, q in [(self.f_http, "Which skills should I learn next?"), (self.f_http, "Tips to improve my profile"),
                       (self.f_http, "Career path for a Data Scientist"), (self.f_http, "How does applying work?"),
                       (self.client_http, "Help me write a project description for a Flask web app"),
                       (self.client_http, "Estimate a budget for my project"), (self.client_http, "Suggest skills for an online store project")]:
            st, d = self.ask(who, q)
            self.assertEqual(st, 200, q); self.assertTrue(d["text"], q); self.assertNotEqual(d["intent"], "unknown", q)
        st, d = self.ask(self.client_http, "Estimate a budget for Python scraper")
        self.assertTrue("baseline" in d["text"].lower() or "predictive power" in d["text"].lower())   # trained model if its artifacts exist, else labelled baseline

    def test_validation_csrf_limits(self):
        self.assertEqual(self.ask(self.f_http, "")[0], 400)
        self.assertEqual(self.ask(self.f_http, "x" * 600)[0], 400)
        raw = self.f_http.post("/chatbot/message", json={"message": "hi"})     # no CSRF header
        self.assertIn(raw.status_code, (400, 403))
        self.assertEqual(self.db.chatbot_history.count_documents({}), 0)
        anon = make_client()
        self.assertIn(post_json(anon, "/chatbot/message", {"message": "hi"}).status_code, (302, 401, 403))

    def test_rate_limit(self):
        codes = [self.ask(self.f_http, "hello")[0] for _ in range(32)]
        self.assertEqual(codes[-1], 429)

    def test_history_stored_and_cleared(self):
        self.ask(self.f_http, "Find Python projects under ₹20,000")
        rows = list(self.db.chatbot_history.find({"user_id": self.f_oid}))
        self.assertEqual([r["role"] for r in rows], ["user", "assistant"])
        a = rows[1]
        self.assertEqual(a["intent"], "find_listings"); self.assertEqual(a["provider"], "none"); self.assertTrue(a["used_fallback"])
        self.assertEqual(set(a["result_ids"]), {str(self.p_cheap), str(self.p_other)})
        self.assertFalse(any("key" in k.lower() for k in a))
        h = self.f_http.get("/chatbot/history").get_json()
        self.assertEqual(len(h["messages"]), 2); self.assertEqual(h["provider"], "none")
        self.assertEqual(post_json(self.f_http, "/chatbot/clear").get_json()["deleted"], 2)
        self.assertEqual(self.client_http.get("/chatbot/history").get_json()["messages"], [])


def fake_response(status=200, payload=None):
    r = mock.Mock(); r.status_code = status; r.json.return_value = payload or {}
    return r


class LLMTests(Base):
    def cfg(self, provider, gem="", oa=""):
        return mock.patch.multiple(Config, AI_PROVIDER=provider, GEMINI_API_KEY=gem, OPENAI_API_KEY=oa)

    def test_provider_selection(self):
        with self.cfg("none", "g", "o"):
            self.assertEqual(llm_service.configured_provider(), "none")
            self.assertEqual(llm_service.generate("hi").error_kind, "no_provider")
        with self.cfg("gemini", "", ""):
            self.assertEqual(llm_service.generate("hi").error_kind, "no_key")
        with self.cfg("gemini", "g"):
            self.assertEqual(llm_service.configured_provider(), "gemini")
        with self.cfg("openai", "g", "o"):
            self.assertEqual(llm_service.configured_provider(), "openai")

    def test_no_key_no_network(self):
        with self.cfg("openai", "", ""), mock.patch("requests.post", side_effect=AssertionError("network!")):
            self.assertTrue(llm_service.generate("hi").used_fallback)
            st = post_json(self.f_http, "/chatbot/message", {"message": "Find Python projects"}).get_json()
            self.assertEqual(st["mode"], "rules")

    def test_llm_success_phrases_but_cards_from_db(self):
        payload = {"choices": [{"message": {"content": "Here are two great picks for you."}}]}
        with self.cfg("openai", oa="sk-test"), mock.patch("requests.post", return_value=fake_response(200, payload)) as post:
            d = post_json(self.f_http, "/chatbot/message", {"message": "Find Python projects under ₹20,000"}).get_json()
        self.assertEqual(d["mode"], "llm"); self.assertEqual(d["provider"], "openai"); self.assertEqual(d["text"], "Here are two great picks for you.")
        self.assertEqual({c["id"] for c in d["cards"]}, {str(self.p_cheap), str(self.p_other)})
        sent = str(post.call_args)
        self.assertNotIn("fred@example.com", sent); self.assertNotIn("123", sent.replace("12000", ""))
        self.assertNotIn("password", sent.lower())
        a = self.db.chatbot_history.find_one({"role": "assistant"})
        self.assertEqual(a["provider"], "openai"); self.assertFalse(a["used_fallback"])
        self.assertNotIn("sk-test", str(list(self.db.chatbot_history.find())))

    def test_quota_and_errors_fall_back(self):
        for resp, kind in [(fake_response(429), "quota"), (fake_response(500), "http"), (fake_response(200, {"bad": 1}), "bad_response")]:
            with self.cfg("gemini", gem="k"), mock.patch("requests.post", return_value=resp):
                d = post_json(self.f_http, "/chatbot/message", {"message": "Find Python projects under ₹20,000"}).get_json()
            self.assertEqual(d["mode"], "rules"); self.assertEqual(d["error_kind"], kind)
            self.assertEqual({c["id"] for c in d["cards"]}, {str(self.p_cheap), str(self.p_other)})
        import requests
        with self.cfg("gemini", gem="k"), mock.patch("requests.post", side_effect=requests.Timeout()):
            d = post_json(self.f_http, "/chatbot/message", {"message": "Find Python projects"}).get_json()
        self.assertEqual(d["error_kind"], "timeout"); self.assertTrue(d["cards"])

    def test_prompt_scrubbed(self):
        s = llm_service.scrub("mail me at a.b@x.com or +91 98765 43210 password: hunter2")
        self.assertNotIn("a.b@x.com", s); self.assertNotIn("98765", s); self.assertNotIn("hunter2", s)


if __name__ == "__main__":
    unittest.main()
