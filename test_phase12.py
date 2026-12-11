"""
Phase 12 tests - Application & hiring workflow.

Run from the project root:

    python -m unittest test_phase12 -v

WHAT RUNS WHERE
---------------
* The first five classes need NO MongoDB: proposal validation, the status-transition table, display
  helpers, template compilation, page rendering with sample data, and "earlier phases still wired up".
* TestApplicationWorkflow needs MongoDB (skipped automatically when it is not running). It drives the
  real Flask app through the test client: applying, duplicate prevention, accept / reject / shortlist,
  withdrawing, freelancer status tracking, authorization and invalid transitions.

SAFETY FOR YOUR REAL DATA
-------------------------
TestApplicationWorkflow never writes to your real `freelance_match` database. It redirects the app to
a throw-away database `freelance_match_test_phase12` (created and dropped by the test) and only READS
your real `api_jobs` to prove it is unchanged. Nothing is ever deleted from the real database.
"""

import math
import unittest
from datetime import datetime, timezone

from bson import ObjectId

import services.application_service as svc

PASSWORD = "Passw0rd1"
GOOD_PROPOSAL = "I have built several Flask and MongoDB APIs and can deliver this cleanly and on time."
GOOD_FORM = {"proposal": GOOD_PROPOSAL, "proposed_rate": "25", "duration_value": "3", "duration_unit": "WEEKS"}


def form(**overrides):
    data = dict(GOOD_FORM)
    data.update(overrides)
    return data


# =============================================================================
# 1. Proposal / rate / duration validation (no database)
# =============================================================================
class TestValidation(unittest.TestCase):
    def test_a_good_form_is_accepted_and_parsed(self):
        errors, cleaned = svc.validate_application_input(form())
        self.assertEqual(errors, [])
        self.assertEqual(cleaned["proposed_rate"], 25.0)
        self.assertEqual(cleaned["estimated_duration_value"], 3)
        self.assertEqual(cleaned["estimated_duration_unit"], "WEEKS")
        self.assertEqual(cleaned["estimated_duration_days"], 21)

    def test_duration_units_convert_to_days(self):
        for unit, days in (("DAYS", 5), ("WEEKS", 35), ("MONTHS", 150)):
            _, cleaned = svc.validate_application_input(form(duration_value="5", duration_unit=unit))
            self.assertEqual(cleaned["estimated_duration_days"], days)
        _, cleaned = svc.validate_application_input(form(duration_unit="weeks"))       # case-insensitive
        self.assertEqual(cleaned["estimated_duration_unit"], "WEEKS")

    def test_proposal_rules(self):
        for bad in ("", "   ", "too short", "x" * (svc.PROPOSAL_MIN_LENGTH - 1), "x" * (svc.PROPOSAL_MAX_LENGTH + 1)):
            errors, _ = svc.validate_application_input(form(proposal=bad))
            self.assertTrue(any("proposal" in e.lower() for e in errors), bad[:20])
        for good in ("x" * svc.PROPOSAL_MIN_LENGTH, "x" * svc.PROPOSAL_MAX_LENGTH, "  " + GOOD_PROPOSAL + "  "):
            errors, _ = svc.validate_application_input(form(proposal=good))
            self.assertEqual(errors, [])
        _, cleaned = svc.validate_application_input(form(proposal="  " + GOOD_PROPOSAL + "  "))
        self.assertEqual(cleaned["proposal"], GOOD_PROPOSAL)           # trimmed

    def test_rate_rules(self):
        for bad in ("", "abc", "0", "-5", "nan", "inf", "-inf", str(svc.MAX_RATE + 1), "1e999"):
            errors, cleaned = svc.validate_application_input(form(proposed_rate=bad))
            self.assertTrue(errors, f"rate {bad!r} should be rejected")
            self.assertNotIn("proposed_rate", cleaned)
        for good, expected in (("0.01", 0.01), ("25", 25.0), ("25.126", 25.13), (str(svc.MAX_RATE), float(svc.MAX_RATE))):
            errors, cleaned = svc.validate_application_input(form(proposed_rate=good))
            self.assertEqual(errors, [], good)
            self.assertEqual(cleaned["proposed_rate"], expected)
            self.assertTrue(math.isfinite(cleaned["proposed_rate"]))

    def test_duration_rules(self):
        for value, unit in (("", "DAYS"), ("0", "DAYS"), ("-3", "WEEKS"), ("2.5", "WEEKS"), ("abc", "DAYS"),
                            ("3", ""), ("3", "YEARS"), ("999", "MONTHS"), ("4000", "DAYS")):
            errors, cleaned = svc.validate_application_input(form(duration_value=value, duration_unit=unit))
            self.assertTrue(errors, f"duration {value!r} {unit!r} should be rejected")
            self.assertNotIn("estimated_duration_days", cleaned)

    def test_every_missing_field_is_reported(self):
        errors, _ = svc.validate_application_input({})
        self.assertGreaterEqual(len(errors), 3)

    def test_status_note_limit(self):
        self.assertEqual(svc.validate_note("  hello  "), ([], "hello"))
        self.assertEqual(svc.validate_note(None), ([], ""))
        errors, _ = svc.validate_note("x" * (svc.NOTE_MAX_LENGTH + 1))
        self.assertTrue(errors)


# =============================================================================
# 2. Status transitions (no database)
# =============================================================================
class TestTransitions(unittest.TestCase):
    ALLOWED = {
        ("PENDING", "SHORTLISTED", "CLIENT"), ("PENDING", "ACCEPTED", "CLIENT"), ("PENDING", "REJECTED", "CLIENT"),
        ("PENDING", "WITHDRAWN", "FREELANCER"),
        ("SHORTLISTED", "ACCEPTED", "CLIENT"), ("SHORTLISTED", "REJECTED", "CLIENT"),
        ("SHORTLISTED", "WITHDRAWN", "FREELANCER"),
    }

    def test_every_combination_matches_the_table(self):
        for current in svc.ALL_STATUSES:
            for target in svc.ALL_STATUSES:
                for role in ("CLIENT", "FREELANCER", "ADMIN", "", None):
                    expected = (current, target, role) in self.ALLOWED
                    self.assertEqual(svc.can_transition(current, target, role), expected, (current, target, role))

    def test_final_statuses_cannot_change(self):
        self.assertEqual(set(svc.FINAL_STATUSES), {"ACCEPTED", "REJECTED", "WITHDRAWN"})
        for status in svc.FINAL_STATUSES:
            self.assertEqual(svc.allowed_client_actions(status), [])
            self.assertFalse(svc.freelancer_can_withdraw(status))

    def test_what_the_client_and_freelancer_are_offered(self):
        self.assertEqual(svc.allowed_client_actions("PENDING"), ["SHORTLISTED", "ACCEPTED", "REJECTED"])
        self.assertEqual(svc.allowed_client_actions("SHORTLISTED"), ["ACCEPTED", "REJECTED"])
        self.assertTrue(svc.freelancer_can_withdraw("PENDING"))
        self.assertTrue(svc.freelancer_can_withdraw("SHORTLISTED"))

    def test_a_client_can_never_withdraw_and_a_freelancer_can_never_decide(self):
        for current in svc.ALL_STATUSES:
            self.assertFalse(svc.can_transition(current, "WITHDRAWN", "CLIENT"))
            for target in ("SHORTLISTED", "ACCEPTED", "REJECTED"):
                self.assertFalse(svc.can_transition(current, target, "FREELANCER"))

    def test_normalize_status(self):
        self.assertEqual(svc.normalize_status(" shortlisted "), "SHORTLISTED")
        for bad in ("", None, "HIRED", "OPEN", "accepted;", "PENDING OR 1=1"):
            self.assertIsNone(svc.normalize_status(bad))

    def test_the_statuses_are_the_five_required_ones(self):
        self.assertEqual(svc.ALL_STATUSES, ("PENDING", "SHORTLISTED", "ACCEPTED", "REJECTED", "WITHDRAWN"))
        self.assertEqual(set(svc.STATUS_LABELS.values()), {"Pending", "Shortlisted", "Accepted", "Rejected", "Withdrawn"})

    def test_the_schema_validator_knows_withdrawn(self):
        from models.schemas import APPLICATIONS_VALIDATOR, APPLICATION_STATUSES
        self.assertEqual(tuple(APPLICATION_STATUSES), svc.ALL_STATUSES)
        self.assertEqual(tuple(APPLICATIONS_VALIDATOR["$jsonSchema"]["properties"]["status"]["enum"]), svc.ALL_STATUSES)
        self.assertIn("applied_at", APPLICATIONS_VALIDATOR["$jsonSchema"]["required"])     # still required, so we always set it


# =============================================================================
# 3. Display helpers (no database)
# =============================================================================
class TestDisplay(unittest.TestCase):
    def test_rate_formats(self):
        self.assertEqual(svc.format_rate({"proposed_rate": 25.0, "rate_type": "HOURLY"}), "$25/hr")
        self.assertEqual(svc.format_rate({"proposed_rate": 1200.5, "rate_type": "FIXED"}), "$1,200.50 fixed")
        self.assertEqual(svc.format_rate({"proposed_rate": 800.0, "rate_type": "FIXED"}), "$800 fixed")
        self.assertEqual(svc.format_rate({}), "Not provided")

    def test_duration_formats(self):
        self.assertEqual(svc.format_duration({"estimated_duration_value": 1, "estimated_duration_unit": "WEEKS"}), "1 week")
        self.assertEqual(svc.format_duration({"estimated_duration_value": 3, "estimated_duration_unit": "MONTHS"}), "3 months")
        self.assertEqual(svc.format_duration({}), "Not provided")

    def test_an_application_from_an_earlier_phase_still_decorates(self):
        """Phase 10's fixture application has no proposal, rate or history - it must not break any page."""
        old = {"_id": ObjectId(), "project_id": ObjectId(), "freelancer_id": ObjectId(), "status": "PENDING",
               "applied_at": datetime.now(timezone.utc)}
        decorated = svc._decorate(dict(old))
        self.assertEqual(decorated["rate_display"], "Not provided")
        self.assertEqual(len(decorated["history"]), 1)
        self.assertEqual(decorated["client_actions"], ["SHORTLISTED", "ACCEPTED", "REJECTED"])
        self.assertEqual(decorated["proposal"], "")                  # missing text must not break the list pages
        self.assertEqual(decorated["client_response"], "")
        # and the client list page renders such an application (regression: it used to raise a 500)
        item = _sample_item_without_proposal()
        page = _render("received_applications.html", "CLIENT", **TestTemplates()._list_context([item]))
        self.assertIn("Fiona Full", page)


# =============================================================================
# 4. Templates compile and render (no database)
# =============================================================================
def _sample_application(status="PENDING", **extra):
    now = datetime(2026, 1, 5, 10, 30)
    doc = {"_id": ObjectId(), "project_id": ObjectId(), "freelancer_id": ObjectId(), "project_title": "Flask API",
           "proposal": "I will <script>alert('x')</script> build it.", "proposed_rate": 25.0, "rate_type": "HOURLY",
           "estimated_duration_value": 3, "estimated_duration_unit": "WEEKS", "estimated_duration_days": 21,
           "status": status, "client_response": "", "applied_at": now, "created_at": now, "updated_at": now,
           "status_history": [{"status": "PENDING", "changed_at": now, "changed_by_role": "FREELANCER", "note": ""}]}
    doc.update(extra)
    return doc


def _sample_item(status="PENDING", **extra):
    item = svc._decorate(_sample_application(status, **extra))
    item["project"] = {"_id": item["project_id"], "title": "Flask API", "status": "OPEN", "budget": 30.0, "budget_type": "HOURLY"}
    item["project_missing"] = False
    item["project_title_display"] = "Flask API"
    item["freelancer"] = {"user_id": str(item["freelancer_id"]), "name": "Fiona Full", "professional_title": "Python Dev",
                          "skills": ["Python", "Flask"], "experience_years": 4, "hourly_rate": 25, "location": "India"}
    return item


def _render(template, session_role, **context):
    from flask import render_template, session
    import app as app_module
    flask_app = app_module.app
    with flask_app.test_request_context("/applications/mine"):
        session["role"], session["user_id"] = session_role, str(ObjectId())
        return render_template(template, **context)


def _sample_item_without_proposal():
    doc = _sample_application()
    for field in ("proposal", "proposed_rate", "status_history", "client_response"):
        doc.pop(field)
    item = svc._decorate(doc)
    item.update(project=None, project_title_display="Old project", freelancer={
        "user_id": str(item["freelancer_id"]), "name": "Fiona Full", "professional_title": None, "skills": []})
    return item


class TestTemplates(unittest.TestCase):
    PAGINATION = {"page": 1, "per_page": 10, "total": 1, "total_pages": 1, "has_prev": False, "has_next": False,
                  "prev_page": 0, "next_page": 2}
    COUNTS = {"ALL": 1, "PENDING": 1, "SHORTLISTED": 0, "ACCEPTED": 0, "REJECTED": 0, "WITHDRAWN": 0}

    def _list_context(self, items, **extra):
        ctx = dict(items=items, counts=self.COUNTS, status=None, statuses=svc.ALL_STATUSES, status_labels=svc.STATUS_LABELS,
                   pagination=self.PAGINATION, base_url_endpoint="applications.mine", query_args={}, project=None, is_admin=False)
        ctx.update(extra)
        return ctx

    def test_all_new_templates_compile(self):
        import app as app_module
        for name in ("application_form.html", "my_applications.html", "received_applications.html",
                     "application_detail.html", "_application_macros.html"):
            app_module.app.jinja_env.get_template(name)

    def test_apply_form_shows_the_right_rate_label(self):
        project = {"_id": ObjectId(), "title": "Hourly job", "description": "d", "status": "OPEN", "budget": 30,
                   "budget_type": "HOURLY", "required_skills": ["Python"]}
        page = _render("application_form.html", "FREELANCER", project=project, form={})
        self.assertIn("hourly rate", page.lower())
        project.update(budget_type="FIXED", title="Fixed job")
        page = _render("application_form.html", "FREELANCER", project=project, form={"proposal": "keep me", "duration_unit": "MONTHS"})
        self.assertIn("total price", page.lower())
        self.assertIn("keep me", page)                                   # re-populated after an error
        self.assertIn('value="MONTHS" selected', page)

    def test_my_applications_page(self):
        item = _sample_item("SHORTLISTED", client_response="We like your profile")
        page = _render("my_applications.html", "FREELANCER", **self._list_context([item]))
        for text in ("Flask API", "Shortlisted", "$25/hr", "3 weeks", "We like your profile", "/withdraw"):
            self.assertIn(text, page)

    def test_my_applications_hides_withdraw_for_final_statuses_and_shows_empty_state(self):
        page = _render("my_applications.html", "FREELANCER", **self._list_context([_sample_item("ACCEPTED")]))
        self.assertNotIn("/withdraw", page)                            # no withdraw form (the "Withdrawn" filter chip is fine)
        page = _render("my_applications.html", "FREELANCER", **self._list_context([], status="REJECTED"))
        self.assertIn("no rejected applications", page.lower())

    def test_received_applications_offers_only_the_allowed_actions(self):
        pending = _render("received_applications.html", "CLIENT", **self._list_context([_sample_item("PENDING")]))
        for text in ("Shortlist", "Accept", "Reject", "Fiona Full", "Review proposal"):
            self.assertIn(text, pending)
        shortlisted = _render("received_applications.html", "CLIENT", **self._list_context([_sample_item("SHORTLISTED")]))
        self.assertNotIn('value="SHORTLISTED"', shortlisted)           # already shortlisted: no Shortlist button
        self.assertIn('value="ACCEPTED"', shortlisted)
        self.assertIn('value="SHORTLISTED"', pending)
        final = _render("received_applications.html", "CLIENT", **self._list_context([_sample_item("REJECTED")]))
        for value in svc.ALL_STATUSES:
            self.assertNotIn(f'value="{value}"', final)                # final: no buttons at all

    def test_admin_sees_applications_without_action_buttons(self):
        page = _render("received_applications.html", "ADMIN", **self._list_context(
            [_sample_item("PENDING")], is_admin=True, project={"_id": ObjectId(), "title": "Flask API"}))
        self.assertIn("Fiona Full", page)
        for value in svc.ALL_STATUSES:
            self.assertNotIn(f'value="{value}"', page)

    def test_detail_page_per_role(self):
        pending = _sample_item("PENDING")
        client_page = _render("application_detail.html", "CLIENT", item=pending, role="CLIENT")
        self.assertIn("Update status", client_page)
        self.assertIn("View full profile", client_page)
        self.assertNotIn("Withdraw application", client_page)

        freelancer_page = _render("application_detail.html", "FREELANCER", item=pending, role="FREELANCER")
        self.assertIn("Withdraw application", freelancer_page)
        self.assertNotIn("Update status", freelancer_page)
        self.assertNotIn("View full profile", freelancer_page)

        admin_page = _render("application_detail.html", "ADMIN", item=pending, role="ADMIN")
        self.assertNotIn("Update status", admin_page)
        self.assertNotIn("Withdraw application", admin_page)

        final_page = _render("application_detail.html", "CLIENT", item=_sample_item("ACCEPTED"), role="CLIENT")
        self.assertIn("can no longer be changed", final_page)

    def test_user_text_is_escaped(self):
        page = _render("application_detail.html", "CLIENT", item=_sample_item(), role="CLIENT")
        self.assertNotIn("<script>alert", page)
        self.assertIn("&lt;script&gt;", page)

    def test_project_page_buttons(self):
        project = {"_id": ObjectId(), "title": "P", "description": "d", "status": "OPEN", "budget": 1, "budget_type": "FIXED",
                   "required_skills": []}
        page = _render("project_detail.html", "FREELANCER", project=project, is_owner=False, my_application=None)
        self.assertIn("Apply to this project", page)
        page = _render("project_detail.html", "FREELANCER", project=project, is_owner=False,
                       my_application={"_id": ObjectId(), "status": "PENDING"})
        self.assertIn("View my application (Pending)", page)
        self.assertNotIn("Apply to this project", page)
        project["status"] = "CLOSED"
        page = _render("project_detail.html", "FREELANCER", project=project, is_owner=False, my_application=None)
        self.assertNotIn("Apply to this project", page)
        owner_page = _render("project_detail.html", "CLIENT", project=project, is_owner=True, application_counts=self.COUNTS)
        self.assertIn("Applications (1)", owner_page)
        # an old-style call with none of the Phase 12 variables still renders
        _render("project_detail.html", "CLIENT", project=project, is_owner=True)


# =============================================================================
# 5. Earlier phases are still wired up (no database)
# =============================================================================
class TestEarlierPhasesStillWired(unittest.TestCase):
    def test_routes_of_every_earlier_phase_still_exist(self):
        import app as app_module
        rules = {r.rule for r in app_module.app.url_map.iter_rules()}
        for rule in ("/", "/login", "/register", "/logout", "/freelancer/dashboard", "/freelancer/profile",
                     "/freelancer/recommendations", "/client/dashboard", "/client/profile", "/client/projects",
                     "/client/projects/create", "/client/projects/<project_id>", "/client/projects/<project_id>/edit",
                     "/client/projects/<project_id>/delete", "/client/projects/<project_id>/recommendations",
                     "/projects/", "/projects/<project_id>", "/freelancers/", "/freelancers/<user_id>", "/jobs/",
                     "/admin/dashboard"):
            self.assertIn(rule, rules, rule)

    def test_phase_12_routes_exist_with_the_right_methods(self):
        import app as app_module
        rules = {(r.rule, m) for r in app_module.app.url_map.iter_rules() for m in r.methods}
        for rule, method in (("/applications/apply/<project_id>", "GET"), ("/applications/apply/<project_id>", "POST"),
                             ("/applications/mine", "GET"), ("/applications/received", "GET"),
                             ("/applications/project/<project_id>", "GET"), ("/applications/<application_id>", "GET"),
                             ("/applications/<application_id>/withdraw", "POST"),
                             ("/applications/<application_id>/status", "POST")):
            self.assertIn((rule, method), rules)
        # state-changing routes are POST-only
        for rule in ("/applications/<application_id>/withdraw", "/applications/<application_id>/status"):
            self.assertNotIn((rule, "GET"), rules)

    def test_recommendation_modules_are_untouched_and_still_import(self):
        import services.freelancer_recommendation_service as fs
        import services.recommendation_service as rs
        import services.explainability_service as xs
        for module, name in ((fs, "applied_project_ids"), (fs, "build_project_recommendations"),
                             (rs, "build_recommendations"), (xs, "attach_client_explanations")):
            self.assertTrue(callable(getattr(module, name)))

    def test_the_application_service_never_deletes(self):
        import inspect
        source = inspect.getsource(svc)
        for forbidden in ("delete_one", "delete_many", "drop(", "drop_collection", "db.api_jobs", "remove(",
                          "projects.update", "projects.insert"):
            self.assertNotIn(forbidden, source, forbidden)


# =============================================================================
# 6. Database-backed workflow through the real Flask app
# =============================================================================
class TestApplicationWorkflow(unittest.TestCase):
    TEST_DB = "freelance_match_test_phase12"
    EXPECTED_STATUS_CODES = (302, 303)

    @classmethod
    def setUpClass(cls):
        import utils.db as dbm
        from config import Config
        ok, _ = dbm.test_connection(verbose=False)
        if not ok:
            raise unittest.SkipTest("MongoDB is not running - workflow tests skipped.")

        cls.Config = Config
        cls.real_db_name = Config.MONGO_DB_NAME
        assert cls.TEST_DB != cls.real_db_name and cls.TEST_DB.startswith("freelance_match_test")
        cls.client_db = dbm.get_client()

        from ml.preprocess_dataset import fingerprint_collection
        cls.api_before = fingerprint_collection(cls.client_db[cls.real_db_name]["api_jobs"])      # real data, read-only
        cls.fingerprint_collection = staticmethod(fingerprint_collection)

        cls.client_db.drop_database(cls.TEST_DB)               # our own temporary database only
        Config.MONGO_DB_NAME = cls.TEST_DB
        cls.db = dbm.get_db()
        assert cls.db.name == cls.TEST_DB
        svc._SCHEMA_READY.discard(cls.TEST_DB)
        cls._seed()

        import app as app_module
        cls.app = app_module.app
        cls.app.config["CSRF_ENABLED"] = False      # Phase 14: these older tests post forms without a token (CSRF is tested in test_phase13_14)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "Config"):
            cls.Config.MONGO_DB_NAME = cls.real_db_name
            assert cls.TEST_DB.startswith("freelance_match_test") and cls.TEST_DB != cls.real_db_name
            cls.client_db.drop_database(cls.TEST_DB)
            svc._SCHEMA_READY.discard(cls.TEST_DB)

    @classmethod
    def _seed(cls):
        from services.auth_service import register_user
        from services.freelancer_service import update_freelancer_profile
        from services.project_service import create_project
        from utils.security import hash_password

        cls.client_a = register_user("Alice Client", "alice@example.com", PASSWORD, "CLIENT")
        cls.client_b = register_user("Bob Client", "bob@example.com", PASSWORD, "CLIENT")
        cls.f1 = register_user("Fiona Full", "fiona@example.com", PASSWORD, "FREELANCER")
        cls.f2 = register_user("Sam Sparse", "sam@example.com", PASSWORD, "FREELANCER")
        update_freelancer_profile(cls.f1, {"professional_title": "Python Developer", "skills": "Python, Flask",
                                           "experience_years": "4", "hourly_rate": "25"})
        cls.db.users.insert_one({"name": "Root Admin", "email": "admin@example.com", "role": "ADMIN",
                                 "password_hash": hash_password(PASSWORD), "created_at": datetime.now(timezone.utc)})

        base = {"description": "Build something with Flask and MongoDB.", "required_skills": "Python, Flask"}
        cls.p_hourly = create_project(cls.client_a, {**base, "title": "Hourly Flask job", "budget": "30", "budget_type": "HOURLY"})
        cls.p_fixed = create_project(cls.client_a, {**base, "title": "Fixed Flask job", "budget": "800", "budget_type": "FIXED"})
        cls.p_other = create_project(cls.client_b, {**base, "title": "Bob's project", "budget": "500", "budget_type": "FIXED"})
        cls.p_closed = create_project(cls.client_a, {**base, "title": "Closed job", "budget": "100", "budget_type": "FIXED"})
        cls.db.projects.update_one({"_id": ObjectId(cls.p_closed)}, {"$set": {"status": "CLOSED"}})

    def setUp(self):
        self.db.applications.delete_many({})                   # temporary test database only
        svc._SCHEMA_READY.discard(self.TEST_DB)

    # -- helpers ------------------------------------------------------------
    def login(self, email):
        client = self.app.test_client()
        self.assertEqual(client.post("/login", data={"email": email, "password": PASSWORD}).status_code, 302)
        return client

    def apply(self, email="fiona@example.com", project=None, **overrides):
        client = self.login(email)
        return client.post(f"/applications/apply/{project or self.p_hourly}", data=form(**overrides))

    def application_id(self, freelancer=None, project=None):
        query = {}
        if freelancer:
            query["freelancer_id"] = ObjectId(freelancer)
        if project:
            query["project_id"] = ObjectId(project)
        doc = self.db.applications.find_one(query)
        return str(doc["_id"]) if doc else None

    def status(self, application_id):
        return self.db.applications.find_one({"_id": ObjectId(application_id)})["status"]

    def set_status(self, application_id, status, email="alice@example.com", note=""):
        return self.login(email).post(f"/applications/{application_id}/status", data={"status": status, "note": note})

    def text(self, response):
        return response.get_data(as_text=True)

    # -- applying -----------------------------------------------------------
    def test_a_freelancer_can_apply_and_the_application_is_stored_correctly(self):
        response = self.apply()
        self.assertEqual(response.status_code, 302)
        doc = self.db.applications.find_one({})
        self.assertEqual(self.db.applications.count_documents({}), 1)
        self.assertEqual(doc["project_id"], ObjectId(self.p_hourly))
        self.assertEqual(doc["freelancer_id"], ObjectId(self.f1))
        self.assertEqual(doc["status"], "PENDING")
        self.assertEqual(doc["proposal"], GOOD_PROPOSAL)
        self.assertEqual(doc["proposed_rate"], 25.0)
        self.assertEqual(doc["rate_type"], "HOURLY")                        # copied from the project
        self.assertEqual((doc["estimated_duration_value"], doc["estimated_duration_unit"], doc["estimated_duration_days"]),
                         (3, "WEEKS", 21))
        self.assertIsInstance(doc["created_at"], datetime)
        self.assertEqual(doc["created_at"], doc["applied_at"])              # applied_at is what the Phase 1 validator requires
        self.assertEqual(doc["updated_at"], doc["created_at"])
        self.assertEqual([h["status"] for h in doc["status_history"]], ["PENDING"])
        self.assertTrue(response.headers["Location"].endswith(f"/applications/{doc['_id']}"))

    def test_a_fixed_price_project_stores_a_fixed_rate_type(self):
        self.apply(project=self.p_fixed, proposed_rate="750")
        self.assertEqual(self.db.applications.find_one({})["rate_type"], "FIXED")

    def test_the_apply_form_loads(self):
        page = self.text(self.login("fiona@example.com").get(f"/applications/apply/{self.p_hourly}"))
        self.assertIn("Hourly Flask job", page)
        self.assertIn("hourly rate", page.lower())

    def test_forged_form_fields_cannot_change_who_applies_or_the_status(self):
        client = self.login("fiona@example.com")
        client.post(f"/applications/apply/{self.p_hourly}", data=form(
            freelancer_id=self.f2, status="ACCEPTED", rate_type="FIXED", project_id=self.p_other, client_response="hired!"))
        doc = self.db.applications.find_one({})
        self.assertEqual(doc["freelancer_id"], ObjectId(self.f1))
        self.assertEqual(doc["project_id"], ObjectId(self.p_hourly))
        self.assertEqual(doc["status"], "PENDING")
        self.assertEqual(doc["rate_type"], "HOURLY")
        self.assertEqual(doc["client_response"], "")

    # -- duplicates ---------------------------------------------------------
    def test_applying_twice_creates_only_one_application(self):
        self.apply()
        response = self.apply()
        self.assertEqual(response.status_code, 302)
        self.assertEqual(self.db.applications.count_documents({}), 1)
        follow = self.login("fiona@example.com").get(f"/applications/apply/{self.p_hourly}", follow_redirects=True)
        self.assertIn("already applied", self.text(follow))

    def test_two_freelancers_can_both_apply_to_the_same_project(self):
        self.apply("fiona@example.com")
        self.apply("sam@example.com")
        self.assertEqual(self.db.applications.count_documents({"project_id": ObjectId(self.p_hourly)}), 2)

    def test_one_freelancer_can_apply_to_different_projects(self):
        self.apply(project=self.p_hourly)
        self.apply(project=self.p_fixed)
        self.assertEqual(self.db.applications.count_documents({"freelancer_id": ObjectId(self.f1)}), 2)

    def test_a_withdrawn_application_still_blocks_a_new_one(self):
        self.apply()
        self.login("fiona@example.com").post(f"/applications/{self.application_id()}/withdraw")
        self.apply()
        self.assertEqual(self.db.applications.count_documents({}), 1)
        self.assertEqual(self.db.applications.find_one({})["status"], "WITHDRAWN")

    def test_the_database_itself_rejects_a_duplicate(self):
        from pymongo.errors import DuplicateKeyError
        self.apply()
        doc = self.db.applications.find_one({})
        with self.assertRaises(DuplicateKeyError):
            self.db.applications.insert_one({"project_id": doc["project_id"], "freelancer_id": doc["freelancer_id"],
                                             "status": "PENDING", "applied_at": datetime.now(timezone.utc)})

    def test_the_service_reports_a_duplicate_with_the_existing_id(self):
        self.apply()
        _, cleaned = svc.validate_application_input(form())
        with self.assertRaises(svc.DuplicateApplicationError) as caught:
            svc.create_application(self.f1, self.p_hourly, cleaned)
        self.assertEqual(caught.exception.application_id, self.application_id())

    # -- validation through the route ----------------------------------------
    def test_invalid_proposals_are_rejected_and_nothing_is_saved(self):
        bad_forms = [
            form(proposal=""), form(proposal="short"), form(proposal="x" * 5001),
            form(proposed_rate=""), form(proposed_rate="abc"), form(proposed_rate="0"), form(proposed_rate="-1"),
            form(proposed_rate="nan"), form(duration_value=""), form(duration_value="0"), form(duration_value="1.5"),
            form(duration_unit="YEARS"), form(duration_value="9999"),
        ]
        client = self.login("fiona@example.com")
        for data in bad_forms:
            response = client.post(f"/applications/apply/{self.p_hourly}", data=data)
            self.assertEqual(response.status_code, 400, data)
        self.assertEqual(self.db.applications.count_documents({}), 0)

    def test_an_invalid_form_is_shown_again_with_the_typed_values(self):
        response = self.login("fiona@example.com").post(f"/applications/apply/{self.p_hourly}",
                                                        data=form(proposal="a distinctive but short one", proposed_rate="77"))
        page = self.text(response)
        self.assertIn("a distinctive but short one", page)
        self.assertIn('value="77"', page)
        self.assertIn("too short", page)

    def test_cannot_apply_to_a_closed_project_or_a_missing_one(self):
        self.assertEqual(self.apply(project=self.p_closed).status_code, 302)
        self.assertEqual(self.db.applications.count_documents({}), 0)
        client = self.login("fiona@example.com")
        self.assertEqual(client.post(f"/applications/apply/{ObjectId()}", data=form()).status_code, 404)
        self.assertEqual(client.post("/applications/apply/not-an-id", data=form()).status_code, 404)
        self.assertEqual(client.get("/applications/apply/not-an-id").status_code, 404)
        with self.assertRaises(svc.ProjectNotOpenError):
            svc.create_application(self.f1, self.p_closed, svc.validate_application_input(form())[1])

    # -- who can apply ---------------------------------------------------------
    def test_only_freelancers_can_apply(self):
        for email in ("alice@example.com", "admin@example.com"):
            client = self.login(email)
            self.assertEqual(client.get(f"/applications/apply/{self.p_hourly}").status_code, 403, email)
            self.assertEqual(client.post(f"/applications/apply/{self.p_hourly}", data=form()).status_code, 403, email)
        anonymous = self.app.test_client()
        response = anonymous.post(f"/applications/apply/{self.p_hourly}", data=form())
        self.assertEqual(response.status_code, 302)
        self.assertIn("/login", response.headers["Location"])
        self.assertEqual(self.db.applications.count_documents({}), 0)

    # -- client decisions -----------------------------------------------------
    def test_client_can_shortlist_then_accept_and_the_freelancer_sees_it(self):
        self.apply()
        aid = self.application_id()
        self.assertEqual(self.set_status(aid, "SHORTLISTED", note="Looks promising").status_code, 302)
        self.assertEqual(self.status(aid), "SHORTLISTED")
        self.assertEqual(self.set_status(aid, "ACCEPTED", note="Welcome aboard!").status_code, 302)
        doc = self.db.applications.find_one({"_id": ObjectId(aid)})
        self.assertEqual(doc["status"], "ACCEPTED")
        self.assertEqual(doc["client_response"], "Welcome aboard!")
        self.assertEqual([h["status"] for h in doc["status_history"]], ["PENDING", "SHORTLISTED", "ACCEPTED"])
        self.assertEqual([h["changed_by_role"] for h in doc["status_history"]], ["FREELANCER", "CLIENT", "CLIENT"])
        self.assertEqual(doc["status_history"][1]["note"], "Looks promising")
        self.assertGreater(doc["updated_at"], doc["created_at"])

        freelancer = self.login("fiona@example.com")
        mine = self.text(freelancer.get("/applications/mine"))
        self.assertIn("Accepted", mine)
        self.assertIn("Welcome aboard!", mine)
        detail = self.text(freelancer.get(f"/applications/{aid}"))
        for text in ("Accepted", "Welcome aboard!", "Looks promising", "Shortlisted", "Pending"):
            self.assertIn(text, detail)
        self.assertNotIn("Withdraw application", detail)

    def test_client_can_reject_and_the_status_is_final(self):
        self.apply()
        aid = self.application_id()
        self.set_status(aid, "REJECTED", note="We went another way")
        self.assertEqual(self.status(aid), "REJECTED")
        self.assertIn("Rejected", self.text(self.login("fiona@example.com").get("/applications/mine")))
        self.set_status(aid, "ACCEPTED")                                      # too late
        self.assertEqual(self.status(aid), "REJECTED")
        self.assertEqual(len(self.db.applications.find_one({})["status_history"]), 2)

    def test_a_client_can_decide_without_writing_a_message(self):
        self.apply()
        aid = self.application_id()
        self.set_status(aid, "SHORTLISTED")
        self.assertEqual(self.db.applications.find_one({})["client_response"], "")

    def test_an_over_long_message_is_refused_and_nothing_changes(self):
        self.apply()
        aid = self.application_id()
        self.set_status(aid, "ACCEPTED", note="x" * 1001)
        self.assertEqual(self.status(aid), "PENDING")

    def test_client_lists_show_applications_for_their_own_projects_only(self):
        self.apply("fiona@example.com", project=self.p_hourly)
        self.apply("sam@example.com", project=self.p_other)
        alice = self.login("alice@example.com")
        page = self.text(alice.get("/applications/received"))
        self.assertIn("Fiona Full", page)
        self.assertNotIn("Sam Sparse", page)
        project_page = self.text(alice.get(f"/applications/project/{self.p_hourly}"))
        self.assertIn("Fiona Full", project_page)
        self.assertIn("Python Developer", project_page)
        self.assertIn(f"/freelancers/{self.f1}", project_page)                 # link to the freelancer's profile
        self.assertIn("Sam Sparse", self.text(self.login("bob@example.com").get("/applications/received")))

    def test_status_filter_and_counts(self):
        self.apply("fiona@example.com", project=self.p_hourly)
        self.apply("sam@example.com", project=self.p_hourly)
        self.set_status(self.application_id(self.f1, self.p_hourly), "SHORTLISTED")
        alice = self.login("alice@example.com")
        shortlisted = self.text(alice.get(f"/applications/project/{self.p_hourly}?status=shortlisted"))
        self.assertIn("Fiona Full", shortlisted)
        self.assertNotIn("Sam Sparse", shortlisted)
        counts = svc.counts_for_project(self.p_hourly)
        self.assertEqual((counts["ALL"], counts["PENDING"], counts["SHORTLISTED"]), (2, 1, 1))
        # an unknown filter value is ignored, not an error
        self.assertEqual(alice.get(f"/applications/project/{self.p_hourly}?status=HIRED").status_code, 200)
        self.assertEqual(svc.application_counts_by_project(self.client_a)[self.p_hourly], {"total": 2, "pending": 1})

    def test_pagination_of_many_applications(self):
        now = datetime.now(timezone.utc)
        self.db.applications.insert_many([
            {"project_id": ObjectId(self.p_hourly), "freelancer_id": ObjectId(), "status": "PENDING", "proposal": f"p{i}",
             "proposed_rate": 10.0, "rate_type": "HOURLY", "estimated_duration_value": 1, "estimated_duration_unit": "DAYS",
             "applied_at": now, "created_at": now, "updated_at": now} for i in range(23)])
        alice = self.login("alice@example.com")
        self.assertIn("23 applications", self.text(alice.get(f"/applications/project/{self.p_hourly}")))
        items, total = svc.list_for_project(self.p_hourly, None, page=3, per_page=10)
        self.assertEqual((len(items), total), (3, 23))
        self.assertEqual(alice.get(f"/applications/project/{self.p_hourly}?page=99").status_code, 200)
        self.assertEqual(alice.get(f"/applications/project/{self.p_hourly}?page=abc").status_code, 200)

    # -- withdrawing ----------------------------------------------------------
    def test_freelancer_can_withdraw_a_pending_or_shortlisted_application(self):
        self.apply("fiona@example.com", project=self.p_hourly)
        self.apply("fiona@example.com", project=self.p_fixed)
        first, second = self.application_id(self.f1, self.p_hourly), self.application_id(self.f1, self.p_fixed)
        self.set_status(second, "SHORTLISTED")
        fiona = self.login("fiona@example.com")
        for aid in (first, second):
            self.assertEqual(fiona.post(f"/applications/{aid}/withdraw").status_code, 302)
            self.assertEqual(self.status(aid), "WITHDRAWN")
        history = self.db.applications.find_one({"_id": ObjectId(second)})["status_history"]
        self.assertEqual([h["status"] for h in history], ["PENDING", "SHORTLISTED", "WITHDRAWN"])
        self.assertEqual(history[-1]["changed_by_role"], "FREELANCER")
        self.assertIn("Withdrawn", self.text(fiona.get("/applications/mine")))

    def test_a_withdrawn_application_can_no_longer_be_decided_by_the_client(self):
        self.apply()
        aid = self.application_id()
        self.login("fiona@example.com").post(f"/applications/{aid}/withdraw")
        for target in ("SHORTLISTED", "ACCEPTED", "REJECTED"):
            self.set_status(aid, target)
        self.assertEqual(self.status(aid), "WITHDRAWN")

    def test_an_accepted_or_rejected_application_cannot_be_withdrawn(self):
        self.apply("fiona@example.com", project=self.p_hourly)
        self.apply("fiona@example.com", project=self.p_fixed)
        accepted, rejected = self.application_id(self.f1, self.p_hourly), self.application_id(self.f1, self.p_fixed)
        self.set_status(accepted, "ACCEPTED")
        self.set_status(rejected, "REJECTED")
        fiona = self.login("fiona@example.com")
        for aid, expected in ((accepted, "ACCEPTED"), (rejected, "REJECTED")):
            response = fiona.post(f"/applications/{aid}/withdraw", follow_redirects=True)
            self.assertEqual(self.status(aid), expected)
            self.assertIn("can no longer be changed", self.text(response))

    def test_withdrawing_twice_changes_nothing(self):
        self.apply()
        aid = self.application_id()
        fiona = self.login("fiona@example.com")
        fiona.post(f"/applications/{aid}/withdraw")
        fiona.post(f"/applications/{aid}/withdraw")
        self.assertEqual(len(self.db.applications.find_one({})["status_history"]), 2)

    # -- invalid transitions at the service level ------------------------------
    def test_service_refuses_every_transition_the_table_does_not_allow(self):
        for current in svc.ALL_STATUSES:
            for target in svc.ALL_STATUSES:
                for role, user in (("CLIENT", self.client_a), ("FREELANCER", self.f1)):
                    self.db.applications.delete_many({})
                    aid = svc.create_application(self.f1, self.p_hourly, svc.validate_application_input(form())[1])
                    self.db.applications.update_one({"_id": ObjectId(aid)}, {"$set": {"status": current}})
                    if (current, target, role) in TestTransitions.ALLOWED:
                        self.assertEqual(svc.change_status(aid, target, user, role)["status"], target)
                    else:
                        # the other role's status -> forbidden; otherwise (wrong current status / PENDING) -> invalid transition
                        wrong_role = target != "PENDING" and role != ("FREELANCER" if target == "WITHDRAWN" else "CLIENT")
                        expected = svc.ApplicationForbiddenError if wrong_role else svc.InvalidStatusTransitionError
                        with self.assertRaises(expected, msg=(current, target, role)):
                            svc.change_status(aid, target, user, role)
                        self.assertEqual(self.status(aid), current)

    def test_an_unknown_status_value_is_refused(self):
        self.apply()
        aid = self.application_id()
        for bad in ("HIRED", "", "pending; drop", "OPEN"):
            self.set_status(aid, bad)
            self.assertEqual(self.status(aid), "PENDING")
        with self.assertRaises(svc.InvalidStatusTransitionError):
            svc.change_status(aid, "HIRED", self.client_a, "CLIENT")

    def test_a_status_change_is_conditional_on_the_current_status(self):
        """If the status changed between reading and writing, nothing is written."""
        self.apply()
        aid = self.application_id()
        real_find = self.db.applications.find_one
        self.assertEqual(self.status(aid), "PENDING")
        from unittest import mock
        stale = real_find({"_id": ObjectId(aid)})
        self.db.applications.update_one({"_id": ObjectId(aid)}, {"$set": {"status": "REJECTED"}})
        with mock.patch("pymongo.collection.Collection.find_one", side_effect=[stale, {"client_id": ObjectId(self.client_a)}]):
            with self.assertRaises(svc.InvalidStatusTransitionError):
                svc.change_status(aid, "ACCEPTED", self.client_a, "CLIENT")
        self.assertEqual(self.status(aid), "REJECTED")

    # -- authorization ---------------------------------------------------------
    def test_another_freelancer_cannot_view_or_withdraw_my_application(self):
        self.apply("fiona@example.com")
        aid = self.application_id()
        sam = self.login("sam@example.com")
        self.assertEqual(sam.get(f"/applications/{aid}").status_code, 403)
        self.assertEqual(sam.post(f"/applications/{aid}/withdraw").status_code, 403)
        self.assertEqual(self.status(aid), "PENDING")
        self.assertNotIn(self.p_hourly, self.text(sam.get("/applications/mine")))
        self.assertEqual(svc.list_for_freelancer(self.f2)[1], 0)
        with self.assertRaises(svc.ApplicationForbiddenError):
            svc.change_status(aid, "WITHDRAWN", self.f2, "FREELANCER")

    def test_another_client_cannot_view_or_decide_applications_on_someone_elses_project(self):
        self.apply("fiona@example.com", project=self.p_hourly)
        aid = self.application_id()
        bob = self.login("bob@example.com")
        self.assertEqual(bob.get(f"/applications/{aid}").status_code, 403)
        self.assertEqual(bob.post(f"/applications/{aid}/status", data={"status": "ACCEPTED"}).status_code, 403)
        self.assertEqual(bob.get(f"/applications/project/{self.p_hourly}").status_code, 403)
        self.assertEqual(self.status(aid), "PENDING")
        self.assertNotIn("Fiona Full", self.text(bob.get("/applications/received")))
        self.assertEqual(svc.list_for_client(self.client_b, project_id=self.p_hourly), ([], 0))     # never someone else's
        with self.assertRaises(svc.ApplicationForbiddenError):
            svc.change_status(aid, "ACCEPTED", self.client_b, "CLIENT")

    def test_a_freelancer_cannot_use_the_client_routes(self):
        self.apply()
        aid = self.application_id()
        fiona = self.login("fiona@example.com")
        self.assertEqual(fiona.post(f"/applications/{aid}/status", data={"status": "ACCEPTED"}).status_code, 403)
        self.assertEqual(fiona.get("/applications/received").status_code, 403)
        self.assertEqual(fiona.get(f"/applications/project/{self.p_hourly}").status_code, 403)
        self.assertEqual(self.status(aid), "PENDING")
        with self.assertRaises(svc.ApplicationForbiddenError):
            svc.change_status(aid, "ACCEPTED", self.f1, "FREELANCER")

    def test_a_client_cannot_use_the_freelancer_routes(self):
        self.apply()
        aid = self.application_id()
        alice = self.login("alice@example.com")
        self.assertEqual(alice.get("/applications/mine").status_code, 403)
        self.assertEqual(alice.post(f"/applications/{aid}/withdraw").status_code, 403)
        self.assertEqual(self.status(aid), "PENDING")

    def test_admin_can_read_but_not_change(self):
        self.apply()
        aid = self.application_id()
        admin = self.login("admin@example.com")
        self.assertEqual(admin.get(f"/applications/{aid}").status_code, 200)
        self.assertEqual(admin.get(f"/applications/project/{self.p_hourly}").status_code, 200)
        self.assertEqual(admin.post(f"/applications/{aid}/status", data={"status": "ACCEPTED"}).status_code, 403)
        self.assertEqual(admin.post(f"/applications/{aid}/withdraw").status_code, 403)
        self.assertEqual(admin.get("/applications/received").status_code, 403)
        self.assertEqual(self.status(aid), "PENDING")
        with self.assertRaises(svc.ApplicationForbiddenError):
            svc.change_status(aid, "ACCEPTED", self.db.users.find_one({"role": "ADMIN"})["_id"], "ADMIN")

    def test_unknown_and_malformed_ids_give_404_and_anonymous_users_are_sent_to_login(self):
        fiona = self.login("fiona@example.com")
        for path in (f"/applications/{ObjectId()}", "/applications/not-an-id", f"/applications/project/{ObjectId()}"):
            self.assertEqual(self.login("alice@example.com").get(path).status_code, 404, path)
        self.assertEqual(fiona.post(f"/applications/{ObjectId()}/withdraw").status_code, 404)
        self.assertEqual(self.login("alice@example.com").post(f"/applications/{ObjectId()}/status", data={"status": "ACCEPTED"}).status_code, 404)
        anonymous = self.app.test_client()
        for path in ("/applications/mine", "/applications/received", f"/applications/{ObjectId()}"):
            response = anonymous.get(path)
            self.assertEqual(response.status_code, 302, path)
            self.assertIn("/login", response.headers["Location"])
        response = anonymous.post(f"/applications/{ObjectId()}/status", data={"status": "ACCEPTED"})
        self.assertIn("/login", response.headers["Location"])

    def test_the_post_redirect_target_cannot_leave_the_site(self):
        self.apply()
        aid = self.application_id()
        for target in ("https://evil.example.com", "//evil.example.com", "/client/projects"):
            response = self.login("alice@example.com").post(f"/applications/{aid}/status", data={"status": "SHORTLISTED", "next": target})
            self.assertTrue(response.headers["Location"].startswith("/applications/"), target)
            self.db.applications.update_one({"_id": ObjectId(aid)}, {"$set": {"status": "PENDING"}})

    def test_application_text_is_escaped_on_the_pages_clients_and_freelancers_see(self):
        self.apply(proposal="<script>alert(1)</script> " + GOOD_PROPOSAL)
        aid = self.application_id()
        for email, path in (("alice@example.com", f"/applications/{aid}"), ("alice@example.com", f"/applications/project/{self.p_hourly}"),
                            ("fiona@example.com", f"/applications/{aid}")):
            page = self.text(self.login(email).get(path))
            self.assertNotIn("<script>alert(1)", page, path)
        self.set_status(aid, "SHORTLISTED", note="<img src=x onerror=alert(2)>")
        self.assertNotIn("<img src=x", self.text(self.login("fiona@example.com").get("/applications/mine")))

    # -- pages that Phase 12 touched -------------------------------------------
    def test_project_page_shows_apply_then_view_application(self):
        fiona = self.login("fiona@example.com")
        self.assertIn("Apply to this project", self.text(fiona.get(f"/projects/{self.p_hourly}")))
        self.apply()
        page = self.text(fiona.get(f"/projects/{self.p_hourly}"))
        self.assertIn("View my application (Pending)", page)
        self.assertNotIn("Apply to this project", page)
        self.assertNotIn("Apply to this project", self.text(fiona.get(f"/projects/{self.p_closed}")))

    def test_client_pages_show_application_counts(self):
        self.apply("fiona@example.com")
        self.apply("sam@example.com")
        alice = self.login("alice@example.com")
        self.assertIn("Applications (2)", self.text(alice.get(f"/client/projects/{self.p_hourly}")))
        self.assertIn("Applications (2)", self.text(alice.get("/client/projects")))
        self.assertIn("2 pending", self.text(alice.get("/client/dashboard")))
        self.assertIn("My Applications (1)", self.text(self.login("fiona@example.com").get("/freelancer/dashboard")))

    def test_the_apply_workflow_does_not_modify_projects_or_api_jobs(self):
        before = {p["_id"]: p for p in self.db.projects.find({})}
        self.apply()
        aid = self.application_id()
        self.set_status(aid, "SHORTLISTED")
        self.set_status(aid, "ACCEPTED", note="ok")
        self.login("fiona@example.com").post(f"/applications/{aid}/withdraw")
        self.assertEqual({p["_id"]: p for p in self.db.projects.find({})}, before)
        self.assertEqual(self.fingerprint_collection(self.client_db[self.real_db_name]["api_jobs"]), self.api_before)

    def test_phase_10_still_excludes_projects_the_freelancer_applied_to(self):
        import services.freelancer_recommendation_service as fs
        self.apply(project=self.p_hourly)
        applied = fs.applied_project_ids(self.db, ObjectId(self.f1))
        self.assertEqual(applied, {ObjectId(self.p_hourly)})
        self.assertEqual(fs.applied_project_ids(self.db, ObjectId(self.f2)), set())

    def test_earlier_phase_pages_still_work(self):
        fiona, alice = self.login("fiona@example.com"), self.login("alice@example.com")
        for client, path in ((fiona, "/freelancer/dashboard"), (fiona, "/freelancer/profile"), (fiona, "/projects/"),
                             (fiona, f"/projects/{self.p_hourly}"), (fiona, "/freelancers/"), (fiona, f"/freelancers/{self.f1}"),
                             (alice, "/client/dashboard"), (alice, "/client/profile"), (alice, "/client/projects"),
                             (alice, f"/client/projects/{self.p_hourly}"), (alice, f"/client/projects/{self.p_hourly}/edit"),
                             (alice, "/freelancers/")):
            self.assertEqual(client.get(path).status_code, 200, path)
        self.assertEqual(fiona.get("/").status_code, 200)

    def test_existing_old_style_application_documents_still_render(self):
        """A Phase 10-style application (no proposal / rate / history) must not break any page."""
        old = {"project_id": ObjectId(self.p_hourly), "freelancer_id": ObjectId(self.f1), "status": "PENDING",
               "applied_at": datetime.now(timezone.utc)}
        aid = str(self.db.applications.insert_one(old).inserted_id)
        for email in ("fiona@example.com", "alice@example.com", "admin@example.com"):
            self.assertEqual(self.login(email).get(f"/applications/{aid}").status_code, 200, email)
        self.assertEqual(self.login("fiona@example.com").get("/applications/mine").status_code, 200)
        self.assertEqual(self.login("alice@example.com").get("/applications/received").status_code, 200)
        self.set_status(aid, "ACCEPTED")                                        # and it can be decided
        self.assertEqual(self.status(aid), "ACCEPTED")

    def test_applications_survive_when_a_project_is_deleted(self):
        from services.project_service import create_project
        doomed = create_project(self.client_a, {"title": "Fixed Flask job (doomed)", "description": "d", "budget": "50", "budget_type": "FIXED"})
        self.apply(project=doomed)
        aid = self.application_id()
        self.login("alice@example.com").post(f"/client/projects/{doomed}/delete")             # existing Phase 5 behaviour
        self.assertEqual(self.db.applications.count_documents({}), 1)                       # nothing of ours deletes it
        page = self.text(self.login("fiona@example.com").get("/applications/mine"))
        self.assertIn("Fixed Flask job (doomed)", page)                                    # kept from the snapshot
        self.assertIn("project removed", page)
        self.assertEqual(self.login("fiona@example.com").get(f"/applications/{aid}").status_code, 200)
        self.assertEqual(self.login("fiona@example.com").post(f"/applications/{aid}/withdraw").status_code, 302)
        self.assertEqual(self.status(aid), "WITHDRAWN")
        self.assertEqual(self.login("alice@example.com").get(f"/applications/{aid}").status_code, 403)      # owner unknown -> only the freelancer / admin


if __name__ == "__main__":
    unittest.main()
