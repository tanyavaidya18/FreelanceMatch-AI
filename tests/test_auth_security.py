"""Phase 24B tests: verification, OTP, reset, Google (mocked), account pages, deletion, export, block/report, injection."""

import re
import time
import unittest
from datetime import timedelta
from unittest import mock

from tests.helpers import (PASSWORD, create_admin, fresh_db, get_app, login, logged_in_client, make_client, post_form, post_json,
                           register)
import utils.db as dbm
from utils.common import utcnow


class Mail:
    """Captures what send_email would have sent (no SMTP, no network)."""

    def __init__(self):
        self.sent = []
        self.patches = [mock.patch("routes.auth_extra.send_email", side_effect=self._send)]

    def _send(self, to, subject, body, html=None):
        self.sent.append((to, subject, body))
        return True

    def __enter__(self):
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *a):
        for p in self.patches:
            p.stop()

    @property
    def last(self):
        return self.sent[-1][2]

    def otp(self):
        return re.search(r"\b(\d{6})\b", self.last).group(1)

    def token(self):
        return re.search(r"/(?:verify|reset)/([A-Za-z0-9_\-]+)", self.last).group(1)


class Base(unittest.TestCase):
    def setUp(self):
        self.db = fresh_db()
        self.app = get_app()
        self.app.config["REQUIRE_EMAIL_VERIFICATION"] = False
        self.app.config["GOOGLE_CLIENT_ID"] = self.app.config["GOOGLE_CLIENT_SECRET"] = ""
        self.mail = Mail().__enter__()

    def tearDown(self):
        self.mail.__exit__()
        self.app.config["REQUIRE_EMAIL_VERIFICATION"] = False
        self.app.config["GOOGLE_CLIENT_ID"] = self.app.config["GOOGLE_CLIENT_SECRET"] = ""

    def user(self, email):
        return self.db.users.find_one({"email": email})

    def actions(self, name):
        return self.db.audit_logs.count_documents({"action": name})

    def require_verification(self):
        self.app.config["REQUIRE_EMAIL_VERIFICATION"] = True

    def signup(self, client, email="new@example.com", role="CLIENT"):
        return post_form(client, "/register", {"name": "New Person", "email": email, "password": PASSWORD,
                                               "confirm_password": PASSWORD, "role": role})


class TestVerification(Base):
    def test_registration_gating(self):
        c = make_client(False)
        self.assertEqual(self.signup(c, "a@example.com").status_code, 302)          # not required: legacy behaviour
        self.assertNotIn("email_verified", self.user("a@example.com"))
        self.assertEqual(self.mail.sent, [])
        self.require_verification()
        r = self.signup(c, "b@example.com")
        self.assertIn("/auth/verify", r.headers["Location"])
        self.assertIs(self.user("b@example.com")["email_verified"], False)
        self.assertEqual(len(self.mail.sent), 1)
        self.assertEqual(login(c, "b@example.com").headers["Location"], "/auth/verify")   # unverified cannot log in
        with c.session_transaction() as s:
            self.assertNotIn("user_id", s)

    def test_legacy_user_without_field_counts_as_verified(self):
        self.require_verification()
        uid = register("Old", "old@example.com", "CLIENT", verified=False)
        self.db.users.update_one({"email": "old@example.com"}, {"$unset": {"email_verified": ""}})
        self.assertIn("/dashboard", login(make_client(False), "old@example.com").headers["Location"])

    def test_raw_token_and_otp_never_stored(self):
        self.require_verification()
        self.signup(make_client(False), "t@example.com")
        raw, otp = self.mail.token(), self.mail.otp()
        row = self.db.auth_tokens.find_one({})
        self.assertNotIn(raw, str(row))
        self.assertNotIn(otp, [str(v) for v in row.values()])
        from services.auth_token_service import sha256_hex
        self.assertEqual(row["token_hash"], sha256_hex(raw))

    def test_link_verifies_once_and_reuse_fails(self):
        self.require_verification()
        c = make_client(False)
        self.signup(c, "l@example.com")
        raw = self.mail.token()
        self.assertEqual(c.get(f"/auth/verify/{raw}").status_code, 200)             # GET does not consume
        self.assertIs(self.user("l@example.com")["email_verified"], False)
        self.assertEqual(c.post(f"/auth/verify/{raw}").status_code, 302)
        self.assertIs(self.user("l@example.com")["email_verified"], True)
        self.assertEqual(c.post(f"/auth/verify/{raw}").status_code, 400)            # single use
        self.assertEqual(self.actions("email_verified"), 1)

    def test_expired_token_and_code_fail(self):
        self.require_verification()
        c = make_client(False)
        self.signup(c, "e@example.com")
        raw, otp = self.mail.token(), self.mail.otp()
        self.db.auth_tokens.update_many({}, {"$set": {"expires_at": utcnow() - timedelta(minutes=1)}})
        self.assertEqual(c.post(f"/auth/verify/{raw}").status_code, 400)
        self.assertEqual(c.post("/auth/verify", data={"email": "e@example.com", "code": otp}).status_code, 400)
        self.assertIs(self.user("e@example.com")["email_verified"], False)

    def test_code_verifies_and_lockout_after_five_wrong(self):
        self.require_verification()
        c = make_client(False)
        self.signup(c, "o@example.com")
        otp = self.mail.otp()
        wrong = "000000" if otp != "000000" else "111111"
        for _ in range(5):
            self.assertEqual(c.post("/auth/verify", data={"email": "o@example.com", "code": wrong}).status_code, 400)
        r = c.post("/auth/verify", data={"email": "o@example.com", "code": otp})      # right code, but locked
        self.assertEqual(r.status_code, 400)
        self.assertIs(self.user("o@example.com")["email_verified"], False)
        c.post("/auth/verify/resend", data={"email": "o@example.com"})                # a fresh code works
        self.assertEqual(c.post("/auth/verify", data={"email": "o@example.com", "code": self.mail.otp()}).status_code, 302)
        self.assertIs(self.user("o@example.com")["email_verified"], True)

    def test_responses_do_not_reveal_whether_an_email_exists(self):
        self.require_verification()
        c = make_client(False)
        self.signup(c, "real@example.com")
        c.get("/auth/verify")                                                          # consume the sign-up flash message
        a = c.post("/auth/verify", data={"email": "real@example.com", "code": "123456"})
        b = c.post("/auth/verify", data={"email": "ghost@example.com", "code": "123456"})
        self.assertEqual(a.status_code, b.status_code)
        self.assertEqual(re.sub(r'value="[^"]*"', "", a.get_data(as_text=True)), re.sub(r'value="[^"]*"', "", b.get_data(as_text=True)))
        n = len(self.mail.sent)
        r1 = c.post("/auth/verify/resend", data={"email": "real@example.com"})
        r2 = c.post("/auth/verify/resend", data={"email": "ghost@example.com"})
        self.assertEqual((r1.status_code, r1.headers["Location"]), (r2.status_code, r2.headers["Location"]))
        self.assertEqual(len(self.mail.sent), n + 1)                                 # only the real one got mail

    def test_resend_is_rate_limited(self):
        self.require_verification()
        c = make_client(False)
        self.signup(c, "r@example.com")
        for _ in range(6):
            c.post("/auth/verify/resend", data={"email": "r@example.com"})
        self.assertLessEqual(len(self.mail.sent), 4)                                 # 1 signup + at most 3 resends

    def test_production_without_smtp_does_not_pretend_to_send(self):
        from utils.emailer import send_email
        with mock.patch("routes.auth_extra.send_email", self.mail._send):
            pass
        self.mail.__exit__()
        with self.app.app_context():
            self.app.config["PRODUCTION"], self.app.config["SMTP_HOST"] = True, ""
            try:
                self.assertFalse(send_email("x@example.com", "s", "b"))
            finally:
                self.app.config["PRODUCTION"] = False
        self.mail = Mail().__enter__()


class TestPasswordReset(Base):
    def test_identical_response_for_unknown_and_known(self):
        register("Pat", "pat@example.com", "CLIENT")
        c = make_client(False)
        a = c.post("/auth/forgot", data={"email": "pat@example.com"})
        b = c.post("/auth/forgot", data={"email": "nobody@example.com"})
        self.assertEqual((a.status_code, a.get_data()), (b.status_code, b.get_data()))
        self.assertEqual(len(self.mail.sent), 1)

    def test_reset_flow_rules_single_use_and_session_invalidation(self):
        register("Pat", "pat@example.com", "CLIENT")
        old, c = make_client(False), make_client(False)
        login(old, "pat@example.com")
        self.assertEqual(old.get("/client/dashboard").status_code, 200)
        c.post("/auth/forgot", data={"email": "pat@example.com"})
        raw = self.mail.token()
        self.assertNotIn(raw, str(self.db.auth_tokens.find_one({})))
        self.assertEqual(c.get(f"/auth/reset/{raw}").status_code, 200)
        weak = c.post(f"/auth/reset/{raw}", data={"password": "short", "confirm_password": "short"})
        self.assertEqual(weak.status_code, 400)                                       # rules enforced, token kept
        mismatch = c.post(f"/auth/reset/{raw}", data={"password": "Newpass123", "confirm_password": "Other123"})
        self.assertEqual(mismatch.status_code, 400)
        time.sleep(0.02)
        ok = c.post(f"/auth/reset/{raw}", data={"password": "Newpass123", "confirm_password": "Newpass123"})
        self.assertEqual(ok.status_code, 302)
        self.assertEqual(c.post(f"/auth/reset/{raw}", data={"password": "Another123", "confirm_password": "Another123"}).status_code, 400)
        self.assertIsNotNone(self.user("pat@example.com")["password_changed_at"])
        r = old.get("/client/dashboard")                                              # the old session died
        self.assertEqual(r.status_code, 302)
        self.assertIn("/login", r.headers["Location"])
        fresh = make_client(False)
        self.assertEqual(login(fresh, "pat@example.com", "Newpass123").status_code, 302)
        self.assertEqual(fresh.get("/client/dashboard").status_code, 200)
        self.assertEqual(self.actions("password_reset"), 1)

    def test_expired_reset_token(self):
        register("Pat", "pat@example.com", "CLIENT")
        c = make_client(False)
        c.post("/auth/forgot", data={"email": "pat@example.com"})
        raw = self.mail.token()
        self.db.auth_tokens.update_many({}, {"$set": {"expires_at": utcnow() - timedelta(seconds=1)}})
        self.assertEqual(c.get(f"/auth/reset/{raw}").status_code, 400)

    def test_forgot_is_rate_limited(self):
        c = make_client(False)
        codes = [c.post("/auth/forgot", data={"email": f"x{i}@example.com"}).status_code for i in range(12)]
        self.assertIn(429, codes)


class TestLoginOtp(Base):
    def test_two_step_login(self):
        register("Pat", "pat@example.com", "CLIENT")
        c = make_client(False)
        login(c, "pat@example.com")
        r = post_form(c, "/account/login-otp", {"enabled": "1", "current_password": PASSWORD})
        self.assertTrue(self.user("pat@example.com")["login_otp_enabled"])
        self.assertEqual(self.actions("login_otp_enabled"), 1)
        c2 = make_client(False)
        r = login(c2, "pat@example.com")
        self.assertIn("/auth/login-otp", r.headers["Location"])
        self.assertEqual(c2.get("/client/dashboard").status_code, 302)                # password alone is not a login
        bad = c2.post("/auth/login-otp", data={"code": "000000" if self.mail.otp() != "000000" else "111111"})
        self.assertEqual(bad.status_code, 400)
        good = c2.post("/auth/login-otp", data={"code": self.mail.otp()})
        self.assertEqual(good.status_code, 302)
        self.assertEqual(c2.get("/client/dashboard").status_code, 200)

    def test_login_otp_lockout(self):
        register("Pat", "pat@example.com", "CLIENT")
        self.db.users.update_one({"email": "pat@example.com"}, {"$set": {"login_otp_enabled": True}})
        c = make_client(False)
        login(c, "pat@example.com")
        otp = self.mail.otp()
        wrong = "000000" if otp != "000000" else "111111"
        for _ in range(5):
            c.post("/auth/login-otp", data={"code": wrong})
        r = c.post("/auth/login-otp", data={"code": otp})
        self.assertNotEqual(r.status_code, 200)
        self.assertEqual(c.get("/client/dashboard").status_code, 302)


class TestGoogle(Base):
    def setUp(self):
        super().setUp()
        self.app.config["GOOGLE_CLIENT_ID"], self.app.config["GOOGLE_CLIENT_SECRET"] = "id", "secret"
        self.claims = {"sub": "g-1", "email": "g@example.com", "email_verified": True, "name": "Gina G"}

    def start(self, c):
        with mock.patch("services.oauth_service.authorize_redirect", side_effect=lambda uri, st, n: ("", 302, {"Location": "https://accounts.google.com/x"})) as m:
            self.assertEqual(c.get("/auth/google").status_code, 302)
        return m.call_args.args[1]

    def callback(self, c, state, claims=None):
        with mock.patch("services.oauth_service.exchange", return_value=claims or self.claims) as ex:
            r = c.get("/auth/google/callback", query_string={"state": state, "code": "abc"})
        return r, ex

    def test_disabled_without_credentials(self):
        self.app.config["GOOGLE_CLIENT_ID"] = ""
        self.assertEqual(make_client(False).get("/auth/google").status_code, 404)
        self.assertEqual(make_client(False).get("/auth/google/callback").status_code, 404)

    def test_state_mismatch_rejected_without_exchange(self):
        c = make_client(False)
        self.start(c)
        r, ex = self.callback(c, "forged")
        self.assertIn("/login", r.headers["Location"])
        ex.assert_not_called()
        self.assertIsNone(self.user("g@example.com"))

    def test_missing_session_state_rejected(self):
        r, ex = self.callback(make_client(False), "anything")
        ex.assert_not_called()

    def test_unverified_google_email_is_refused_and_does_not_link(self):
        register("Real Gina", "g@example.com", "CLIENT")
        c = make_client(False)
        state = self.start(c)
        r, _ = self.callback(c, state, dict(self.claims, email_verified=False))
        self.assertIn("/login", r.headers["Location"])
        self.assertNotIn("google_sub", self.user("g@example.com"))
        c2 = make_client(False)
        r, _ = self.callback(c2, self.start(c2), dict(self.claims, email_verified="false"))
        self.assertNotIn("google_sub", self.user("g@example.com"))

    def test_links_existing_account_when_verified(self):
        register("Real Gina", "g@example.com", "FREELANCER")
        c = make_client(False)
        r, _ = self.callback(c, self.start(c))
        self.assertIn("/dashboard", r.headers["Location"])
        self.assertEqual(self.user("g@example.com")["google_sub"], "g-1")

    def test_new_user_chooses_role_never_admin(self):
        c = make_client(False)
        r, _ = self.callback(c, self.start(c))
        self.assertIn("/auth/google/choose", r.headers["Location"])
        self.assertIsNone(self.user("g@example.com"))                                 # nothing created until a role is chosen
        self.assertEqual(c.post("/auth/google/choose", data={"role": "ADMIN"}).status_code, 400)
        self.assertIsNone(self.user("g@example.com"))
        self.assertEqual(c.post("/auth/google/choose", data={"role": "FREELANCER"}).status_code, 302)
        u = self.user("g@example.com")
        self.assertEqual((u["role"], u["google_sub"], u["email_verified"]), ("FREELANCER", "g-1", True))
        self.assertIsNotNone(self.db.freelancers.find_one({"user_id": u["_id"]}))
        c2 = make_client(False)                                                       # next time: straight in by google_sub
        r, _ = self.callback(c2, self.start(c2))
        self.assertIn("/dashboard", r.headers["Location"])

    def test_admin_account_cannot_be_linked(self):
        create_admin("g@example.com")
        c = make_client(False)
        r, _ = self.callback(c, self.start(c))
        self.assertIn("/login", r.headers["Location"])
        self.assertNotIn("google_sub", self.user("g@example.com"))


class TestSessionSecurity(Base):
    def test_session_is_permanent_with_iat_and_idle_timeout(self):
        register("Pat", "pat@example.com", "CLIENT")
        c = make_client(False)
        login(c, "pat@example.com")
        with c.session_transaction() as s:
            self.assertTrue(s.permanent)
            self.assertIn("iat", s)
            s["last_seen"] = time.time() - 3 * 3600
        r = c.get("/client/dashboard")
        self.assertEqual(r.status_code, 302)
        with c.session_transaction() as s:
            self.assertNotIn("user_id", s)

    def test_login_audit_without_password(self):
        register("Pat", "pat@example.com", "CLIENT")
        c = make_client(False)
        login(c, "pat@example.com", "Wrong-pass1")
        login(c, "pat@example.com")
        c.get("/logout")
        for a in ("login_failed", "login", "logout"):
            self.assertEqual(self.actions(a), 1, a)
        self.assertNotIn("Wrong-pass1", str(list(self.db.audit_logs.find({}))))
        self.assertNotIn(PASSWORD, str(list(self.db.audit_logs.find({}))))

    def test_suspended_user_cannot_log_in(self):
        register("Pat", "pat@example.com", "CLIENT")
        self.db.users.update_one({"email": "pat@example.com"}, {"$set": {"status": "SUSPENDED"}})
        r = login(make_client(False), "pat@example.com")
        self.assertEqual(r.status_code, 403)


class TestAccount(Base):
    def test_settings_page_and_password_change(self):
        c, uid = logged_in_client("Pat", "pat@example.com", "CLIENT", csrf=False)
        other = make_client(False)
        login(other, "pat@example.com")
        self.assertEqual(c.get("/account/settings").status_code, 200)
        time.sleep(0.02)
        bad = c.post("/account/password", data={"current_password": "nope", "new_password": "Newpass123", "confirm_password": "Newpass123"})
        self.assertEqual(self.actions("password_changed"), 0)
        c.post("/account/password", data={"current_password": PASSWORD, "new_password": "Newpass123", "confirm_password": "Newpass123"})
        self.assertEqual(self.actions("password_changed"), 1)
        self.assertEqual(c.get("/client/dashboard").status_code, 200)                 # this session survives
        self.assertEqual(other.get("/client/dashboard").status_code, 302)             # others do not
        c.post("/account/password", data={"current_password": "Newpass123", "new_password": "x", "confirm_password": "x"})
        self.assertEqual(self.actions("password_changed"), 1)

    def test_account_pages_require_login_and_csrf(self):
        c = make_client(True)
        self.assertEqual(c.get("/account/settings").status_code, 302)
        register("Pat", "pat@example.com", "CLIENT")
        login(c, "pat@example.com")
        self.assertEqual(c.post("/account/privacy", data={"show_email": "1"}).status_code, 400)        # no CSRF token
        self.assertEqual(post_form(c, "/account/privacy", {"show_email": "1"}).status_code, 302)

    def test_privacy_flags_are_honoured_with_unchanged_defaults(self):
        fid = register("Fay", "fay@example.com", "FREELANCER")
        viewer, _ = logged_in_client("Cara", "cara@example.com", "CLIENT", csrf=False)
        page = viewer.get(f"/freelancers/{fid}")
        self.assertEqual(page.status_code, 200)
        self.assertNotIn("fay@example.com", page.get_data(as_text=True))              # default: email hidden, profile public
        f, _ = None, None
        fc = make_client(False)
        login(fc, "fay@example.com")
        fc.post("/account/privacy", data={"show_email": "1", "public_profile": "1"})
        self.assertIn("fay@example.com", viewer.get(f"/freelancers/{fid}").get_data(as_text=True))
        fc.post("/account/privacy", data={"show_email": "1"})                          # public_profile unchecked -> private
        self.assertEqual(viewer.get(f"/freelancers/{fid}").status_code, 404)
        self.assertNotIn("Fay", viewer.get("/freelancers/").get_data(as_text=True))

    def test_export_contains_only_own_data(self):
        a, aid = logged_in_client("Alice", "alice@example.com", "FREELANCER", csrf=False)
        bid = register("Bob", "bob@example.com", "FREELANCER")
        self.db.notifications.insert_one({"user_id": __import__("bson").ObjectId(aid), "type": "x", "title": "alice-note", "read": False, "created_at": utcnow()})
        self.db.notifications.insert_one({"user_id": __import__("bson").ObjectId(bid), "type": "x", "title": "bob-secret-note", "read": False, "created_at": utcnow()})
        self.db.freelancers.update_one({"user_id": __import__("bson").ObjectId(bid)}, {"$set": {"bio": "bob-private-bio"}})
        r = a.get("/account/export")
        self.assertEqual(r.status_code, 200)
        self.assertIn("attachment", r.headers["Content-Disposition"])
        text = r.get_data(as_text=True)
        self.assertIn("alice-note", text)
        self.assertNotIn("bob-secret-note", text)
        self.assertNotIn("bob-private-bio", text)
        self.assertNotIn("bob@example.com", text)
        self.assertNotIn("password_hash", text)
        self.assertEqual(make_client(False).get("/account/export").status_code, 302)

    def test_block_unblock_report(self):
        a, aid = logged_in_client("Alice", "alice@example.com", "CLIENT", csrf=False)
        bid = register("Bob", "bob@example.com", "FREELANCER")
        a.post(f"/account/block/{bid}")
        self.assertEqual(self.db.user_blocks.count_documents({}), 1)
        self.assertIn("Bob", a.get("/account/settings").get_data(as_text=True))
        a.post(f"/account/unblock/{bid}")
        self.assertEqual(self.db.user_blocks.count_documents({}), 0)
        a.post(f"/account/block/{aid}")                                                # cannot block yourself
        self.assertEqual(self.db.user_blocks.count_documents({}), 0)
        a.post(f"/account/block/not-an-id")
        a.post(f"/account/report/{bid}", data={"reason": "bogus"})
        self.assertEqual(self.db.user_reports.count_documents({}), 0)
        a.post(f"/account/report/{bid}", data={"reason": "spam", "details": "annoying"})
        rep = self.db.user_reports.find_one({})
        self.assertEqual((rep["status"], rep["reason"], str(rep["reported_id"])), ("OPEN", "spam", bid))
        a.post(f"/account/report/{bid}", data={"reason": "spam"})                      # duplicate open report refused
        self.assertEqual(self.db.user_reports.count_documents({}), 1)
        self.assertIn("spam", a.get("/account/settings").get_data(as_text=True))

    def test_report_is_rate_limited_and_csrf_protected(self):
        c = make_client(True)
        register("Alice", "alice@example.com", "CLIENT")
        login(c, "alice@example.com")
        bid = register("Bob", "bob@example.com", "FREELANCER")
        self.assertEqual(c.post(f"/account/report/{bid}", data={"reason": "spam"}).status_code, 400)
        codes = [post_form(c, f"/account/report/{bid}", {"reason": "bogus"}).status_code for _ in range(14)]
        self.assertIn(429, codes)

    def test_deletion_anonymises_and_keeps_other_partys_records(self):
        fc, fid = logged_in_client("Fay Free", "fay@example.com", "FREELANCER", csrf=False)
        cid = register("Cara Client", "cara@example.com", "CLIENT")
        from bson import ObjectId
        f, c = ObjectId(fid), ObjectId(cid)
        self.db.freelancers.update_one({"user_id": f}, {"$set": {"bio": "my bio", "skills": ["Python"], "headline": "H"}})
        self.db.notifications.insert_one({"user_id": f, "type": "x", "read": False, "created_at": utcnow()})
        self.db.chatbot_history.insert_one({"user_id": f, "role": "user", "text": "hi", "created_at": utcnow()})
        self.db.resumes.insert_one({"user_id": f, "file_id": ObjectId(), "uploaded_at": utcnow()})
        import tempfile, os
        with tempfile.TemporaryDirectory() as root:
            self.app.config["UPLOAD_ROOT"] = root
            os.makedirs(os.path.join(root, "resume"))
            with open(os.path.join(root, "resume", "x.pdf"), "wb") as fh:
                fh.write(b"%PDF-1.4")
            self.db.files.insert_one({"owner_id": f, "kind": "resume", "stored_name": "x.pdf", "created_at": utcnow()})
            pid = self.db.projects.insert_one({"title": "P", "client_id": c, "status": "IN_PROGRESS", "created_at": utcnow()}).inserted_id
            self.db.project_contracts.insert_one({"project_id": pid, "client_id": c, "freelancer_id": f, "status": "IN_PROGRESS", "created_at": utcnow()})
            self.db.reviews.insert_one({"project_id": pid, "reviewer_id": c, "reviewee_id": f, "rating": 5, "created_at": utcnow()})
            self.db.users.update_one({"_id": f}, {"$set": {"google_sub": "g-9"}})
            before_other = self.db.clients.find_one({"user_id": c})
            api_before = self.db.api_jobs.count_documents({})

            bad = fc.post("/account/delete", data={"password": "wrong-pass1", "confirm": "DELETE"})
            self.assertNotEqual(self.db.users.find_one({"_id": f}).get("status"), "DELETED")      # wrong password
            fc.post("/account/delete", data={"password": PASSWORD, "confirm": "nope"})
            self.assertNotEqual(self.db.users.find_one({"_id": f}).get("status"), "DELETED")
            r = fc.post("/account/delete", data={"password": PASSWORD, "confirm": "DELETE"})
            self.assertEqual(r.status_code, 302)
            self.assertFalse(os.path.exists(os.path.join(root, "resume", "x.pdf")))
        u = self.db.users.find_one({"_id": f})
        self.assertEqual((u["status"], u["name"]), ("DELETED", "Deleted user"))
        self.assertNotIn("fay@example.com", u["email"])
        self.assertTrue(u["email"].endswith("@deleted.invalid"))
        self.assertNotIn("google_sub", u)
        prof = self.db.freelancers.find_one({"user_id": f})
        self.assertEqual((prof["bio"], prof["skills"], prof["headline"]), ("", [], ""))
        for coll in ("notifications", "chatbot_history", "resumes", "files"):
            self.assertEqual(self.db[coll].count_documents({}), 0, coll)
        self.assertEqual(self.db.project_contracts.count_documents({}), 1)            # kept for the client
        self.assertEqual(self.db.reviews.count_documents({}), 1)
        self.assertEqual(self.db.clients.find_one({"user_id": c}), before_other)      # others untouched
        self.assertEqual(self.db.users.find_one({"_id": c})["name"], "Cara Client")
        self.assertEqual(self.db.api_jobs.count_documents({}), api_before)
        self.assertEqual(self.actions("account_deleted"), 1)
        self.assertEqual(fc.get("/freelancer/dashboard").status_code, 302)            # session invalidated
        self.assertEqual(login(make_client(False), "fay@example.com").status_code, 200)   # cannot log in again

    def test_admin_cannot_be_deleted_here(self):
        create_admin("root@example.com")
        c = make_client(False)
        login(c, "root@example.com")
        c.post("/account/delete", data={"password": PASSWORD, "confirm": "DELETE"})
        self.assertNotEqual(self.user("root@example.com").get("status"), "DELETED")


class TestInjection(Base):
    def test_clean_str_refuses_operators(self):
        from utils.common import clean_str, to_oid
        for bad in ({"$ne": ""}, ["a"], {"$gt": ""}, None, 5):
            self.assertEqual(clean_str(bad), "")
            self.assertIsNone(to_oid(bad))

    def test_login_with_operator_style_form_fields_fails(self):
        register("Pat", "pat@example.com", "CLIENT")
        c = make_client(False)
        r = c.post("/login", data={"email[$ne]": "x", "password[$ne]": "x"})
        self.assertEqual(r.status_code, 200)
        r = c.post("/login", json={"email": {"$ne": ""}, "password": {"$ne": ""}})
        self.assertNotEqual(r.status_code, 302)
        with c.session_transaction() as s:
            self.assertNotIn("user_id", s)

    def test_json_bodies_with_operators_cannot_change_queries(self):
        c, _ = logged_in_client("Pat", "pat@example.com", "FREELANCER", csrf=False)
        for url, payload in (("/chatbot/message", {"message": {"$ne": ""}}), ("/assistant/generate", {"kind": {"$ne": ""}, "target_id": {"$gt": ""}}),
                             ("/budget/api/estimate", {"title": {"$ne": ""}, "skills": {"$ne": 1}})):
            r = c.post(url, json=payload)
            self.assertIn(r.status_code, (400, 403, 404, 422), url)
        pid = {"$ne": None}
        r = c.post("/account/report/" + "0" * 24, json={"reason": pid})
        self.assertEqual(self.db.user_reports.count_documents({}), 0)

    def test_array_and_operator_query_strings_are_inert(self):
        register("Fay", "fay@example.com", "FREELANCER")
        c, _ = logged_in_client("Cara", "cara@example.com", "CLIENT", csrf=False)
        for qs in ("keyword[$ne]=x", "skill[]=python&skill[]=x", "keyword[$regex]=.*", "min_experience[$gt]=0", "page[$gt]=1"):
            self.assertIn(c.get("/freelancers/?" + qs).status_code, (200, 400))
        admin = make_client(False)
        create_admin()
        login(admin, "admin@example.com")
        self.assertEqual(admin.get("/admin/audit?action[$ne]=x&actor[$ne]=y").status_code, 200)
        self.assertEqual(admin.get("/admin/flagged?status[$ne]=x").status_code, 200)

    def test_auth_forms_with_json_do_not_crash(self):
        c = make_client(False)
        for url in ("/auth/forgot", "/auth/verify", "/auth/verify/resend", "/auth/login-otp"):
            self.assertLess(c.post(url, json={"email": {"$ne": ""}, "code": ["1"]}).status_code, 500, url)


if __name__ == "__main__":
    unittest.main()
