"""Phase 20 tests: messaging rules, notifications centre, deadline reminders. mongomock only, no network."""
import unittest
from datetime import timedelta

import io
import re
from tests.helpers import create_admin, csrf_token, fresh_db, logged_in_client, make_client, post_json, register


class MessagingServiceTests(unittest.TestCase):
    def setUp(self):
        self.db = fresh_db()
        self.client_id = register("Cara Client", "cara@example.com", "CLIENT")
        self.free_id = register("Frank Free", "frank@example.com", "FREELANCER")
        self.free2 = register("Fay Free", "fay@example.com", "FREELANCER")

    def test_only_client_freelancer_pairs(self):
        from services import messaging_service as ms
        with self.assertRaises(ms.MessagingError):
            ms.get_or_create_conversation(self.free_id, self.free2)
        with self.assertRaises(ms.MessagingError):
            ms.get_or_create_conversation(self.client_id, self.client_id)
        admin = create_admin()
        with self.assertRaises(ms.MessagingError):
            ms.get_or_create_conversation(self.client_id, admin)

    def test_conversation_idempotent_and_send_unread_notify(self):
        from services import messaging_service as ms
        a = ms.get_or_create_conversation(self.client_id, self.free_id)
        b = ms.get_or_create_conversation(self.free_id, self.client_id)
        self.assertEqual(a["_id"], b["_id"])
        cid = str(a["_id"])
        ms.send_message(self.client_id, cid, "hello <b>x</b>")
        ms.send_message(self.client_id, cid, "second")
        self.assertEqual(ms.unread_total(self.free_id), 2)
        self.assertEqual(self.db.notifications.count_documents({"type": "message"}), 1)   # coalesced
        ms.mark_read(self.free_id, cid)
        self.assertEqual(ms.unread_total(self.free_id), 0)

    def test_validation_and_outsider(self):
        from services import messaging_service as ms
        cid = str(ms.get_or_create_conversation(self.client_id, self.free_id)["_id"])
        with self.assertRaises(ms.MessagingError):
            ms.send_message(self.client_id, cid, "   ")
        with self.assertRaises(ms.MessagingError):
            ms.send_message(self.client_id, cid, "x" * 2001)
        with self.assertRaises(ms.MessagingError) as ctx:
            ms.send_message(self.free2, cid, "intruder")
        self.assertEqual(ctx.exception.status, 404)
        with self.assertRaises(ms.MessagingError):
            ms.history(self.free2, cid)

    def test_block_prevents_messages(self):
        from services import messaging_service as ms
        from services.safety_service import block_user
        cid = str(ms.get_or_create_conversation(self.client_id, self.free_id)["_id"])
        block_user(self.free_id, self.client_id)
        with self.assertRaises(ms.MessagingError):
            ms.send_message(self.client_id, cid, "hi")

    def test_rate_limit(self):
        from services import messaging_service as ms
        cid = str(ms.get_or_create_conversation(self.client_id, self.free_id)["_id"])
        for i in range(ms.SEND_LIMIT[0]):
            ms.send_message(self.client_id, cid, f"m{i}")
        with self.assertRaises(ms.MessagingError) as ctx:
            ms.send_message(self.client_id, cid, "one too many")
        self.assertEqual(ctx.exception.status, 429)


class MessagingRouteTests(unittest.TestCase):
    def setUp(self):
        fresh_db()
        self.c, self.cid = logged_in_client("Cara Client", "cara@example.com", "CLIENT")
        self.f, self.fid = logged_in_client("Frank Free", "frank@example.com", "FREELANCER")
        self.o, self.oid = logged_in_client("Olga Other", "olga@example.com", "FREELANCER")

    def test_flow_and_outsider_404(self):
        r = self.c.get(f"/messages/start/{self.fid}")
        self.assertEqual(r.status_code, 302)
        conv = r.headers["Location"].rsplit("/", 1)[-1]
        r = post_json(self.c, f"/messages/{conv}/send", {"body": "Hi there"})
        self.assertEqual(r.status_code, 201)
        self.assertIn("Hi there", self.f.get(f"/messages/{conv}").get_data(as_text=True))
        self.assertEqual(self.o.get(f"/messages/{conv}").status_code, 404)
        self.assertEqual(self.o.get(f"/messages/{conv}/history").status_code, 404)
        self.assertEqual(post_json(self.o, f"/messages/{conv}/send", {"body": "x"}).status_code, 404)

    def test_csrf_required(self):
        client = make_client(csrf=True)
        from tests.helpers import login
        login(client, "cara@example.com")
        conv = client.get(f"/messages/start/{self.fid}").headers["Location"].rsplit("/", 1)[-1]
        r = client.post(f"/messages/{conv}/send", json={"body": "no token"})
        self.assertEqual(r.status_code, 400)

    def test_login_required(self):
        self.assertEqual(make_client().get("/messages/").status_code, 302)


def _conv(client, other_id):
    return client.get(f"/messages/start/{other_id}").headers["Location"].rsplit("/", 1)[-1]


class MessagingMoreRouteTests(unittest.TestCase):
    def setUp(self):
        self.db = fresh_db()
        self.c, self.cid = logged_in_client("Cara Client", "cara@example.com", "CLIENT")
        self.f, self.fid = logged_in_client("Frank Free", "frank@example.com", "FREELANCER")
        self.o, self.oid = logged_in_client("Olga Other", "olga@example.com", "FREELANCER")
        self.conv = _conv(self.c, self.fid)

    def test_same_role_refused(self):
        r = self.f.get(f"/messages/start/{self.oid}")
        self.assertNotEqual(r.status_code, 500)
        self.assertEqual(self.db.conversations.count_documents({}), 1)

    def test_outsider_cannot_read_thread_history_upload(self):
        for url in (f"/messages/{self.conv}", f"/messages/{self.conv}/history"):
            self.assertEqual(self.o.get(url).status_code, 404)
        self.assertEqual(post_json(self.o, f"/messages/{self.conv}/send", {"body": "x"}).status_code, 404)

    def test_history_pagination_and_polling(self):
        from services import messaging_service as ms
        for i in range(25):
            ms.send_message(self.cid, self.conv, f"m{i}", rate_limit=False)
        d = self.f.get(f"/messages/{self.conv}/history?limit=10").get_json()
        self.assertEqual(len(d["messages"]), 10)
        self.assertTrue(d["has_more"])
        first = d["messages"][0]["id"]
        d2 = self.f.get(f"/messages/{self.conv}/history?limit=10&before={first}").get_json()
        self.assertEqual(len(d2["messages"]), 10)
        self.assertLess(d2["messages"][-1]["id"], first)
        d3 = self.f.get(f"/messages/{self.conv}/history?after={d['messages'][-1]['id']}").get_json()
        self.assertEqual(d3["messages"], [])

    def test_unread_per_conversation_and_total(self):
        post_json(self.c, f"/messages/{self.conv}/send", {"body": "hello"})
        self.assertEqual(self.f.get("/messages/api/unread").get_json()["count"], 1)
        convs = self.f.get("/messages/api/conversations").get_json()
        items = convs.get("items") or convs.get("conversations")
        self.assertEqual(items[0]["unread"], 1)
        post_json(self.f, f"/messages/{self.conv}/read")
        self.assertEqual(self.f.get("/messages/api/unread").get_json()["count"], 0)

    def test_block_unblock_and_report(self):
        self.assertEqual(post_json(self.f, f"/messages/{self.conv}/block").status_code, 200)
        self.assertGreaterEqual(post_json(self.c, f"/messages/{self.conv}/send", {"body": "hi"}).status_code, 400)
        post_json(self.f, f"/messages/{self.conv}/unblock")
        self.assertEqual(post_json(self.c, f"/messages/{self.conv}/send", {"body": "hi"}).status_code, 201)
        r = post_json(self.f, f"/messages/{self.conv}/report", {"reason": "spam", "details": "bad"})
        self.assertEqual(r.status_code, 201, r.get_data(as_text=True))
        self.assertEqual(self.db.user_reports.count_documents({}), 1)
        self.assertEqual(post_json(self.o, f"/messages/{self.conv}/report", {"reason": "spam"}).status_code, 404)

    def test_attachments_allowed_and_denied(self):
        def up(client, conv, name, data):
            return client.post(f"/messages/{conv}/upload", data={"file": (io.BytesIO(data), name)},
                               headers={"X-CSRF-Token": csrf_token(client)}, content_type="multipart/form-data")
        r = up(self.c, self.conv, "note.txt", b"hello")
        self.assertEqual(r.status_code, 201, r.get_data(as_text=True))
        fid = r.get_json()["attachment"]["file_id"]
        self.assertEqual(up(self.c, self.conv, "evil.exe", b"MZ").status_code, 400)
        self.assertEqual(up(self.o, self.conv, "n.txt", b"x").status_code, 404)
        # another user's file id cannot be attached
        r = post_json(self.f, f"/messages/{self.conv}/send", {"body": "x", "attachments": [fid]})
        self.assertGreaterEqual(r.status_code, 400)
        r = post_json(self.c, f"/messages/{self.conv}/send", {"body": "see", "attachments": [fid]})
        self.assertEqual(r.status_code, 201, r.get_data(as_text=True))
        self.assertEqual(self.f.get(f"/files/{fid}").status_code, 200)
        self.assertIn(self.o.get(f"/files/{fid}").status_code, (403, 404))

    def test_search_scope_and_regex_escape(self):
        from services import messaging_service as ms
        ms.send_message(self.cid, self.conv, "project (alpha)", rate_limit=False)
        oc, _ = None, None
        other = ms.get_or_create_conversation(self.oid, self.cid)
        ms.send_message(self.oid, str(other["_id"]), "secret zebra", rate_limit=False)
        mine = ms.list_conversations(self.fid, "alpha")
        self.assertEqual(len(mine), 1)
        self.assertEqual(ms.list_conversations(self.fid, "zebra"), [])
        self.assertEqual(ms.list_conversations(self.fid, ".*"), [])
        self.assertEqual(len(ms.list_conversations(self.fid, "(alpha)")), 1)

    def test_xss_inert(self):
        payload = "<script>alert(1)</script>"
        post_json(self.c, f"/messages/{self.conv}/send", {"body": payload})
        html = self.f.get(f"/messages/{self.conv}").get_data(as_text=True)
        self.assertNotIn(payload, html)
        self.assertIn("&lt;script&gt;", html)
        js = open("static/js/messaging.js").read()
        self.assertNotIn("innerHTML", js)

    def test_csrf_enforced_on_send(self):
        c = make_client(csrf=True)
        from tests.helpers import login
        login(c, "cara@example.com")
        self.assertEqual(c.post(f"/messages/{self.conv}/send", json={"body": "x"}).status_code, 400)


class SocketTests(unittest.TestCase):
    def setUp(self):
        self.db = fresh_db()
        from services import messaging_service as ms
        ms.reset_realtime_state()
        self.c, self.cid = logged_in_client("Cara Client", "cara@example.com", "CLIENT")
        self.f, self.fid = logged_in_client("Frank Free", "frank@example.com", "FREELANCER")
        self.o, self.oid = logged_in_client("Olga Other", "olga@example.com", "FREELANCER")
        self.conv = _conv(self.c, self.fid)

    def sock(self, client, token=True):
        from extensions import socketio
        auth = {"csrf": csrf_token(client)} if token is True else token
        return socketio.test_client(client.application, flask_test_client=client, auth=auth)

    def test_unauthenticated_and_bad_csrf_rejected(self):
        from extensions import socketio
        anon = make_client()
        s = socketio.test_client(anon.application, flask_test_client=anon, auth={"csrf": "x"})
        self.assertFalse(s.is_connected())
        s2 = self.sock(self.c, token={"csrf": "wrong"})
        self.assertFalse(s2.is_connected())
        s3 = self.sock(self.c, token=None)
        self.assertFalse(s3.is_connected())

    def test_send_receive_unread_typing_join_rules(self):
        sc, sf, so = self.sock(self.c), self.sock(self.f), self.sock(self.o)
        self.assertTrue(sc.is_connected() and sf.is_connected())
        self.assertTrue(sf.emit("join_conversation", {"conversation_id": self.conv}, callback=True)["ok"])
        self.assertTrue(sc.emit("join_conversation", {"conversation_id": self.conv}, callback=True)["ok"])
        self.assertFalse(so.emit("join_conversation", {"conversation_id": self.conv}, callback=True)["ok"])
        sf.get_received()
        ack = sc.emit("send_message", {"conversation_id": self.conv, "body": "<b>hi</b>"}, callback=True)
        self.assertTrue(ack["ok"])
        names = [m["name"] for m in sf.get_received()]
        self.assertIn("message", names)
        self.assertNotIn("message", [m["name"] for m in so.get_received()])
        sc.emit("typing", {"conversation_id": self.conv, "typing": True})
        self.assertIn("typing", [m["name"] for m in sf.get_received()])
        self.assertFalse(so.emit("send_message", {"conversation_id": self.conv, "body": "x"}, callback=True)["ok"])
        self.assertFalse(so.emit("typing", {"conversation_id": self.conv}, callback=True)["ok"])
        from services import messaging_service as ms
        self.assertEqual(ms.unread_total(self.fid), 1)
        self.assertTrue(sf.emit("mark_read", {"conversation_id": self.conv}, callback=True)["ok"])
        self.assertEqual(ms.unread_total(self.fid), 0)

    def test_presence_partners_only(self):
        sf = self.sock(self.f)
        sf.get_received()
        sc = self.sock(self.c)
        pres = [m for m in sf.get_received() if m["name"] == "presence"]
        self.assertTrue(pres and pres[0]["args"][0]["online"])
        so = self.sock(self.o)
        self.assertFalse([m for m in so.get_received() if m["name"] == "presence"])
        sc.disconnect()
        self.assertTrue([m for m in sf.get_received() if m["name"] == "presence"])


if __name__ == "__main__":
    unittest.main()
