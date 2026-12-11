# Phase 20 - Real-time messaging and notifications

## What it does
- 1:1 conversations between a CLIENT and a FREELANCER only (no self-chat, admins not messageable, blocked pairs refused).
- Messages up to 2000 chars with up to 5 attachments (utils/uploads, kind "attachment", authorised via /files).
- Real-time via Flask-SocketIO (`extensions.py`, `sockets.py`): typing, presence, unread badge, read receipts.
  Without Socket.IO (CDN blocked / no websocket) the page polls `/messages/<id>/history?after=<id>` every 5-10 s.
- Notification centre with unread filter, mark read/unread, mark all; `notification_service.notify()` is used by all modules.
- Deadline reminders (`services/notification_extras.py`): milestones/tasks/contracts due within 3 days (or overdue up
  to 7 days), at most one per item per recipient per UTC day. Run for everyone with `python -m services.notification_extras`;
  per user it also runs (hourly throttle) when the notification centre opens.

## Routes
Messaging (`/messages`): `messaging.inbox`, `messaging.start` (/start/<user_id>), `messaging.thread`, `messaging.history`,
`messaging.send`, `messaging.upload`, `messaging.read`, `messaging.block/unblock/report`, `messaging.api_conversations`,
`messaging.api_unread`. Notifications (`/notifications`): `notifications.center`, `api_recent`, `mark_read`, `mark_unread`, `read_all`.
Socket events: join_conversation, leave_conversation, send_message, typing, mark_read, get_presence (client to server);
message, typing, presence, messages_read, unread_messages, conversation_updated, notification (server to client).

## Collections
`conversations` (participants, participant_key unique pair, last_message, unread map), `messages`, `notifications`.

## Security
Participation is checked in the service on every call; non-participants get 404. Socket connections need the session
cookie and the CSRF token in the connect `auth`. Message text is rendered with autoescape / textContent only. Sending is
rate limited (30 messages/60 s/user). Env: `SOCKETIO_ASYNC_MODE`, `SOCKETIO_CORS_ORIGINS` (default same-origin).

## Limitations
Presence and typing state are in-process (single worker); several workers need a Socket.IO message queue (Redis).
Realtime paths are covered with the flask_socketio test client (connect rules, rooms, send/receive, typing, presence). Notification coalescing: one unread
"message" notification per conversation.
