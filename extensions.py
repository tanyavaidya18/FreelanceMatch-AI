"""
Shared Flask extensions. Real-time messaging (Phase 20) uses Flask-SocketIO.

async_mode "threading" (default) works with the gunicorn `gthread` worker used in gunicorn.conf.py and with the
Werkzeug dev server. With the `simple-websocket` package installed, WebSocket transport is used; otherwise
Socket.IO falls back to HTTP long-polling automatically, so chat still works.
"""

from flask_socketio import SocketIO

socketio = SocketIO()


def init_realtime(app):
    origins = [o.strip() for o in app.config.get("SOCKETIO_CORS_ORIGINS", "").split(",") if o.strip()]
    socketio.init_app(app, async_mode=app.config.get("SOCKETIO_ASYNC_MODE", "threading"),
                      cors_allowed_origins=origins or None,          # None = same-origin only
                      manage_session=False, logger=False, engineio_logger=False)
    from services.notification_service import set_realtime_emitter
    set_realtime_emitter(lambda user_id, payload: socketio.emit("notification", payload, to=f"user:{user_id}"))
    try:
        import sockets  # noqa: F401  (registers the Socket.IO event handlers)
    except ModuleNotFoundError as exc:
        if exc.name != "sockets":
            raise
