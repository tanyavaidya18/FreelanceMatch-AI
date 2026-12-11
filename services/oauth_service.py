"""
Google sign-in with Authlib (Phase 24). REQUIRES EXTERNAL CREDENTIALS: GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET
(and the redirect URI <PUBLIC_BASE_URL>/auth/google/callback registered in Google Cloud Console).
Without both values `enabled()` is False and the routes answer 404, so no half-configured login exists.

Security properties:
  * `state` and `nonce` are generated here, kept in the signed session and compared in constant time by the route;
    Authlib verifies them again (state in authorize_access_token, nonce + audience + issuer in the ID token).
  * Only the OpenID scopes `openid email profile` are requested; no Google API access, no refresh token is stored.
  * `exchange()` is the single place that talks to Google. Tests replace it, so no test touches the network.
"""

import secrets

from flask import current_app

_oauth = None
_app_id = None

DISCOVERY_URL = "https://accounts.google.com/.well-known/openid-configuration"


def enabled():
    cfg = current_app.config
    return bool(cfg.get("GOOGLE_CLIENT_ID") and cfg.get("GOOGLE_CLIENT_SECRET"))


def new_state_and_nonce():
    return secrets.token_urlsafe(24), secrets.token_urlsafe(24)


def _client():
    global _oauth, _app_id
    from authlib.integrations.flask_client import OAuth
    if _oauth is None or _app_id != id(current_app._get_current_object()):
        _oauth = OAuth(current_app)
        _oauth.register(
            name="google", client_id=current_app.config["GOOGLE_CLIENT_ID"],
            client_secret=current_app.config["GOOGLE_CLIENT_SECRET"],
            server_metadata_url=DISCOVERY_URL, client_kwargs={"scope": "openid email profile"})
        _app_id = id(current_app._get_current_object())
    return _oauth.google


def authorize_redirect(redirect_uri, state, nonce):
    """Flask response sending the browser to Google."""
    return _client().authorize_redirect(redirect_uri, state=state, nonce=nonce)


def exchange(nonce):
    """Trade the callback `code` for the verified ID-token claims. -> dict(sub, email, email_verified, name)."""
    client = _client()
    token = client.authorize_access_token()
    claims = dict(client.parse_id_token(token, nonce=nonce))
    return {"sub": str(claims.get("sub") or ""), "email": str(claims.get("email") or ""),
            "email_verified": claims.get("email_verified"), "name": str(claims.get("name") or "")}


def truthy_verified(value):
    """Google sends a boolean, but be strict about strings: only True / 'true' count."""
    return value is True or (isinstance(value, str) and value.strip().lower() == "true")
