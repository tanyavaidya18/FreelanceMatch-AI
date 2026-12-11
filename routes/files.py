"""
Authorised download of private uploads:  GET /files/<file_id>[?download=1]

A stored file is served only when can_access_file() allows it:
  resume          its owner (and admins)
  profile image / portfolio image   any signed-in user (they are shown on public profiles)
  message attachment   the two participants of that conversation
  project submission   the client and the freelancer of that project (and admins)
Everything else gets 403; unknown ids get 404. Responses are never cached and never sniffed.
"""

from flask import Blueprint, abort, send_file, session, request

from utils.authz import login_required
from utils.common import to_oid
from utils.db import get_db
from utils.uploads import UploadError, file_path, IMAGE_EXTENSIONS

files_bp = Blueprint("files", __name__, url_prefix="/files")

_INLINE_OK = IMAGE_EXTENSIONS | {"pdf"}


def can_access_file(doc, user_id, role):
    if role == "ADMIN":
        return True
    uid = to_oid(user_id)
    if uid is None:
        return False
    if doc.get("owner_id") == uid:
        return True
    context = doc.get("context") or {}
    ctype = context.get("type")
    db = get_db()
    if ctype in ("profile_photo", "portfolio"):
        return True
    if ctype == "conversation":
        conv = db.conversations.find_one({"_id": to_oid(context.get("id"))}, {"participants": 1})
        return bool(conv and uid in conv.get("participants", []))
    if ctype == "project":
        contract = db.project_contracts.find_one({"project_id": to_oid(context.get("id"))},
                                                 {"client_id": 1, "freelancer_id": 1})
        return bool(contract and uid in (contract.get("client_id"), contract.get("freelancer_id")))
    return False


@files_bp.route("/<file_id>")
@login_required
def download(file_id):
    oid = to_oid(file_id)
    doc = get_db().files.find_one({"_id": oid}) if oid else None
    if doc is None:
        abort(404)
    if not can_access_file(doc, session["user_id"], session.get("role")):
        abort(403)
    try:
        path = file_path(doc)
    except UploadError:
        abort(404)
    as_attachment = request.args.get("download") == "1" or doc["extension"] not in _INLINE_OK
    try:
        response = send_file(path, mimetype=doc["mime"], as_attachment=as_attachment,
                             download_name=doc["original_name"], max_age=0)
    except FileNotFoundError:
        abort(404)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Cache-Control"] = "private, no-store"
    response.headers["Content-Security-Policy"] = "default-src 'none'; img-src 'self' data:; style-src 'unsafe-inline'"
    return response
