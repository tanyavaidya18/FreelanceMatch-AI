"""
Secure file uploads (Phases 15, 20, 21, 22).

Rules every upload goes through (save_upload):
  1. Only whitelisted extensions per "kind" (resume, image, attachment, submission).
  2. The file's first bytes ("magic numbers") must match the claimed type; the extension alone is never trusted.
  3. Size limit (MAX_UPLOAD_MB, default 5 MB); the request body limit is raised only for views decorated with
     @allow_uploads, all other views keep the 1 MB cap.
  4. The stored file gets a random name; the user-supplied name is kept only as display text (sanitised).
  5. Files are written to UPLOAD_ROOT (default ./instance/uploads), which is OUTSIDE static/ so nothing is
     served directly. Every download goes through routes/files.py, which checks authorization per file.
  6. A row in the `files` collection records owner, kind, hash and the context used for authorization.

Executable/script/HTML/SVG uploads are never accepted (SVG can carry scripts).
"""

import hashlib
import os
import re
import secrets
from functools import wraps

from bson import ObjectId
from flask import current_app, request

from utils.common import utcnow
from utils.db import get_db

# kind -> (allowed extensions, human description)
KINDS = {
    "resume": ({"pdf", "docx"}, "PDF or DOCX"),
    "image": ({"png", "jpg", "jpeg", "webp"}, "PNG, JPG or WEBP image"),
    "attachment": ({"pdf", "docx", "png", "jpg", "jpeg", "webp", "txt", "zip", "csv"}, "PDF, DOCX, image, TXT, CSV or ZIP"),
    "submission": ({"pdf", "docx", "png", "jpg", "jpeg", "webp", "txt", "zip", "csv"}, "PDF, DOCX, image, TXT, CSV or ZIP"),
}
MIME = {"pdf": "application/pdf",
        "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp",
        "txt": "text/plain", "csv": "text/csv", "zip": "application/zip"}
IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}


class UploadError(Exception):
    """`message` is safe to show to the user."""

    def __init__(self, message):
        super().__init__(message)
        self.message = message


def allow_uploads(view):
    """Mark a view as an upload endpoint so before_request can raise the body limit for it (see app.py)."""
    view._fm_uploads = True
    return view


def apply_upload_limit(app):
    """Register the before_request hook that raises the body limit for @allow_uploads views only."""
    @app.before_request
    def _raise_limit():
        view = app.view_functions.get(request.endpoint)
        if view is not None and getattr(view, "_fm_uploads", False):
            request.max_content_length = app.config["UPLOAD_MAX_CONTENT_LENGTH"]


def _magic_ok(extension, head):
    if extension == "pdf":
        return head.startswith(b"%PDF-")
    if extension in ("docx", "zip"):
        return head.startswith(b"PK\x03\x04")
    if extension == "png":
        return head.startswith(b"\x89PNG\r\n\x1a\n")
    if extension in ("jpg", "jpeg"):
        return head.startswith(b"\xff\xd8\xff")
    if extension == "webp":
        return head[:4] == b"RIFF" and head[8:12] == b"WEBP"
    if extension in ("txt", "csv"):
        return b"\x00" not in head                       # plain text has no NUL bytes
    return False


def safe_display_name(name):
    base = os.path.basename(name or "file").replace("\\", "/").split("/")[-1]
    base = re.sub(r"[^A-Za-z0-9._ -]", "_", base).strip(" .") or "file"
    return base[:120]


def _docx_is_word(data):
    """A .docx is a ZIP that must contain word/document.xml (blocks arbitrary zips renamed to .docx)."""
    import io
    import zipfile
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            return "word/document.xml" in archive.namelist()
    except zipfile.BadZipFile:
        return False


def save_upload(file_storage, kind, owner_id, context=None):
    """
    Validate and store one upload. Returns the new `files` document (dict, with `_id`).
    Raises UploadError with a user-safe message when the file is rejected.
    `context` is a dict such as {"type": "conversation", "id": "<oid>"} used later by can_access_file().
    """
    if kind not in KINDS:
        raise UploadError("Unsupported upload type.")
    if file_storage is None or not getattr(file_storage, "filename", ""):
        raise UploadError("Please choose a file to upload.")

    allowed, description = KINDS[kind]
    display = safe_display_name(file_storage.filename)
    extension = display.rsplit(".", 1)[-1].lower() if "." in display else ""
    if extension not in allowed:
        raise UploadError(f"Only {description} files are allowed.")

    limit = current_app.config["MAX_UPLOAD_MB"] * 1024 * 1024
    data = file_storage.stream.read(limit + 1)
    if not data:
        raise UploadError("The uploaded file is empty.")
    if len(data) > limit:
        raise UploadError(f"The file is larger than {current_app.config['MAX_UPLOAD_MB']} MB.")
    if not _magic_ok(extension, data[:16]):
        raise UploadError("The file content does not match its type. Upload a genuine " + description + " file.")
    if extension == "docx" and not _docx_is_word(data):
        raise UploadError("This is not a valid Word (.docx) document.")

    stored_name = secrets.token_hex(16) + "." + extension
    folder = os.path.join(current_app.config["UPLOAD_ROOT"], kind)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, stored_name)
    with open(path, "wb") as handle:
        handle.write(data)

    doc = {
        "owner_id": owner_id if isinstance(owner_id, ObjectId) else ObjectId(owner_id),
        "kind": kind,
        "stored_name": stored_name,
        "original_name": display,
        "extension": extension,
        "mime": MIME[extension],
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "context": context or {},
        "created_at": utcnow(),
    }
    doc["_id"] = get_db().files.insert_one(doc).inserted_id
    return doc


def file_path(doc):
    root = os.path.realpath(current_app.config["UPLOAD_ROOT"])
    path = os.path.realpath(os.path.join(root, doc["kind"], doc["stored_name"]))
    if not path.startswith(root + os.sep):               # defence in depth against path tricks
        raise UploadError("Invalid file location.")
    return path


def read_file_bytes(doc):
    with open(file_path(doc), "rb") as handle:
        return handle.read()


def delete_file(doc):
    """Remove the stored bytes and the registry row (used for resume deletion / replacement / account deletion)."""
    try:
        os.remove(file_path(doc))
    except (OSError, UploadError):
        pass
    get_db().files.delete_one({"_id": doc["_id"]})
