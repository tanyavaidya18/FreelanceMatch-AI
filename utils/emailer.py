"""
Email sending (Phase 24).

  * SMTP_HOST set      -> the mail is really sent (STARTTLS by default).
  * SMTP_HOST not set  -> DEVELOPMENT ONLY: the mail is written to the server log so you can copy the link/code.
                          In production (config.validate_config) a missing SMTP_HOST is refused at start-up when
                          email verification is required, so this fallback can never silently replace real email.
send_email() returns True when the message was handed to SMTP or logged, False on failure; callers must not
reveal to the user whether an address exists, so they ignore the result in public flows.
"""

import logging
import smtplib
from email.message import EmailMessage

from flask import current_app

logger = logging.getLogger(__name__)


def send_email(to_address, subject, text_body, html_body=None):
    cfg = current_app.config
    host = cfg.get("SMTP_HOST")
    if not host:
        if cfg.get("PRODUCTION"):
            logger.error("SMTP_HOST is not configured; email to %s was NOT sent", to_address)
            return False
        logger.warning("DEV MAIL (SMTP not configured) -> %s | %s\n%s", to_address, subject, text_body)
        return True

    message = EmailMessage()
    message["From"] = cfg.get("MAIL_FROM")
    message["To"] = to_address
    message["Subject"] = subject
    message.set_content(text_body)
    if html_body:
        message.add_alternative(html_body, subtype="html")
    try:
        with smtplib.SMTP(host, cfg.get("SMTP_PORT", 587), timeout=15) as server:
            if cfg.get("SMTP_USE_TLS", True):
                server.starttls()
            if cfg.get("SMTP_USERNAME"):
                server.login(cfg.get("SMTP_USERNAME"), cfg.get("SMTP_PASSWORD"))
            server.send_message(message)
        return True
    except Exception:
        logger.exception("Sending email to %s failed", to_address)
        return False
