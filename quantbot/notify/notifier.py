"""Alerting: log (always), Discord webhook and email (if configured).

Channels fail independently and never crash the trading loop — a broken
webhook must not stop risk management.
"""
from __future__ import annotations

import logging
import smtplib
from email.message import EmailMessage

log = logging.getLogger(__name__)

_LEVELS = {"info": logging.INFO, "warning": logging.WARNING, "critical": logging.CRITICAL}


class Notifier:
    def __init__(self, settings):
        self.settings = settings

    def notify(self, title: str, message: str, severity: str = "info") -> None:
        log.log(_LEVELS.get(severity, logging.INFO), "[%s] %s | %s", severity.upper(), title, message)
        self._discord(title, message, severity)
        if severity in ("warning", "critical"):  # email only for real problems
            self._email(title, message, severity)

    # ------------------------------------------------------------------
    def _discord(self, title: str, message: str, severity: str) -> None:
        url = self.settings.discord_webhook
        if not url:
            return
        try:
            import httpx

            icon = {"info": ":information_source:", "warning": ":warning:",
                    "critical": ":rotating_light:"}.get(severity, "")
            httpx.post(url, json={"content": f"{icon} **{title}**\n{message}"}, timeout=5.0)
        except Exception as exc:
            log.warning("Discord notification failed: %s", exc)

    def _email(self, title: str, message: str, severity: str) -> None:
        s = self.settings
        if not (s.smtp_host and s.smtp_user and s.smtp_password and s.alert_email):
            return
        try:
            msg = EmailMessage()
            msg["Subject"] = f"[QuantBot {severity.upper()}] {title}"
            msg["From"] = s.smtp_user
            msg["To"] = s.alert_email
            msg.set_content(message)
            with smtplib.SMTP(s.smtp_host, s.smtp_port, timeout=10) as smtp:
                smtp.starttls()
                smtp.login(s.smtp_user, s.smtp_password)
                smtp.send_message(msg)
        except Exception as exc:
            log.warning("Email notification failed: %s", exc)


class NullNotifier(Notifier):
    """For tests and backtests."""

    def __init__(self):  # noqa: D107
        pass

    def notify(self, title: str, message: str, severity: str = "info") -> None:
        log.debug("[%s] %s | %s", severity, title, message)
