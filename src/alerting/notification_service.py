
"""Console and optional SMTP delivery for formatted alerts."""

from __future__ import annotations

import os
import smtplib
import ssl
from collections.abc import Mapping
from email.message import EmailMessage

from src.alerting.alert_formatter import FormattedAlert


class NotificationService:
    def __init__(
        self, *, console: bool = True, email: Mapping[str, str] | None = None
    ) -> None:
        self.console = console
        self.email = email

    def notify(self, alert: FormattedAlert) -> dict[str, str | None]:
        """Return delivery status by channel. None indicates success."""
        outcomes: dict[str, str | None] = {}
        if self.console:
            try:
                print(alert.message)
                outcomes["console"] = None
            except (OSError, ValueError):
                outcomes["console"] = "Console delivery failed."
        if self.email is not None:
            try:
                self._send_email(alert, self.email)
                outcomes["email"] = None
            except (OSError, ValueError, KeyError):
                outcomes["email"] = "Email delivery failed. Check SMTP settings and credentials."
        return outcomes

    @staticmethod
    def _send_email(alert: FormattedAlert, settings: Mapping[str, str]) -> None:
        host = os.environ[settings.get("host_env", "SMTP_HOST")]
        port = int(os.environ.get(settings.get("port_env", "SMTP_PORT"), "587"))
        username = os.environ[settings.get("username_env", "SMTP_USERNAME")]
        password = os.environ[settings.get("password_env", "SMTP_PASSWORD")]
        if not username or not password:
            raise ValueError("Missing SMTP credentials.")
        message = EmailMessage()
        message["Subject"] = f"Anomaly alert [{alert.severity.value.upper()}]"
        message["From"] = os.environ[settings.get("from_env", "ALERT_EMAIL_FROM")]
        message["To"] = os.environ[settings.get("to_env", "ALERT_EMAIL_TO")]
        message.set_content(alert.message)
        with smtplib.SMTP(host, port, timeout=10) as smtp:
            smtp.starttls(context=ssl.create_default_context())
            smtp.login(username, password)
            smtp.send_message(message)
