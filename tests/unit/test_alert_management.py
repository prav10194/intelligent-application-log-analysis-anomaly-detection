"""Alert storage, suppression, and delivery tests."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from src.alerting import AlertFormatter
from src.alerting.alert_manager import AlertManager
from src.alerting.notification_service import NotificationService
from tests.unit.test_alert_formatting import detection_result


def test_creates_and_suppresses_until_window_expires(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    now = [0.0]
    path = tmp_path / "alerts" / "alerts.log"
    manager = AlertManager(
        AlertFormatter(), NotificationService(), log_path=path,
        deduplication_window_seconds=10, clock=lambda: now[0],
    )
    result = detection_result(score=0.8)
    created = manager.process(result)
    assert created.status == "created"
    assert created.notifications == {"console": None}
    assert manager.process(result).status == "duplicate"
    assert len(capsys.readouterr().out.splitlines()) == 1
    now[0] = 10
    assert manager.process(result).status == "created"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(records) == 2
    assert records[0]["event_id"] == result.event_id


def test_email_uses_environment_and_starttls(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in {
        "SMTP_HOST": "smtp.example.test",
        "SMTP_PORT": "587",
        "SMTP_USERNAME": "test-user",
        "SMTP_PASSWORD": "test-password",
        "ALERT_EMAIL_FROM": "sender@example.test",
        "ALERT_EMAIL_TO": "recipient@example.test",
    }.items():
        monkeypatch.setenv(key, value)
    alert = AlertFormatter().format(detection_result(score=0.8))
    with patch("src.alerting.notification_service.smtplib.SMTP") as smtp:
        assert NotificationService(console=False, email={}).notify(alert) == {"email": None}
        connection = smtp.return_value.__enter__.return_value
        connection.starttls.assert_called_once()
        connection.login.assert_called_once_with("test-user", "test-password")
        connection.send_message.assert_called_once()


def test_email_failure_preserves_saved_alert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SMTP_HOST", raising=False)
    path = tmp_path / "alerts.log"
    manager = AlertManager(
        AlertFormatter(), NotificationService(email={}), log_path=path
    )
    outcome = manager.process(detection_result(score=0.8))
    assert outcome.status == "created"
    assert outcome.notifications["console"] is None
    assert "failed" in (outcome.notifications["email"] or "")
    assert path.is_file()
