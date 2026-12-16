import logging
from types import SimpleNamespace

import pytest
import yaml

import simutme
import simutme.cli as cli
import simutme.workflow as workflow


def _email_settings():
    return {
        "sender": "simutme@example.com",
        "receiver": "researcher@example.com",
        "password": "app-password",
        "smtp_server": "smtp.example.com",
        "smtp_port": 465,
    }


def _clear_email_environment(monkeypatch):
    for name in (
        "SIMUTME_EMAIL_SENDER",
        "SIMUTME_EMAIL_RECEIVER",
        "SIMUTME_EMAIL_PASSWORD",
        "SIMUTME_SMTP_SERVER",
        "SIMUTME_SMTP_PORT",
    ):
        monkeypatch.delenv(name, raising=False)


def _prepare_cli_run(tmp_path, monkeypatch, run_dataset):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump({"datasets": {"first": {}, "second": {}}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(cli.mp, "set_start_method", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        simutme.SimuConfig,
        "from_yaml",
        lambda _path: SimpleNamespace(simu_mode="full_simulation"),
    )
    monkeypatch.setattr(simutme, "run_bulk_simulation", run_dataset)
    monkeypatch.setattr(
        workflow, "preflight_segment_cell_prop_priors", lambda *_args: None
    )
    monkeypatch.setattr(workflow, "_register_statistics_inputs", lambda *_args: None)
    return config_path


def test_cli_help_lists_optional_email_config(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])

    assert exc.value.code == 0
    assert "--email-config" in capsys.readouterr().out


def test_load_email_settings_validates_and_normalizes_port(tmp_path):
    config_path = tmp_path / "email.yaml"
    config_path.write_text(
        yaml.safe_dump({**_email_settings(), "smtp_port": "587"}),
        encoding="utf-8",
    )

    settings = cli.load_email_settings(config_path)

    assert settings["smtp_port"] == 587
    assert settings["sender"] == "simutme@example.com"


@pytest.mark.parametrize(
    "contents, message",
    [
        ("[not, a, mapping]", "YAML mapping"),
        ("sender: simutme@example.com\n", "nonempty 'receiver'"),
        (
            "sender: simutme@example.com\n"
            "receiver: researcher@example.com\n"
            "password: app-password\n"
            "smtp_server: smtp.example.com\n"
            "smtp_port: 70000\n",
            "smtp_port",
        ),
        (
            "sender: simutme@example.com\n"
            "receiver: researcher@example.com\n"
            "password: app-password\n"
            "smtp_server: smtp.example.com\n"
            "api_key: secret\n",
            "unsupported fields",
        ),
    ],
)
def test_load_email_settings_rejects_invalid_values(tmp_path, contents, message):
    config_path = tmp_path / "email.yaml"
    config_path.write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        cli.load_email_settings(config_path)


def test_notify_completion_uses_environment_and_sends_email(monkeypatch):
    _clear_email_environment(monkeypatch)
    for name, value in {
        "SIMUTME_EMAIL_SENDER": "simutme@example.com",
        "SIMUTME_EMAIL_RECEIVER": "researcher@example.com",
        "SIMUTME_EMAIL_PASSWORD": "app-password",
        "SIMUTME_SMTP_SERVER": "smtp.example.com",
        "SIMUTME_SMTP_PORT": "587",
    }.items():
        monkeypatch.setenv(name, value)
    sent = []
    monkeypatch.setattr(
        cli,
        "send_email_notification",
        lambda **kwargs: sent.append(kwargs),
    )

    cli.notify_completion("config.yaml")

    assert len(sent) == 1
    assert sent[0]["settings"]["smtp_port"] == 587
    assert "config.yaml" in sent[0]["body"]


def test_send_email_notification_uses_smtp_ssl_and_authentication(monkeypatch):
    calls = []

    class FakeSMTP:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def login(self, sender, password):
            calls.append(("login", sender, password))

        def sendmail(self, sender, receiver, message):
            calls.append(("sendmail", sender, receiver, message))

    def fake_smtp_ssl(server, port):
        calls.append(("connect", server, port))
        return FakeSMTP()

    monkeypatch.setattr(cli.smtplib, "SMTP_SSL", fake_smtp_ssl)

    cli.send_email_notification(
        subject="Simulation finished",
        body="All configured datasets completed.",
        settings=_email_settings(),
    )

    assert calls[0] == ("connect", "smtp.example.com", 465)
    assert calls[1] == ("login", "simutme@example.com", "app-password")
    assert calls[2][:3] == (
        "sendmail",
        "simutme@example.com",
        "researcher@example.com",
    )
    assert "Simulation finished" in calls[2][3]


def test_notify_completion_skips_when_environment_is_incomplete(
    monkeypatch, caplog
):
    _clear_email_environment(monkeypatch)
    monkeypatch.setattr(
        cli,
        "send_email_notification",
        lambda **_kwargs: pytest.fail("Email must be skipped."),
    )

    with caplog.at_level(logging.WARNING):
        cli.notify_completion("config.yaml")

    assert "Completion email skipped" in caplog.text


def test_cli_sends_completion_notification_after_all_datasets(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("SIMUTME_EMAIL_SENDER", "environment@example.com")
    events = []
    config_path = _prepare_cli_run(
        tmp_path,
        monkeypatch,
        lambda name, *_args: events.append(f"dataset:{name}"),
    )
    email_path = tmp_path / "email.yaml"
    email_path.write_text(yaml.safe_dump(_email_settings()), encoding="utf-8")
    monkeypatch.setattr(
        cli,
        "notify_completion",
        lambda path, email_settings=None: events.append(
            ("email", path, email_settings)
        ),
    )

    assert cli.main(
        ["--config", str(config_path), "--email-config", str(email_path)]
    ) == 0

    assert events[:2] == ["dataset:first", "dataset:second"]
    assert events[2][0] == "email"
    assert events[2][1] == config_path.resolve()
    assert events[2][2]["sender"] == "simutme@example.com"


def test_cli_rejects_invalid_email_config_before_running_datasets(
    tmp_path, monkeypatch
):
    events = []
    config_path = _prepare_cli_run(
        tmp_path,
        monkeypatch,
        lambda name, *_args: events.append(name),
    )
    email_path = tmp_path / "invalid-email.yaml"
    email_path.write_text("sender: simutme@example.com\n", encoding="utf-8")

    with pytest.raises(SystemExit) as exc:
        cli.main(
            ["--config", str(config_path), "--email-config", str(email_path)]
        )

    assert exc.value.code == 2
    assert events == []


def test_cli_does_not_send_completion_email_after_simulation_failure(
    tmp_path, monkeypatch
):
    def fail_on_first_dataset(name, *_args):
        raise RuntimeError(f"failed dataset: {name}")

    config_path = _prepare_cli_run(tmp_path, monkeypatch, fail_on_first_dataset)
    monkeypatch.setattr(
        cli,
        "notify_completion",
        lambda *_args, **_kwargs: pytest.fail(
            "Failed simulations must not send a completion email."
        ),
    )

    with pytest.raises(RuntimeError, match="failed dataset: first"):
        cli.main(["--config", str(config_path)])


@pytest.mark.parametrize("error_type", [cli.smtplib.SMTPException, RuntimeError])
def test_email_failure_does_not_raise_from_notification(
    monkeypatch, caplog, error_type
):
    def fail_to_send(**_kwargs):
        raise error_type("delivery failed")

    monkeypatch.setattr(
        cli,
        "send_email_notification",
        fail_to_send,
    )

    with caplog.at_level(logging.WARNING):
        cli.notify_completion("config.yaml", email_settings=_email_settings())

    assert f"email notification failed ({error_type.__name__})" in caplog.text
